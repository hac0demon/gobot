package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"gobot/pkg/events"
	"gobot/pkg/types"
)

const maxToolOutputBytes = 6000

// maxInlineOutputHardCap bounds output for tools that are not bulky producers,
// so a small confirmation (e.g. a successful write_file) is never truncated
// while an absurdly large non-bulky result still cannot flood the model context.
const maxInlineOutputHardCap = 256 << 10

// bulkyOutputTools are the producers whose output routinely grows large (shell,
// build/test, search, web, data). Only these get the large-output archive policy
// and the two-request full-output grace; every other tool keeps its full result
// unless it exceeds the hard cap.
var bulkyOutputTools = map[string]bool{
	"run_terminal_command": true,
	"shell_exec":           true,
	"search_grep":          true,
	"find_files":           true,
	"fuzzy_find":           true,
	"ast_search":           true,
	"read_files_batch":     true,
	"process_data_query":   true,
	"web_extract":          true,
	"open_url":             true,
	"web_search":           true,
	"curl":                 true,
	"edit_and_verify":      true,
}

// ErrApprovalDenied is the typed sentinel for a security-guard denial: an
// operation that requires approval the current mode cannot obtain (a user
// disallow, or a non-interactive run with no approval callback). Callers map
// it to a distinct exit code instead of matching on the human-readable reason.
var ErrApprovalDenied = errors.New("execution denied by security approval policy")

// ExecuteToolCallWithOutcome executes a tool and preserves the machine-readable outcome.
func ExecuteToolCallWithOutcome(ctx context.Context, lctx *LoopContext, toolCall types.ToolCall) ToolOutcome {
	if ctx == nil {
		ctx = context.Background()
	}
	toolName := toolCall.Function.Name
	rawArgs, ok := RepairToolCallArguments(toolCall.Function.Arguments)
	if !ok {
		return ToolOutcome{Status: ToolStatusFailure, Text: fmt.Sprintf("Error: tool '%s' arguments are malformed and cannot be repaired: %s", toolName, toolCall.Function.Arguments), Err: errors.New("malformed tool arguments")}
	}
	detail := extractToolDetail(toolName, json.RawMessage(rawArgs))

	lctx.uiPrintf("\033[36m⚡ Executing Tool: %s\033[0m", toolName)
	if lctx == nil || lctx.Registry == nil {
		return ToolOutcome{Status: ToolStatusFailure, Text: "Error: Tool registry is unavailable."}
	}
	tool := lctx.Registry.Get(toolName)
	if tool == nil {
		return ToolOutcome{Status: ToolStatusFailure, Text: fmt.Sprintf("Error: Tool '%s' is not registered.", toolName)}
	}
	if !fusionRoleAllowsTool(lctx, toolName, detail) {
		return ToolOutcome{Status: ToolStatusPermissionDenied, Text: fmt.Sprintf("Error: Tool '%s' is not available to this Fusion role.", toolName), Err: errors.New("fusion role denied tool execution")}
	}

	if lctx.Security == nil {
		securityErr := errors.New("security guard is unavailable")
		return ToolOutcome{Status: ToolStatusFailure, Text: "Error: Tool execution could not be authorized.", Err: securityErr}
	}
	if allowed, err := lctx.Security.AuthorizeExecutionContext(ctx, toolName, tool.IsDangerous, detail); !allowed {
		if ctx.Err() != nil {
			return ToolOutcome{Status: ToolStatusCanceled, Text: fmt.Sprintf("Tool '%s' authorization canceled: %v", toolName, ctx.Err()), Err: ctx.Err()}
		}
		lctx.uiPrintf("\033[31m⛔ Security Guard Blocked Tool [%s]: %v\033[0m", toolName, err)
		return ToolOutcome{Status: ToolStatusPermissionDenied, Text: fmt.Sprintf("Error: Execution of tool '%s' was blocked by security policy: %s", toolName, err), Err: fmt.Errorf("%w: %s", ErrApprovalDenied, err)}
	}
	if err := ctx.Err(); err != nil {
		return ToolOutcome{Status: ToolStatusCanceled, Text: fmt.Sprintf("Tool '%s' canceled before execution: %v", toolName, err), Err: err}
	}

	var checkpoint *WorkspaceCheckpoint
	// Checkpoint every supported file-edit target regardless of the tool's
	// IsDangerous flag: rollback must not depend on an authorization hint.
	// Dangerous non-edit tools keep the previous behavior of clearing stale
	// checkpoints inside BeginWorkspaceCheckpoint.
	if toolName != FusionDelegateToolName && (isPotentialFileEdit(toolName, rawArgs) || tool.IsDangerous) {
		var checkpointErr error
		checkpoint, checkpointErr = BeginWorkspaceCheckpoint(toolName, []byte(rawArgs))
		if checkpointErr != nil {
			return ToolOutcome{Status: ToolStatusFailure, Text: fmt.Sprintf("Error: Could not safely checkpoint this file edit: %v", checkpointErr), Err: checkpointErr}
		}
	}
	if lctx.Emitter != nil {
		lctx.Emitter.Emit(events.EventToolCall, map[string]any{
			"tool_id": toolCall.ID, "tool_name": toolName, "arguments": toolCall.Function.Arguments,
		})
	}

	if toolName == FusionDelegateToolName {
		ctx = withFusionCaller(ctx, lctx, toolName)
	}
	toolResult, err := lctx.Registry.Execute(ctx, toolName, json.RawMessage(rawArgs))
	if checkpoint != nil {
		if checkpointErr := CompleteWorkspaceCheckpoint(checkpoint); checkpointErr != nil {
			if err == nil {
				err = fmt.Errorf("tool ran, but its workspace checkpoint could not be completed: %w", checkpointErr)
			} else {
				err = errors.Join(err, fmt.Errorf("workspace checkpoint could not be completed: %w", checkpointErr))
			}
		}
	}
	if lctx.Emitter != nil {
		lctx.Emitter.Emit(events.EventToolResult, map[string]any{
			"tool_id": toolCall.ID, "tool_name": toolName, "result": toolResult, "error": err != nil,
		})
	}
	var question *QuestionRequest
	var blocked *BlockedReport
	// A needs_input result is authoritative even when the tool also returned an
	// error; dropping it would hide the question from the loop and the user.
	if toolName == "ask_user" {
		var signal struct {
			Status   string          `json:"status"`
			Question QuestionRequest `json:"question"`
		}
		if json.Unmarshal([]byte(toolResult), &signal) == nil && signal.Status == "needs_input" && strings.TrimSpace(signal.Question.Prompt) != "" {
			signal.Question.ID = toolCall.ID
			question = &signal.Question
		}
	}
	if err == nil && toolName == "report_task_status" {
		var signal struct {
			Status   string `json:"status"`
			Reason   string `json:"reason"`
			Evidence string `json:"evidence"`
		}
		if json.Unmarshal([]byte(toolResult), &signal) == nil && signal.Status == "blocked" && strings.TrimSpace(signal.Reason) != "" {
			blocked = &BlockedReport{Reason: signal.Reason, Evidence: signal.Evidence}
		}
	}
	var hookErr error
	if err == nil && isPotentialFileEdit(toolName, rawArgs) && lctx.Hooks != nil {
		hookErr = lctx.Hooks.Run(ctx, "after_edit")
	}

	status := ToolStatusSuccess
	if err != nil {
		status = ToolStatusFailure
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || (ctx != nil && ctx.Err() != nil) {
			status = ToolStatusCanceled
		}
		lctx.uiPrintf("\033[31m❌ Tool Error [%s]: %v\033[0m", toolName, err)
	}
	fullOutput := toolResult
	if err != nil {
		if fullOutput != "" {
			fullOutput += "\n"
		}
		fullOutput += fmt.Sprintf("Tool '%s' execution failed with error: %v", toolName, err)
	}

	outcome := ToolOutcome{Status: status, Err: err, NeedsInput: question, HookErr: hookErr, Blocked: blocked}
	buildTest := isBuildTestLog(toolName, rawArgs)
	bulky := bulkyOutputTools[toolName]
	limit := maxToolOutputBytes
	switch {
	case buildTest:
		limit = buildTestLogBytes
	case !bulky:
		limit = maxInlineOutputHardCap
	}
	if len(fullOutput) <= limit {
		outcome.Text = fullOutput
		return outcome
	}

	store, storeErr := NewArtifactStore(lctx.SessionDir)
	if storeErr == nil {
		var meta ArtifactMetadata
		meta, storeErr = store.Save(toolCall.ID, toolName, status, []byte(fullOutput))
		if storeErr == nil {
			outcome.Artifact = &meta
		}
	}

	// Evidence-preserving reduction: reduce a build/test log from its ARCHIVED
	// bytes (never the truncated preview) via the micro reducer route. Only lines
	// the deterministic verifier confirms are verbatim substrings of the artifact
	// are kept; everything else degrades to the head/tail preview. With no cheaper
	// route the reducer makes no model call and the preview is kept. A reduced
	// receipt replaces the preview and skips the two-round grace.
	if buildTest && outcome.Artifact != nil {
		if receipt, verified, ok := reduceArchivedLog(ctx, lctx, store, outcome.Artifact.ID, outcome.Artifact.Handle); ok {
			outcome.Artifact.VerifiedQuotes = verified
			outcome.Truncated = true
			outcome.Text = receipt
			return outcome
		}
	}
	outcome.Truncated = true
	outcome.Text = formatArtifactPreview(fullOutput, outcome.Artifact, storeErr)
	// Two-round grace: only bulky producers get the brief full-output window.
	// The per-request observation pass re-injects the archived full output for
	// the first two requests that include this result, then the bounded preview
	// in canonical history is sent unchanged.
	if bulky && outcome.Artifact != nil {
		lctx.Observations.Register(toolCall.ID, outcome.Artifact.Handle, outcome.Artifact.ID, int64(len(fullOutput)))
	}
	return outcome
}

func isPotentialFileEdit(toolName, rawArgs string) bool {
	// Derived from the canonical file-edit list so PLAN-mode blocking, the
	// after_edit hook and checkpoint capture can never disagree.
	if !fileEditToolNames[toolName] {
		return false
	}
	switch toolName {
	case "code_editor":
		var args struct {
			Action string `json:"action"`
		}
		if json.Unmarshal([]byte(rawArgs), &args) == nil {
			return args.Action == "write" || args.Action == "replace_chunk"
		}
		return false
	default:
		return true
	}
}

func formatArtifactPreview(output string, artifact *ArtifactMetadata, storeErr error) string {
	if artifact != nil {
		suffix := fmt.Sprintf("\n\n[Output truncated: %d bytes total. Full output saved as artifact %q; page it with read_tool_artifact or search_tool_artifact.]", artifact.SizeBytes, artifact.Handle)
		return boundedUTF8Preview(output, maxToolOutputBytes-len(suffix)) + suffix
	}
	if storeErr != nil {
		suffix := fmt.Sprintf("\n\n[Output truncated: %d bytes total. Artifact storage failed: %v.]", len(output), storeErr)
		if len(suffix) >= maxToolOutputBytes {
			suffix = "\n[Artifact storage failed.]"
		}
		return boundedUTF8Preview(output, maxToolOutputBytes-len(suffix)) + suffix
	}
	return boundedUTF8Preview(output, maxToolOutputBytes)
}

// boundedUTF8Preview keeps the result within maxBytes and backs up to a valid UTF-8 boundary.
// For a single giant line, it preserves the beginning and end instead of returning the line whole.
func boundedUTF8Preview(s string, maxBytes int) string {
	s = strings.ToValidUTF8(s, "�")
	if len(s) <= maxBytes {
		return s
	}
	if maxBytes < 128 {
		return trimUTF8Prefix(s, maxBytes)
	}
	marker := fmt.Sprintf("\n… [output truncated: %d bytes total] …\n", len(s))
	room := maxBytes - len(marker)
	headBytes := room * 2 / 3
	tailBytes := room - headBytes
	head := trimUTF8Prefix(s, headBytes)
	tailStart := len(s) - tailBytes
	for tailStart < len(s) && !isUTF8Start(s[tailStart]) {
		tailStart++
	}
	return head + marker + s[tailStart:]
}

func trimUTF8Prefix(s string, n int) string {
	if n >= len(s) {
		return s
	}
	for n > 0 && !isUTF8Start(s[n]) {
		n--
	}
	return s[:n]
}

func isUTF8Start(b byte) bool { return b&0xC0 != 0x80 }

// modelRound is the structured result of one model call shared by every loop.
type modelRound struct {
	Assistant       types.Message
	RequestMessages []types.Message
	UsageTag        string
	FinishReason    string
	// PartialAppended reports that generation failed after streaming began;
	// the partial assistant message was appended and persisted, and it is
	// never parsed for tool calls.
	PartialAppended bool
}

// runModelCall builds the model request, calls the model, and parses protocol
// tool calls from the completed response. Loop-specific printing, escalation
// retries, and continuation stay with the caller.
func runModelCall(ctx context.Context, lctx *LoopContext, streamed *streamDeltaCapture) (*modelRound, error) {
	toolDefinitions, err := lctx.ToolDefinitions()
	if err != nil {
		return nil, err
	}
	var toolsDef interface{} = toolDefinitions

	adapter := GetToolAdapter(*lctx.ModelID)
	requestMessages := requestMessagesForLoop(*lctx.Messages, lctx)
	// Observation-pack: deliver the full archived output for the first two
	// requests that include each bulky result, then the bounded preview. This
	// runs on a request copy and never mutates canonical history.
	if lctx.Observations != nil {
		requestMessages = lctx.Observations.Apply(requestMessages)
	}
	InjectAdapterInstructions(&requestMessages, adapter)

	maxTokens, err := CalculateDynamicMaxTokens(requestMessages, toolsDef, lctx.MaxContextLength, 4096)
	if err != nil {
		return nil, fmt.Errorf("context allocation error: %w", err)
	}

	reqPayload := types.ChatRequest{
		Model:       *lctx.ModelID,
		Messages:    adapter.PrepareMessagesForRequest(requestMessages),
		Tools:       toolDefinitions,
		Temperature: 0,
		MaxTokens:   maxTokens,
	}
	reqPayload.OnDelta = streamed.onDelta(lctx.OnDelta)
	reqPayload = PrepareLoopRequest(lctx, reqPayload)

	chatResp, err := lctx.LLMClient.CallLLM(ctx, reqPayload)
	if err != nil {
		if partial, ok := streamed.message(); ok {
			*lctx.Messages = append(*lctx.Messages, partial)
			if persistErr := persistLoopHistory(lctx); persistErr != nil {
				return &modelRound{PartialAppended: true}, fmt.Errorf("persist incomplete streamed response: %w (generation failed: %v)", persistErr, err)
			}
			return &modelRound{PartialAppended: true}, err
		}
		return nil, err
	}
	if chatResp == nil || len(chatResp.Choices) == 0 {
		return nil, fmt.Errorf("LLM returned no choices")
	}

	assistant := chatResp.Choices[0].Message
	if len(assistant.ToolCalls) == 0 {
		definitions := requestToolDefinitions(reqPayload.Tools)
		extractedCalls, cleanedContent := ParseToolCallsForRequest(adapter, assistant.Content, definitions)
		if len(extractedCalls) > 0 {
			assistant.ToolCalls = extractedCalls
			assistant.Content = cleanedContent
		}
	}
	assistant.Content = CleanModelResponseContent(assistant.Content)

	usedTokens := EstimateMessageTokens(requestMessages, toolsDef)
	return &modelRound{
		Assistant:       assistant,
		RequestMessages: requestMessages,
		UsageTag:        formatContextUsage(usedTokens, lctx.MaxContextLength),
		FinishReason:    chatResp.Choices[0].FinishReason,
	}, nil
}

// runToolBatch executes every tool call in an assistant message with identical
// semantics across loops: failures are keyed by call ID, a canceled call keeps
// its own result and fills skipped calls, needs-input/blocked/hook outcomes
// stop the batch with a typed LoopOutcomeError, and tool failures escalate
// through the caller-supplied closure. The result suffix (e.g. a reflection
// nudge) is appended only to executed, non-canceled results.
func runToolBatch(
	ctx context.Context,
	lctx *LoopContext,
	assistantMsg types.Message,
	failedCalls map[string]failedCallRecord,
	persist func(*LoopContext) error,
	escalate func(*LoopContext),
	resultSuffix func(types.ToolCall) string,
) error {
	for callIndex, tc := range assistantMsg.ToolCalls {
		outcome := ExecuteToolCallWithOutcome(ctx, lctx, tc)
		if outcome.Status == ToolStatusSuccess {
			delete(failedCalls, tc.ID)
		} else {
			failedCalls[tc.ID] = failedCallRecord{Name: tc.Function.Name, Text: outcome.Text}
		}

		toolResult := outcome.Text
		if outcome.Status == ToolStatusCanceled {
			*lctx.Messages = append(*lctx.Messages, types.Message{
				Role: "tool", Name: tc.Function.Name, ToolCallID: tc.ID, Content: toolResult,
			})
			for _, skipped := range assistantMsg.ToolCalls[callIndex+1:] {
				*lctx.Messages = append(*lctx.Messages, types.Message{
					Role: "tool", Name: skipped.Function.Name, ToolCallID: skipped.ID,
					Content: "[TOOL NOT EXECUTED]: A preceding tool call was canceled.",
				})
			}
			if err := persist(lctx); err != nil {
				return fmt.Errorf("persist canceled tool results: %w", err)
			}
			if outcome.Err != nil {
				return outcome.Err
			}
			if err := ctx.Err(); err != nil {
				return err
			}
			return fmt.Errorf("tool %q was canceled", tc.Function.Name)
		}

		if resultSuffix != nil {
			toolResult += resultSuffix(tc)
		}
		*lctx.Messages = append(*lctx.Messages, types.Message{
			Role: "tool", Name: tc.Function.Name, ToolCallID: tc.ID, Content: toolResult,
		})

		// A security approval denial in a non-interactive run cannot obtain the
		// approval it needs, so it fails closed: pair the executed call, mark the
		// remaining calls unexecuted, and stop the batch with a typed blocked
		// outcome carrying ErrApprovalDenied so callers map it to exit code 2.
		// Interactive runs keep the recoverable path (the model sees the denial
		// result and can change approach).
		if outcome.Status == ToolStatusPermissionDenied &&
			errors.Is(outcome.Err, ErrApprovalDenied) &&
			lctx.Security != nil && lctx.Security.IsNonInteractive() {
			for _, skipped := range assistantMsg.ToolCalls[callIndex+1:] {
				*lctx.Messages = append(*lctx.Messages, types.Message{
					Role: "tool", Name: skipped.Function.Name, ToolCallID: skipped.ID,
					Content: "[TOOL NOT EXECUTED]: A preceding dangerous operation was denied without an available approval.",
				})
			}
			if err := persist(lctx); err != nil {
				return fmt.Errorf("persist denied tool batch: %w", err)
			}
			return &LoopOutcomeError{State: TaskBlocked, Err: outcome.Err}
		}

		if outcome.NeedsInput != nil || outcome.Blocked != nil || outcome.HookErr != nil {
			for _, skipped := range assistantMsg.ToolCalls[callIndex+1:] {
				*lctx.Messages = append(*lctx.Messages, types.Message{
					Role: "tool", Name: skipped.Function.Name, ToolCallID: skipped.ID,
					Content: "[TOOL NOT EXECUTED]: A preceding tool requested user input or a configured hook failed.",
				})
			}
			if err := persist(lctx); err != nil {
				return fmt.Errorf("persist stopped tool batch: %w", err)
			}
			if outcome.NeedsInput != nil {
				lctx.PendingQuestion = outcome.NeedsInput
				return &LoopOutcomeError{State: TaskNeedsInput, Question: outcome.NeedsInput}
			}
			if outcome.Blocked != nil {
				return &LoopOutcomeError{State: TaskBlocked, Err: errors.New(outcome.Blocked.Reason), Evidence: outcome.Blocked.Evidence}
			}
			return &LoopOutcomeError{State: TaskBlocked, Err: outcome.HookErr}
		}

		if outcome.Status == ToolStatusFailure && escalate != nil {
			escalate(lctx)
		}
	}

	if err := persist(lctx); err != nil {
		return fmt.Errorf("persist tool results: %w", err)
	}
	return nil
}
