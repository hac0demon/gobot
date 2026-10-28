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

// ExecuteToolCall is the backwards-compatible, string-only executor API.
func ExecuteToolCall(ctx context.Context, lctx *LoopContext, toolCall types.ToolCall) string {
	return ExecuteToolCallWithOutcome(ctx, lctx, toolCall).Text
}

// ExecuteToolCallWithOutcome executes a tool and preserves the machine-readable outcome.
func ExecuteToolCallWithOutcome(ctx context.Context, lctx *LoopContext, toolCall types.ToolCall) ToolOutcome {
	if ctx == nil {
		ctx = context.Background()
	}
	toolName := toolCall.Function.Name
	rawArgs := RepairToolCallArguments(toolCall.Function.Arguments)
	detail := extractToolDetail(toolName, json.RawMessage(rawArgs))

	fmt.Printf("\033[36m⚡ Executing Tool: %s\033[0m\n", toolName)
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
		fmt.Printf("\033[31m⛔ Security Guard Blocked Tool [%s]: %v\033[0m\n", toolName, err)
		return ToolOutcome{Status: ToolStatusPermissionDenied, Text: fmt.Sprintf("Error: Execution of tool '%s' was blocked by security policy: %s", toolName, err), Err: errors.New(err)}
	}
	if err := ctx.Err(); err != nil {
		return ToolOutcome{Status: ToolStatusCanceled, Text: fmt.Sprintf("Tool '%s' canceled before execution: %v", toolName, err), Err: err}
	}

	var checkpoint *WorkspaceCheckpoint
	if tool.IsDangerous && toolName != FusionDelegateToolName {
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
	if err == nil && toolName == "ask_user" {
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
		fmt.Printf("\033[31m❌ Tool Error [%s]: %v\033[0m\n", toolName, err)
	}
	fullOutput := toolResult
	if err != nil {
		if fullOutput != "" {
			fullOutput += "\n"
		}
		fullOutput += fmt.Sprintf("Tool '%s' execution failed with error: %v", toolName, err)
	}

	outcome := ToolOutcome{Status: status, Err: err, NeedsInput: question, HookErr: hookErr, Blocked: blocked}
	if len(fullOutput) <= maxToolOutputBytes {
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
	outcome.Truncated = true
	outcome.Text = formatArtifactPreview(fullOutput, outcome.Artifact, storeErr)
	return outcome
}

func isPotentialFileEdit(toolName, rawArgs string) bool {
	switch toolName {
	case "code_editor":
		var args struct {
			Action string `json:"action"`
		}
		if json.Unmarshal([]byte(rawArgs), &args) == nil {
			return args.Action == "write" || args.Action == "replace_chunk"
		}
		return false
	case "modify_file_regex", "batch_write_files", "write_file", "apply_patch":
		return true
	default:
		return false
	}
}

func formatArtifactPreview(output string, artifact *ArtifactMetadata, storeErr error) string {
	if artifact != nil {
		suffix := fmt.Sprintf("\n\n[Output truncated: %d bytes total. Full output saved as artifact %q.]", artifact.SizeBytes, artifact.ID)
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
	marker := "\n… [preview truncated] …\n"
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
