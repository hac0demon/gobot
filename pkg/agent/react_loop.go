package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"
	"time"

	"gobot/pkg/events"
	"gobot/pkg/types"
)

type ReActLoop struct {
	MaxDepth    int
	lastToolSig string
	repeatCount int
	failedCalls map[string]string
	escalated   bool
}

func NewReActLoop(maxDepth int) *ReActLoop {
	return &ReActLoop{MaxDepth: maxDepth}
}

// toolCallSignature canonicalizes full JSON arguments so formatting differences collapse,
// while distinct edits to the same path remain distinct calls.
func toolCallSignature(tc types.ToolCall) string {
	var args any
	decoder := json.NewDecoder(bytes.NewBufferString(tc.Function.Arguments))
	decoder.UseNumber()
	if err := decoder.Decode(&args); err == nil {
		var trailing any
		if err := decoder.Decode(&trailing); err == io.EOF {
			if canonical, err := json.Marshal(args); err == nil {
				return tc.Function.Name + ":" + string(canonical)
			}
		}
	}
	return tc.Function.Name + ":" + strings.Join(strings.Fields(tc.Function.Arguments), " ")
}

func (r *ReActLoop) Run(ctx context.Context, lctx *LoopContext) (runErr error) {
	if err := beginLoopTask(lctx); err != nil {
		return &LoopOutcomeError{State: TaskFailed, Err: err}
	}
	defer func() { runErr = finishLoopTask(ctx, lctx, runErr) }()
	r.lastToolSig = ""
	r.repeatCount = 0
	r.failedCalls = make(map[string]string)
	r.escalated = false

	if len(*lctx.Messages) > 0 {
		lastIdx := len(*lctx.Messages) - 1
		if (*lctx.Messages)[lastIdx].Role == "user" {
			enriched, _, err := EnrichPromptWithFileContextChecked(ctx, lctx, (*lctx.Messages)[lastIdx].Content)
			if err != nil {
				return fmt.Errorf("attach prompt context: %w", err)
			}
			(*lctx.Messages)[lastIdx].Content = enriched
		}
	}

	if lctx.Emitter != nil {
		lctx.Emitter.Emit(events.EventTurnStart, map[string]any{
			"depth":    r.MaxDepth,
			"model":    *lctx.ModelID,
			"messages": len(*lctx.Messages),
		})
	}

	err := r.step(ctx, lctx, 0)
	if err != nil {
		if lctx.Emitter != nil {
			lctx.Emitter.Emit(events.EventError, map[string]string{
				"error": err.Error(),
			})
		}
		return err
	}

	if err := r.persist(lctx); err != nil {
		return fmt.Errorf("persist session history: %w", err)
	}
	fmt.Println()

	return err
}

func (r *ReActLoop) step(ctx context.Context, lctx *LoopContext, depth int) error {
	if depth >= r.MaxDepth {
		return fmt.Errorf("ReAct loop depth limit reached (%d/%d)", depth, r.MaxDepth)
	}
	if err := lctx.safePoint(ctx); err != nil {
		return err
	}

	if err := PruneContextIfNecessary(ctx, lctx); err != nil {
		return err
	}

	toolDefinitions, err := lctx.ToolDefinitions()
	if err != nil {
		return err
	}
	var toolsDef interface{} = toolDefinitions

	// --- ADAPTER INITIALIZATION ---
	adapter := GetToolAdapter(*lctx.ModelID)
	requestMessages := requestMessagesForLoop(*lctx.Messages, lctx)
	InjectAdapterInstructions(&requestMessages, adapter)
	// ------------------------------

	maxTokens, err := CalculateDynamicMaxTokens(requestMessages, toolsDef, lctx.MaxContextLength, 4096)
	if err != nil {
		return fmt.Errorf("context allocation error: %w", err)
	}

	reqPayload := types.ChatRequest{
		Model:       *lctx.ModelID,
		Messages:    adapter.PrepareMessagesForRequest(requestMessages),
		Tools:       toolDefinitions,
		Temperature: 0,
		MaxTokens:   maxTokens,
	}
	var streamed streamDeltaCapture
	reqPayload.OnDelta = streamed.onDelta(lctx.OnDelta)
	reqPayload = PrepareLoopRequest(lctx, reqPayload)

	chatResp, err := lctx.LLMClient.CallLLM(ctx, reqPayload)
	if err != nil {
		// A partial streamed assistant response is useful history, but is never
		// considered complete and is never parsed for tool calls.
		if partial, ok := streamed.message(); ok {
			*lctx.Messages = append(*lctx.Messages, partial)
			if persistErr := r.persist(lctx); persistErr != nil {
				return fmt.Errorf("persist incomplete streamed response: %w (generation failed: %v)", persistErr, err)
			}
			return err
		}
		if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil && r.escalateAfterFailure(lctx) {
			return r.step(ctx, lctx, depth)
		}
		return err
	}
	if chatResp == nil || len(chatResp.Choices) == 0 {
		return fmt.Errorf("LLM returned no choices")
	}

	// 1. Calculate prompt context tokens directly using EstimateMessageTokens
	usedTokens := EstimateMessageTokens(requestMessages, toolsDef)
	usageTag := formatContextUsage(usedTokens, lctx.MaxContextLength)

	assistantMsg := chatResp.Choices[0].Message

	// --- USE THE DYNAMIC ADAPTER TO PARSE TOOLS ---
	if len(assistantMsg.ToolCalls) == 0 {
		definitions := requestToolDefinitions(reqPayload.Tools)
		extractedCalls, cleanedContent := ParseToolCallsForRequest(adapter, assistantMsg.Content, definitions)
		if len(extractedCalls) > 0 {
			assistantMsg.ToolCalls = extractedCalls
			assistantMsg.Content = cleanedContent
		}
	}
	// ----------------------------------------------

	// 3. Now clean whatever is left (e.g., stripping the <|channel>thought tags)
	assistantMsg.Content = CleanModelResponseContent(assistantMsg.Content)

	// --- NEW: MLX / LM STUDIO TRUNCATION RECOVERY ---
	// If MLX split the payload at an internal Bash brace '}', it dumps the missing tail into Content
	if len(assistantMsg.ToolCalls) > 0 && assistantMsg.Content != "" {
		for i := range assistantMsg.ToolCalls {
			tc := &assistantMsg.ToolCalls[i]
			var testObj map[string]any

			// If JSON is broken, it was sliced early by the MLX server
			if err := json.Unmarshal([]byte(tc.Function.Arguments), &testObj); err != nil {
				tail := assistantMsg.Content

				// Strip lingering channel/thought tags MLX leaked into the tail
				tail = strings.ReplaceAll(tail, "<|channel>thought", "")
				tail = strings.ReplaceAll(tail, "<channel|>", "")

				// Stitch the payload back together
				tc.Function.Arguments += tail

				// Clear content to stop terminal spam
				assistantMsg.Content = ""
				break
			}
		}
	}
	// ------------------------------------------------

	// 2. Output turn header with context usage stats
	if assistantMsg.Content != "" && streamed.content.Len() == 0 {
		fmt.Printf("\n%s \033[1mGoBot [%s]\033[0m %s: %s\n",
			lctx.Security.GetMode().Emoji(), *lctx.ModelID, usageTag, assistantMsg.Content)
	} else if len(assistantMsg.ToolCalls) > 0 {
		fmt.Printf("\n%s \033[1mGoBot [%s]\033[0m %s\n",
			lctx.Security.GetMode().Emoji(), *lctx.ModelID, usageTag)
	}

	*lctx.Messages = append(*lctx.Messages, assistantMsg)
	if len(assistantMsg.ToolCalls) == 0 {
		if err := r.persist(lctx); err != nil {
			return fmt.Errorf("persist assistant response: %w", err)
		}
	}

	if len(assistantMsg.ToolCalls) > 0 {
		sig := ""
		for _, tc := range assistantMsg.ToolCalls {
			sig += toolCallSignature(tc) + "|"
		}

		if r.lastToolSig == sig {
			r.repeatCount++
		} else {
			r.lastToolSig = sig
			r.repeatCount = 1
		}

		if r.repeatCount >= 3 {
			fmt.Println("\033[31m⛔ Hard Loop Breaker: Blocking repeated tool call.\033[0m")
			for _, tc := range assistantMsg.ToolCalls {
				*lctx.Messages = append(*lctx.Messages, types.Message{
					Role:       "tool",
					Name:       tc.Function.Name,
					ToolCallID: tc.ID,
					Content:    "[SYSTEM INTERVENTION]: Repeated tool call blocked after three identical consecutive attempts. Change the arguments or approach.",
				})
			}
			if err := r.persist(lctx); err != nil {
				return fmt.Errorf("persist blocked tool results: %w", err)
			}
			return fmt.Errorf("repeated tool call batch blocked after %d attempts", r.repeatCount)

		} else if r.repeatCount == 2 {
			fmt.Printf("\033[33m⚠️ Loop detected. Injecting reflection nudge into tool results.\033[0m\n")
			// Do not append a 'user' role message here — we will attach the warning directly into tool responses below
		}

		for callIndex, tc := range assistantMsg.ToolCalls {
			outcome := ExecuteToolCallWithOutcome(ctx, lctx, tc)

			if outcome.Status == ToolStatusSuccess {
				delete(r.failedCalls, tc.Function.Name)
			} else {
				r.failedCalls[tc.Function.Name] = outcome.Text
			}
			toolResult := outcome.Text
			if outcome.Status == ToolStatusCanceled {
				*lctx.Messages = append(*lctx.Messages, types.Message{
					Role: "tool", Name: tc.Function.Name, Content: toolResult, ToolCallID: tc.ID,
				})
				for _, skipped := range assistantMsg.ToolCalls[callIndex+1:] {
					*lctx.Messages = append(*lctx.Messages, types.Message{
						Role: "tool", Name: skipped.Function.Name, ToolCallID: skipped.ID,
						Content: "[TOOL NOT EXECUTED]: A preceding tool call was canceled.",
					})
				}
				if err := r.persist(lctx); err != nil {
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

			// If repeat count was 2, append the reflection warning directly to the tool output.
			if r.repeatCount == 2 {
				toolResult += fmt.Sprintf("\n\n[SYSTEM WARNING]: Do not repeat call to '%s'. Try a different tool or approach.", tc.Function.Name)
			}

			*lctx.Messages = append(*lctx.Messages, types.Message{
				Role:       "tool",
				Name:       tc.Function.Name,
				Content:    toolResult,
				ToolCallID: tc.ID,
			})
			if outcome.NeedsInput != nil || outcome.Blocked != nil || outcome.HookErr != nil {
				for _, skipped := range assistantMsg.ToolCalls[callIndex+1:] {
					*lctx.Messages = append(*lctx.Messages, types.Message{Role: "tool", Name: skipped.Function.Name, ToolCallID: skipped.ID, Content: "[TOOL NOT EXECUTED]: A preceding tool requested user input or a configured hook failed."})
				}
				if err := r.persist(lctx); err != nil {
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
			if outcome.Status == ToolStatusFailure {
				r.escalateAfterFailure(lctx)
			}
		}

		if err := r.persist(lctx); err != nil {
			return fmt.Errorf("persist tool results: %w", err)
		}

		return r.step(ctx, lctx, depth+1)
	}
	if chatResp.Choices[0].FinishReason == "length" {
		return fmt.Errorf("model response was truncated before completion")
	}
	if len(r.failedCalls) > 0 {
		return fmt.Errorf("tool call failed and remained unresolved: %s", firstFailedTool(r.failedCalls))
	}
	if strings.TrimSpace(assistantMsg.Content) == "" {
		return fmt.Errorf("model returned an empty terminal response")
	}
	return nil
}

func (r *ReActLoop) escalateAfterFailure(lctx *LoopContext) bool {
	if r.escalated || lctx.DisableEscalation || lctx.ModelID == nil || lctx.ModelsConfig == nil ||
		lctx.ModelsConfig.ComplexLocalModel == "" || *lctx.ModelID != lctx.ModelsConfig.DefaultLocalModel {
		return false
	}
	SwitchModel(lctx, lctx.ModelsConfig.ComplexLocalModel)
	if lctx.HTTPClient != nil {
		lctx.HTTPClient.Timeout = 1200 * time.Second
	}
	r.escalated = true
	fmt.Printf("\033[33m⚠️ Tool or model failure; escalated to [%s].\033[0m\n", *lctx.ModelID)
	return true
}

func firstFailedTool(failed map[string]string) string {
	for signature := range failed {
		return signature
	}
	return "unknown tool"
}

func (r *ReActLoop) persist(lctx *LoopContext) error {
	if lctx.SessionDir != "" {
		return SaveSessionHistory(lctx.SessionDir, *lctx.Messages)
	}
	return nil
}
