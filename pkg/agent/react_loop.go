package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"strings"

	"gobot/pkg/events"
	"gobot/pkg/types"
)

type ReActLoop struct {
	MaxDepth    int
	lastToolSig string
	repeatCount int
	failedCalls map[string]failedCallRecord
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

func (r *ReActLoop) Run(ctx context.Context, lctx *LoopContext) error {
	return withLoopTask(ctx, lctx, func() error {
		r.lastToolSig = ""
		r.repeatCount = 0
		r.failedCalls = make(map[string]failedCallRecord)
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
		if lctx.Emitter == nil {
			fmt.Println()
		}

		return err
	})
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

	var streamed streamDeltaCapture
	round, err := runModelCall(ctx, lctx, &streamed)
	if err != nil {
		// A partial streamed response is useful history, but is never
		// considered complete and is never parsed for tool calls.
		if round != nil && round.PartialAppended {
			return err
		}
		if !errors.Is(err, context.Canceled) && !errors.Is(err, context.DeadlineExceeded) && ctx.Err() == nil && r.escalateAfterFailure(lctx) {
			return r.step(ctx, lctx, depth)
		}
		return err
	}

	assistantMsg := round.Assistant

	// Output turn header with context usage stats
	if assistantMsg.Content != "" && streamed.content.Len() == 0 {
		lctx.uiPrintf("\n%s \033[1mGoBot [%s]\033[0m %s: %s",
			lctx.Security.GetMode().Emoji(), *lctx.ModelID, round.UsageTag, assistantMsg.Content)
	} else if len(assistantMsg.ToolCalls) > 0 {
		lctx.uiPrintf("\n%s \033[1mGoBot [%s]\033[0m %s",
			lctx.Security.GetMode().Emoji(), *lctx.ModelID, round.UsageTag)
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
			lctx.uiPrintln("\033[31m⛔ Hard Loop Breaker: Blocking repeated tool call.\033[0m")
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
		}

		var resultSuffix func(types.ToolCall) string
		if r.repeatCount == 2 {
			lctx.uiPrintf("\033[33m⚠️ Loop detected. Injecting reflection nudge into tool results.\033[0m")
			// The nudge rides inside tool responses; never append a user-role message here.
			resultSuffix = func(tc types.ToolCall) string {
				return fmt.Sprintf("\n\n[SYSTEM WARNING]: Do not repeat call to '%s'. Try a different tool or approach.", tc.Function.Name)
			}
		}

		if err := runToolBatch(ctx, lctx, assistantMsg, r.failedCalls, r.persist,
			func(loopCtx *LoopContext) { r.escalateAfterFailure(loopCtx) }, resultSuffix); err != nil {
			return err
		}
		return r.step(ctx, lctx, depth+1)
	}
	if round.FinishReason == "length" {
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
	if r.escalated || lctx.DisableEscalation || lctx.ModelID == nil {
		return false
	}
	// One canonical escalation path: prefer the configured larger tier when the
	// provider serves one, otherwise deepen the single model's thinking level.
	if escalateTierOrThinking(lctx, "tool or model failure") {
		r.escalated = true
		return true
	}
	return false
}

func (r *ReActLoop) persist(lctx *LoopContext) error {
	return persistLoopHistory(lctx)
}
