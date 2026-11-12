package agent

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"gobot/pkg/types"
)

type HierarchicalLoop struct {
	Planner        *PlanExecuteLoop
	Worker         *ReActLoop
	FastProbeTurns int
}

func NewHierarchicalLoop(fastProbeTurns, plannerTurns int) *HierarchicalLoop {
	if fastProbeTurns <= 0 {
		fastProbeTurns = 6
	}
	if plannerTurns <= 0 {
		plannerTurns = 9
	}
	return &HierarchicalLoop{
		Planner:        NewPlanExecuteLoop(plannerTurns),
		Worker:         NewReActLoop(plannerTurns),
		FastProbeTurns: fastProbeTurns,
	}
}

func (h *HierarchicalLoop) Run(ctx context.Context, lctx *LoopContext) error {
	return withLoopTask(ctx, lctx, func() error {
		// 1. Always try the local worker first. Prompt length alone does not switch tiers.
		probeTurns := h.FastProbeTurns
		if probeTurns > 4 {
			probeTurns = 4 // Keep the probe local and prevent its depth-limit ACP handoff.
		}
		quickWorker := NewReActLoop(probeTurns)
		probeContext := *lctx
		probeContext.DisableEscalation = true // The planner owns tier changes after the probe.
		probeContext.SkipTaskLifecycle = true
		if err := quickWorker.Run(ctx, &probeContext); err == nil {
			if len(*lctx.Messages) > 0 {
				lastMsg := (*lctx.Messages)[len(*lctx.Messages)-1]
				if lastMsg.Role == "assistant" && strings.TrimSpace(lastMsg.Content) != "" && len(lastMsg.ToolCalls) == 0 {
					return nil
				}
			}
		} else if isNonEscalatableOutcome(err) {
			lctx.PendingQuestion = probeContext.PendingQuestion
			return err
		} else if ctx.Err() != nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			return err
		}

		// 2. Escalate via the canonical escalation path.
		if escalateTierOrThinking(lctx, "task exceeds the fast probe threshold") {
			lctx.uiPrintf("\033[33m⚡ Task exceeds fast probe threshold. Escalated.\033[0m")
		}

		// 3. Generate Multi-Step Plan using Complex Model
		plan, err := h.Planner.generatePlan(ctx, lctx)
		if err != nil || plan == nil || len(plan.Steps) == 0 {
			if err == nil {
				err = fmt.Errorf("planner returned no steps")
			}
			return fmt.Errorf("hierarchical planning failed: %w", err)
		}
		if lctx.TaskState != nil {
			if err := lctx.TaskState.SetPlan(plan.Steps); err != nil {
				return fmt.Errorf("persist task plan: %w", err)
			}
		}

		// 4. Delegate Micro-Tasks to Local ReAct Worker with dynamic replanning
		replansAtIndex := 0
		totalReplans := 0
		for i := 0; i < len(plan.Steps); {
			if i >= h.Planner.MaxDepth {
				return fmt.Errorf("hierarchical plan reached maximum depth %d", h.Planner.MaxDepth)
			}
			stepDesc := plan.Steps[i]
			lctx.uiPrintf("\033[36m🎯 [Hierarchical Step %d/%d]: %s\033[0m", i+1, len(plan.Steps), stepDesc)

			*lctx.Messages = append(*lctx.Messages, types.Message{
				Role:    "user",
				Content: fmt.Sprintf("[SUB-TASK %d/%d]: %s. Focus strictly on completing this item.", i+1, len(plan.Steps), stepDesc),
			})

			if lctx.TaskState != nil {
				if err := lctx.TaskState.SetStep(i, TaskRunning, "", ""); err != nil {
					return fmt.Errorf("persist active task step: %w", err)
				}
			}
			workerContext := *lctx
			workerContext.SkipTaskLifecycle = true
			stepErr := h.Worker.Run(ctx, &workerContext)
			lctx.PendingQuestion = workerContext.PendingQuestion

			if stepErr != nil {
				if isNonEscalatableOutcome(stepErr) {
					var outcome *LoopOutcomeError
					if errors.As(stepErr, &outcome) && lctx.TaskState != nil {
						_ = lctx.TaskState.SetStep(i, outcome.State, outcome.Error(), "")
					}
					return stepErr
				}
				if ctx.Err() != nil || errors.Is(stepErr, context.Canceled) || errors.Is(stepErr, context.DeadlineExceeded) {
					if ctx.Err() != nil {
						return ctx.Err()
					}
					return stepErr
				}
				if replansAtIndex >= maxReplansPerStep || totalReplans >= maxReplansPerRun {
					return fmt.Errorf("plan execution halted at step %d after %d replans (%d total): %w", i+1, replansAtIndex, totalReplans, stepErr)
				}
				lctx.uiPrintf("\033[31m⚠️ Step %d failed: %v. Triggering dynamic re-plan...\033[0m", i+1, stepErr)

				if replanErr := h.Planner.applyReplan(ctx, lctx, plan, i); replanErr != nil {
					return fmt.Errorf("plan execution halted at step %d: %w", i+1, replanErr)
				}
				replansAtIndex++
				totalReplans++
				continue // execute revised first step at the same index
			}
			i++
			if lctx.TaskState != nil {
				if err := lctx.TaskState.SetStep(i-1, TaskCompleted, "", "worker returned a terminal response"); err != nil {
					return fmt.Errorf("persist completed task step: %w", err)
				}
			}
			// Subtask boundary: evaluate compaction under the economic gate. The
			// worker shares this context's message pointer, so this sees the full
			// accumulated history. Failures are opportunistic and logged, not fatal.
			if err := PruneContextAtBoundary(ctx, lctx); err != nil {
				lctx.uiPrintf("⚠️ boundary compaction skipped: %v", err)
			}
			replansAtIndex = 0
		}

		return nil
	})
}

func isNonEscalatableOutcome(err error) bool {
	var outcome *LoopOutcomeError
	return errors.As(err, &outcome) && (outcome.State == TaskNeedsInput || outcome.State == TaskBlocked)
}
