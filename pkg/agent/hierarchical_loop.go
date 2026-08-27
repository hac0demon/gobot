package agent

import (
	"context"
	"fmt"
	"gobot/pkg/types"
	"time"
)

// HierarchicalLoop coordinates high-level planning with isolated ReAct worker sub-loops
type HierarchicalLoop struct {
	Planner *PlanExecuteLoop
	Worker  *ReActLoop
}

func NewHierarchicalLoop(maxPlanSteps, workerDepth int) *HierarchicalLoop {
	return &HierarchicalLoop{
		Planner: NewPlanExecuteLoop(maxPlanSteps),
		Worker:  NewReActLoop(workerDepth),
	}
}

func (h *HierarchicalLoop) Run(ctx context.Context, lctx *LoopContext) error {
	// 1. Fast Probe: Try completing simple tasks in 4 quick ReAct turns on default model
	quickWorker := NewReActLoop(4)
	if err := quickWorker.Run(ctx, lctx); err == nil {
		lastMsg := (*lctx.Messages)[len(*lctx.Messages)-1]
		if len(lastMsg.ToolCalls) == 0 {
			return nil // Solved in 1-2 turns on default model
		}
	}

	// 2. Explicit Tier Escalation: Switch to 31B reasoning model for Planning & Execution
	if lctx.ModelsConfig != nil && lctx.ModelsConfig.ComplexLocalModel != "" {
		*lctx.ModelID = lctx.ModelsConfig.ComplexLocalModel
		lctx.HTTPClient.Timeout = 1200 * time.Second
		fmt.Printf("\033[33m⚡ Task exceeds fast probe threshold. Escalating tier -> [%s]\033[0m\n", *lctx.ModelID)
	}

	// 3. Generate Multi-Step Plan using 31B Model
	plan, err := h.Planner.generatePlan(ctx, lctx)
	if err != nil || len(plan.Steps) == 0 {
		return fmt.Errorf("hierarchical planning failed: %w", err)
	}

	// 4. Delegate Micro-Tasks to Local ReAct Worker (running on 31B)
	for i := 0; i < len(plan.Steps); i++ {
		stepDesc := plan.Steps[i]
		fmt.Printf("\033[36m🎯 [Hierarchical Step %d/%d]: %s\033[0m\n", i+1, len(plan.Steps), stepDesc)

		*lctx.Messages = append(*lctx.Messages, types.Message{
			Role:    "user",
			Content: fmt.Sprintf("[SUB-TASK %d/%d]: %s. Focus strictly on completing this item.", i+1, len(plan.Steps), stepDesc),
		})

		stepErr := h.Worker.Run(ctx, lctx)

		if stepErr != nil {
			fmt.Printf("\033[31m⚠️ Step %d failed: %v. Triggering dynamic re-plan...\033[0m\n", i+1, stepErr)

			newSteps, replanErr := h.Planner.replan(ctx, lctx, plan.Task, i, plan.Steps)
			if replanErr == nil && len(newSteps) > 0 {
				plan.Steps = append(plan.Steps[:i], newSteps...)
				i--
				continue
			}
			return fmt.Errorf("plan execution halted at step %d: %w", i+1, stepErr)
		}
	}

	return nil
}
