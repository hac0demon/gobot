package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"gobot/pkg/acp"
	"gobot/pkg/config"
	"gobot/pkg/types"
)

const (
	maxPlanStepToolRounds = 6
	maxReplansPerStep     = 2
	maxReplansPerRun      = 4
)

type PlanExecuteLoop struct {
	MaxDepth int
}

func NewPlanExecuteLoop(maxDepth int) *PlanExecuteLoop {
	return &PlanExecuteLoop{MaxDepth: maxDepth}
}

type ExecutionPlan struct {
	Task  string   `json:"task"`
	Steps []string `json:"steps"`
}

func (p *PlanExecuteLoop) Run(ctx context.Context, lctx *LoopContext) error {
	return withLoopTask(ctx, lctx, func() error {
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
		if err := PruneContextIfNecessary(ctx, lctx); err != nil {
			return err
		}

		// 1. Attempt plan generation on the current active model.
		plan, err := p.generatePlan(ctx, lctx)

		// 2. Escalate only on planner failure, unless the caller disabled escalation.
		if err != nil || plan == nil || len(plan.Steps) == 0 {
			// A canceled turn must propagate as cancellation: never escalate or call
			// the planner again when the context is already done.
			if ctx.Err() != nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				if err == nil {
					err = ctx.Err()
				}
				return err
			}
			if escalateTierOrThinking(lctx, "initial model planning failed") {
				plan, err = p.generatePlan(ctx, lctx)
			}

			if err != nil || plan == nil || len(plan.Steps) == 0 {
				if err == nil {
					err = fmt.Errorf("planner returned no steps")
				}
				return fmt.Errorf("planning phase failed: %w", err)
			}
		}

		if err := p.persist(lctx); err != nil {
			return fmt.Errorf("persist generated plan: %w", err)
		}
		if lctx.TaskState != nil {
			if err := lctx.TaskState.SetPlan(plan.Steps); err != nil {
				return fmt.Errorf("persist task plan: %w", err)
			}
		}

		lctx.uiPrintf("\n\033[35m📋 Initial Plan Generated (%d steps):\033[0m", len(plan.Steps))
		for i, step := range plan.Steps {
			lctx.uiPrintf("   %d. %s", i+1, step)
		}
		lctx.uiPrintln()

		// 3. Sequential Step Execution
		replansAtIndex := 0
		totalReplans := 0
		for i := 0; i < len(plan.Steps); {
			if i >= p.MaxDepth {
				if lctx.DisableEscalation {
					return fmt.Errorf("plan reached maximum depth %d while escalation is disabled", p.MaxDepth)
				}
				lctx.uiPrintln("\033[31m⚠️ Maximum plan depth reached. Delegating remaining tasks via ACP...\033[0m")
				// ACP handoff runs outside this loop's authorization and checkpoint
				// scope, so it must pass the security guard first: interactive users
				// approve it explicitly, and headless (non-interactive) fails closed.
				if lctx.Security == nil {
					return errors.New("ACP delegation refused: security guard is unavailable")
				}
				delegateDetail := fmt.Sprintf("delegate remaining plan steps to ACP agent claude-agent-acp: %v", plan.Steps[i:])
				allowed, reason := lctx.Security.AuthorizeExecutionContext(ctx, "acp_delegate", true, delegateDetail)
				if !allowed {
					if ctx.Err() != nil {
						return ctx.Err()
					}
					return fmt.Errorf("ACP delegation was not authorized: %s", reason)
				}
				if err := p.persist(lctx); err != nil {
					return fmt.Errorf("persist history before ACP delegation: %w", err)
				}
				sandbox := config.AgentSandboxConfig{}
				adapter := "claude-agent-acp"
				if lctx.ModelsConfig != nil {
					sandbox = lctx.ModelsConfig.AgentSandbox
					resolved, resolveErr := lctx.ModelsConfig.ResolveAgentAdapter()
					if resolveErr != nil {
						return fmt.Errorf("ACP delegation adapter unavailable: %w", resolveErr)
					}
					adapter = resolved
				}
				command := acp.SandboxCommand(sandbox, adapter)
				return acp.DelegateTaskWithCommand(ctx, command, fmt.Sprintf("%s\n\nRemaining plan steps: %v", plan.Task, plan.Steps[i:]), nil, acp.ClientOptions{})
			}

			currentStep := plan.Steps[i]
			if lctx.TaskState != nil {
				if err := lctx.TaskState.SetStep(i, TaskRunning, "", ""); err != nil {
					return fmt.Errorf("persist active task step: %w", err)
				}
			}
			lctx.uiPrintf("\033[36m🚀 Executing Step %d/%d: %s\033[0m", i+1, len(plan.Steps), currentStep)

			stepCompleted, err := p.executeStep(ctx, lctx, i+1, len(plan.Steps), currentStep)
			if err != nil {
				lctx.uiPrintf("\033[31m❌ Error executing step %d: %v\033[0m", i+1, err)
			}

			if persistErr := p.persist(lctx); persistErr != nil {
				return fmt.Errorf("persist executed step: %w", persistErr)
			}
			if ctx.Err() != nil || errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
				if ctx.Err() != nil {
					return ctx.Err()
				}
				return err
			}
			var typedOutcome *LoopOutcomeError
			if errors.As(err, &typedOutcome) {
				if lctx.TaskState != nil {
					_ = lctx.TaskState.SetStep(i, typedOutcome.State, typedOutcome.Error(), "")
				}
				return typedOutcome
			}
			if stepCompleted {
				if lctx.TaskState != nil {
					if err := lctx.TaskState.SetStep(i, TaskCompleted, "", "model returned a terminal response with no unresolved tool failures"); err != nil {
						return fmt.Errorf("persist completed task step: %w", err)
					}
				}
				// Step boundary: evaluate compaction under the economic gate. A
				// failure here is opportunistic — the history still fits — so log and
				// continue; the next request-prep prune still guards hard overflow.
				if err := PruneContextAtBoundary(ctx, lctx); err != nil {
					lctx.uiPrintf("⚠️ boundary compaction skipped: %v", err)
				}
				i++
				replansAtIndex = 0
				continue
			}
			if replansAtIndex >= maxReplansPerStep || totalReplans >= maxReplansPerRun {
				if err == nil {
					err = fmt.Errorf("step did not complete")
				}
				return fmt.Errorf("step %d failed after %d replans (%d total): %w", i+1, replansAtIndex, totalReplans, err)
			}

			lctx.uiPrintf("\033[33m⚠️ Step %d failed to complete. Triggering re-evaluation...\033[0m", i+1)
			escalateTierOrThinking(lctx, "step failed; replanning needs more headroom")

			if replanErr := p.applyReplan(ctx, lctx, plan, i); replanErr != nil {
				return fmt.Errorf("replanning failed after step %d: %w", i+1, replanErr)
			}
			replansAtIndex++
			totalReplans++
			lctx.uiPrintf("\033[32m🔄 Plan updated; executing revised step: %s\033[0m", plan.Steps[i])
			if err := p.persist(lctx); err != nil {
				return fmt.Errorf("persist replanned history: %w", err)
			}
		}

		if err := p.persist(lctx); err != nil {
			return fmt.Errorf("persist completed history: %w", err)
		}
		lctx.uiPrintln("\033[32m✔ Plan-and-Execute task sequence completed!\033[0m")
		return nil
	})
}

func (p *PlanExecuteLoop) generatePlan(ctx context.Context, lctx *LoopContext) (*ExecutionPlan, error) {
	if err := lctx.safePoint(ctx); err != nil {
		return nil, err
	}
	if lctx.Messages == nil || len(*lctx.Messages) == 0 {
		return nil, fmt.Errorf("planner received empty conversation history")
	}
	lastUserMsg := (*lctx.Messages)[len(*lctx.Messages)-1].Content

	planDirective := ""
	if lctx.PromptManager != nil {
		if loaded, err := lctx.PromptManager.LoadPlanPrompt(); err == nil {
			planDirective = loaded + "\n\n"
		}
	}

	plannerPrompt := fmt.Sprintf(`%s[USER TASK]: %s

Decompose this task into a concise, ordered list of concrete execution steps.
Return ONLY a valid JSON object matching this schema:
{
  "task": "short summary of goal",
  "steps": [
    "Step 1 action",
    "Step 2 action"
  ]
}`, planDirective, lastUserMsg)

	// Preserve entire session history so planner sees prior turns and context
	planMessages := make([]types.Message, len(*lctx.Messages))
	copy(planMessages, *lctx.Messages)
	planMessages[len(planMessages)-1] = types.Message{Role: "user", Content: plannerPrompt}
	requestMessages := requestMessagesForLoop(planMessages, lctx)

	maxTokens, err := CalculateDynamicMaxTokens(requestMessages, nil, lctx.MaxContextLength, 2048)
	if err != nil {
		return nil, fmt.Errorf("planning context allocation error: %w", err)
	}

	// --- USE THE ADAPTER TO SANITIZE MESSAGES BEFORE SENDING ---
	adapter := GetToolAdapter(*lctx.ModelID)
	safeMessages := adapter.PrepareMessagesForRequest(requestMessages)

	reqPayload := types.ChatRequest{
		Model:       *lctx.ModelID,
		Messages:    safeMessages,
		Temperature: 0,
		MaxTokens:   maxTokens,
	}
	reqPayload = PrepareLoopRequest(lctx, reqPayload)

	lctx.uiPrintf("%s \033[36mGoBot Planner [%s] Generating Execution Plan...\033[0m", lctx.Security.GetMode().Emoji(), *lctx.ModelID)

	chatResp, err := lctx.LLMClient.CallLLM(ctx, reqPayload)
	if err != nil || len(chatResp.Choices) == 0 {
		if err != nil {
			return nil, fmt.Errorf("planner failed or returned empty response: %w", err)
		}
		return nil, fmt.Errorf("planner returned empty response")
	}

	content := extractPlanJSONBlock(chatResp.Choices[0].Message.Content)

	var plan ExecutionPlan
	parseErr := json.Unmarshal([]byte(content), &plan)

	if parseErr != nil || len(plan.Steps) == 0 {
		// Fallback: models that do not honour the JSON contract usually answer with a
		// plain numbered or bulleted list. Accept either so any local model can drive
		// the plan loop.
		plan.Steps = planStepsFromLines(content)

		if len(plan.Steps) == 0 {
			// Now we'll actually see the real JSON parse error instead of %!w(<nil>)
			return nil, fmt.Errorf("planner failed to generate valid steps. JSON error: %v", parseErr)
		}
		plan.Task = lastUserMsg
	}

	return &plan, nil
}

func (p *PlanExecuteLoop) executeStep(ctx context.Context, lctx *LoopContext, stepNum, totalSteps int, stepDesc string) (bool, error) {
	stepDirective := fmt.Sprintf("[ACTIVE PLAN STEP %d/%d]: %s\nExecute only the tools required to complete this step.", stepNum, totalSteps, stepDesc)
	*lctx.Messages = append(*lctx.Messages, types.Message{Role: "user", Content: stepDirective})
	failedCalls := make(map[string]failedCallRecord)
	for round := 0; round < maxPlanStepToolRounds; round++ {
		if err := lctx.safePoint(ctx); err != nil {
			return false, err
		}
		if err := PruneContextIfNecessary(ctx, lctx); err != nil {
			return false, err
		}
		var streamed streamDeltaCapture
		modelRound, err := runModelCall(ctx, lctx, &streamed)
		if err != nil {
			return false, err
		}
		assistantMsg := modelRound.Assistant
		if assistantMsg.Content != "" && streamed.content.Len() == 0 {
			emoji := "🤖"
			if lctx.Security != nil {
				emoji = lctx.Security.GetMode().Emoji()
			}
			lctx.uiPrintf("\n%s \033[1mGoBot Executor:\033[%s]\033[0m %s: %s", emoji, *lctx.ModelID, modelRound.UsageTag, assistantMsg.Content)
		}
		*lctx.Messages = append(*lctx.Messages, assistantMsg)
		if len(assistantMsg.ToolCalls) == 0 {
			if modelRound.FinishReason == "length" {
				return false, fmt.Errorf("model response was truncated before step completion")
			}
			if len(failedCalls) > 0 {
				return false, fmt.Errorf("step has unresolved tool failure: %s", firstFailedTool(failedCalls))
			}
			// An empty terminal response completes nothing; match the ReAct loop.
			if strings.TrimSpace(assistantMsg.Content) == "" {
				return false, fmt.Errorf("model returned an empty terminal response")
			}
			return true, nil
		}
		var escalate func(*LoopContext)
		if !lctx.DisableEscalation {
			// With a single-model provider there is no bigger tier to move to, so
			// the next round of this step thinks harder instead.
			escalate = func(loopCtx *LoopContext) { escalateThinking(loopCtx, "tool failure in plan step") }
		}
		if err := runToolBatch(ctx, lctx, assistantMsg, failedCalls, p.persist, escalate, nil); err != nil {
			return false, err
		}
	}
	if len(failedCalls) > 0 {
		return false, fmt.Errorf("step exceeded %d tool rounds with unresolved failure: %s", maxPlanStepToolRounds, firstFailedTool(failedCalls))
	}
	return false, fmt.Errorf("step exceeded %d tool rounds before completion", maxPlanStepToolRounds)
}

func (p *PlanExecuteLoop) replan(ctx context.Context, lctx *LoopContext, originalTask string, currentIdx int, steps []string) ([]string, error) {
	if err := lctx.safePoint(ctx); err != nil {
		return nil, err
	}
	replanPrompt := fmt.Sprintf(`[GOAL]: %s
[COMPLETED STEPS]: %v
[FAILED STEP]: %s

Re-evaluate the problem and output an updated JSON list of remaining steps:
{
  "steps": ["Revised step 1", "Revised step 2"]
}`, originalTask, steps[:currentIdx], steps[currentIdx])

	// Preserve session context during replan
	replanMessages := make([]types.Message, len(*lctx.Messages))
	copy(replanMessages, *lctx.Messages)
	replanMessages = append(replanMessages, types.Message{Role: "user", Content: replanPrompt})
	requestMessages := requestMessagesForLoop(replanMessages, lctx)

	maxTokens, err := CalculateDynamicMaxTokens(requestMessages, nil, lctx.MaxContextLength, 2048)
	if err != nil {
		return nil, fmt.Errorf("replan context allocation error: %w", err)
	}

	// --- USE THE ADAPTER TO SANITIZE MESSAGES BEFORE SENDING ---
	adapter := GetToolAdapter(*lctx.ModelID)
	safeMessages := adapter.PrepareMessagesForRequest(requestMessages)

	reqPayload := types.ChatRequest{
		Model:       *lctx.ModelID,
		Messages:    safeMessages,
		Temperature: 0,
		MaxTokens:   maxTokens,
	}
	reqPayload = PrepareLoopRequest(lctx, reqPayload)

	chatResp, err := lctx.LLMClient.CallLLM(ctx, reqPayload)
	if err != nil {
		return nil, err
	}
	if len(chatResp.Choices) == 0 {
		return nil, fmt.Errorf("failed to decode replan response")
	}

	content := extractPlanJSONBlock(chatResp.Choices[0].Message.Content)

	var result struct {
		Steps []string `json:"steps"`
	}
	if err := json.Unmarshal([]byte(content), &result); err != nil {
		// Same tolerance as generatePlan: a plain list is still a usable plan.
		steps := planStepsFromLines(content)
		if len(steps) == 0 {
			return nil, err
		}
		return steps, nil
	}

	return result.Steps, nil
}

// extractPlanJSONBlock isolates the JSON object the planner was asked to
// return. It prefers the outermost brace span (ignoring model-specific tags)
// and falls back to stripping markdown fences.
func extractPlanJSONBlock(content string) string {
	content = CleanModelResponseContent(content)
	if startIdx := strings.Index(content, "{"); startIdx != -1 {
		if endIdx := strings.LastIndex(content, "}"); endIdx > startIdx {
			return content[startIdx : endIdx+1]
		}
	}
	content = strings.TrimPrefix(content, "```json")
	content = strings.TrimPrefix(content, "```")
	content = strings.TrimSuffix(content, "```")
	return content
}

// planStepsFromLines collects plain list lines as plan steps, the shared
// fallback for both plan and replan parsing.
func planStepsFromLines(content string) []string {
	var steps []string
	for _, line := range strings.Split(content, "\n") {
		if step, ok := planStepFromLine(line); ok {
			steps = append(steps, step)
		}
	}
	return steps
}

// applyReplan is the single replan orchestration implementation: it calls the
// planner, splices the revised steps in place of steps from stepIndex onward,
// and persists the revised plan. Replan budgets and error wording stay with
// each loop.
func (p *PlanExecuteLoop) applyReplan(ctx context.Context, lctx *LoopContext, plan *ExecutionPlan, stepIndex int) error {
	newSteps, err := p.replan(ctx, lctx, plan.Task, stepIndex, plan.Steps)
	if err != nil {
		return err
	}
	if len(newSteps) == 0 {
		return fmt.Errorf("replan returned no revised steps")
	}
	plan.Steps = append(append([]string(nil), plan.Steps[:stepIndex]...), newSteps...)
	if lctx.TaskState != nil {
		if err := lctx.TaskState.SetPlan(plan.Steps); err != nil {
			return fmt.Errorf("persist replanned task plan: %w", err)
		}
	}
	return nil
}

// planStepFromLine turns a plain list line into a plan step. Numbered lines are kept
// verbatim; bullet lines lose their marker.
func planStepFromLine(line string) (string, bool) {
	line = strings.TrimSpace(line)
	line = strings.TrimLeft(line, "#")
	line = strings.TrimSpace(line)
	if line == "" || line == "```" {
		return "", false
	}
	if line[0] >= '1' && line[0] <= '9' {
		return line, true
	}
	for _, marker := range []string{"-", "*", "•", "◦", "–"} {
		if strings.HasPrefix(line, marker) {
			step := strings.TrimSpace(strings.TrimPrefix(line, marker))
			if step == "" {
				return "", false
			}
			return step, true
		}
	}
	return "", false
}

func (p *PlanExecuteLoop) persist(lctx *LoopContext) error {
	return persistLoopHistory(lctx)
}
