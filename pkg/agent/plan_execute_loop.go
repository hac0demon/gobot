package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"gobot/pkg/acp"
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

func (p *PlanExecuteLoop) Run(ctx context.Context, lctx *LoopContext) (runErr error) {
	if err := beginLoopTask(lctx); err != nil {
		return &LoopOutcomeError{State: TaskFailed, Err: err}
	}
	defer func() { runErr = finishLoopTask(ctx, lctx, runErr) }()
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
		if !lctx.DisableEscalation && lctx.ModelsConfig != nil && lctx.ModelsConfig.ComplexLocalModel != "" && lctx.ModelID != nil && *lctx.ModelID != lctx.ModelsConfig.ComplexLocalModel {
			fmt.Printf("\033[33m⚡ Initial model planning failed. Escalating to [%s] for plan generation...\033[0m\n", lctx.ModelsConfig.ComplexLocalModel)
			SwitchModel(lctx, lctx.ModelsConfig.ComplexLocalModel)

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

	fmt.Printf("\n\033[35m📋 Initial Plan Generated (%d steps):\033[0m\n", len(plan.Steps))
	for i, step := range plan.Steps {
		fmt.Printf("   %d. %s\n", i+1, step)
	}
	fmt.Println()

	// 3. Sequential Step Execution
	replansAtIndex := 0
	totalReplans := 0
	for i := 0; i < len(plan.Steps); {
		if i >= p.MaxDepth {
			if lctx.DisableEscalation {
				return fmt.Errorf("plan reached maximum depth %d while escalation is disabled", p.MaxDepth)
			}
			fmt.Println("\033[31m⚠️ Maximum plan depth reached. Delegating remaining tasks via ACP...\033[0m")
			return acp.DelegateTask(ctx, "claude-agent-acp", fmt.Sprintf("%s\n\nRemaining plan steps: %v", plan.Task, plan.Steps[i:]))
		}

		currentStep := plan.Steps[i]
		if lctx.TaskState != nil {
			if err := lctx.TaskState.SetStep(i, TaskRunning, "", ""); err != nil {
				return fmt.Errorf("persist active task step: %w", err)
			}
		}
		fmt.Printf("\033[36m🚀 Executing Step %d/%d: %s\033[0m\n", i+1, len(plan.Steps), currentStep)

		stepCompleted, err := p.executeStep(ctx, lctx, i+1, len(plan.Steps), currentStep)
		if err != nil {
			fmt.Printf("\033[31m❌ Error executing step %d: %v\033[0m\n", i+1, err)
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

		fmt.Printf("\033[33m⚠️ Step %d failed to complete. Triggering re-evaluation...\033[0m\n", i+1)
		if !lctx.DisableEscalation && lctx.ModelsConfig != nil && lctx.ModelsConfig.ComplexLocalModel != "" && lctx.ModelID != nil && *lctx.ModelID != lctx.ModelsConfig.ComplexLocalModel {
			fmt.Printf("\033[33m⚡ Escalating model to [%s] for dynamic replanning...\033[0m\n", lctx.ModelsConfig.ComplexLocalModel)
			SwitchModel(lctx, lctx.ModelsConfig.ComplexLocalModel)
		}

		newSteps, replanErr := p.replan(ctx, lctx, plan.Task, i, plan.Steps)
		if replanErr != nil {
			return fmt.Errorf("replanning failed after step %d: %w", i+1, replanErr)
		}
		if len(newSteps) == 0 {
			return fmt.Errorf("replanning failed after step %d: planner returned no revised steps", i+1)
		}
		plan.Steps = append(append([]string(nil), plan.Steps[:i]...), newSteps...)
		if lctx.TaskState != nil {
			if err := lctx.TaskState.SetPlan(plan.Steps); err != nil {
				return fmt.Errorf("persist replanned task plan: %w", err)
			}
		}
		replansAtIndex++
		totalReplans++
		fmt.Printf("\033[32m🔄 Plan updated; executing revised step: %s\033[0m\n", plan.Steps[i])
		if err := p.persist(lctx); err != nil {
			return fmt.Errorf("persist replanned history: %w", err)
		}
	}

	if err := p.persist(lctx); err != nil {
		return fmt.Errorf("persist completed history: %w", err)
	}
	fmt.Println("\033[32m✔ Plan-and-Execute task sequence completed!\033[0m")
	return nil
}

func (p *PlanExecuteLoop) generatePlan(ctx context.Context, lctx *LoopContext) (*ExecutionPlan, error) {
	if err := lctx.safePoint(ctx); err != nil {
		return nil, err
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

	fmt.Printf("%s \033[36mGoBot Planner [%s] Generating Execution Plan...\033[0m\n", lctx.Security.GetMode().Emoji(), *lctx.ModelID)

	chatResp, err := lctx.LLMClient.CallLLM(ctx, reqPayload)
	if err != nil || len(chatResp.Choices) == 0 {
		return nil, fmt.Errorf("planner failed or returned empty response: %v", err)
	}

	content := CleanModelResponseContent(chatResp.Choices[0].Message.Content)

	// 1. Force extract the JSON block to ignore model-specific tags (like <|message|> or analysis blocks)
	startIdx := strings.Index(content, "{")
	endIdx := strings.LastIndex(content, "}")
	if startIdx != -1 && endIdx != -1 && endIdx > startIdx {
		content = content[startIdx : endIdx+1]
	} else {
		// Fallback cleanups if no braces are found
		content = CleanModelResponseContent(content)
		content = strings.TrimPrefix(content, "```json")
		content = strings.TrimPrefix(content, "```")
		content = strings.TrimSuffix(content, "```")
	}

	var plan ExecutionPlan
	parseErr := json.Unmarshal([]byte(content), &plan)

	if parseErr != nil || len(plan.Steps) == 0 {
		// Fallback: Try parsing plain numbered lists if JSON unmarshalling completely fails
		lines := strings.Split(content, "\n")
		for _, line := range lines {
			line = strings.TrimSpace(line)
			if len(line) > 0 && (line[0] >= '1' && line[0] <= '9') {
				plan.Steps = append(plan.Steps, line)
			}
		}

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
	failedCalls := make(map[string]string)
	for round := 0; round < maxPlanStepToolRounds; round++ {
		if err := lctx.safePoint(ctx); err != nil {
			return false, err
		}
		if err := PruneContextIfNecessary(ctx, lctx); err != nil {
			return false, err
		}
		toolDefinitions, err := lctx.ToolDefinitions()
		if err != nil {
			return false, err
		}
		var toolsDef interface{} = toolDefinitions
		adapter := GetToolAdapter(*lctx.ModelID)
		requestMessages := requestMessagesForLoop(*lctx.Messages, lctx)
		InjectAdapterInstructions(&requestMessages, adapter)
		maxTokens, err := CalculateDynamicMaxTokens(requestMessages, toolsDef, lctx.MaxContextLength, 4096)
		if err != nil {
			return false, fmt.Errorf("context allocation error: %w", err)
		}
		reqPayload := types.ChatRequest{
			Model: *lctx.ModelID, Messages: adapter.PrepareMessagesForRequest(requestMessages),
			Tools: toolsDef, Temperature: 0, MaxTokens: maxTokens,
		}
		var streamed streamDeltaCapture
		reqPayload.OnDelta = streamed.onDelta(lctx.OnDelta)
		reqPayload = PrepareLoopRequest(lctx, reqPayload)
		chatResp, err := lctx.LLMClient.CallLLM(ctx, reqPayload)
		if err != nil {
			if partial, ok := streamed.message(); ok {
				*lctx.Messages = append(*lctx.Messages, partial)
				if persistErr := p.persist(lctx); persistErr != nil {
					return false, fmt.Errorf("persist incomplete streamed response: %w (generation failed: %v)", persistErr, err)
				}
				return false, err
			}
			return false, err
		}
		if chatResp == nil || len(chatResp.Choices) == 0 {
			return false, fmt.Errorf("failed to decode response")
		}
		usedTokens := EstimateMessageTokens(requestMessages, toolsDef)
		usageTag := formatContextUsage(usedTokens, lctx.MaxContextLength)
		assistantMsg := chatResp.Choices[0].Message
		finishReason := chatResp.Choices[0].FinishReason
		if len(assistantMsg.ToolCalls) == 0 {
			definitions := requestToolDefinitions(toolsDef)
			extractedCalls, cleanedContent := ParseToolCallsForRequest(adapter, assistantMsg.Content, definitions)
			if len(extractedCalls) > 0 {
				assistantMsg.ToolCalls = extractedCalls
				assistantMsg.Content = cleanedContent
			}
		}
		assistantMsg.Content = CleanModelResponseContent(assistantMsg.Content)
		if assistantMsg.Content != "" && streamed.content.Len() == 0 {
			emoji := "🤖"
			if lctx.Security != nil {
				emoji = lctx.Security.GetMode().Emoji()
			}
			fmt.Printf("\n%s \033[1mGoBot Executor:\033[%s]\033[0m %s: %s\n", emoji, *lctx.ModelID, usageTag, assistantMsg.Content)
		}
		*lctx.Messages = append(*lctx.Messages, assistantMsg)
		if len(assistantMsg.ToolCalls) == 0 {
			if finishReason == "length" {
				return false, fmt.Errorf("model response was truncated before step completion")
			}
			if len(failedCalls) > 0 {
				return false, fmt.Errorf("step has unresolved tool failure: %s", firstFailedTool(failedCalls))
			}
			return true, nil
		}
		for callIndex, toolCall := range assistantMsg.ToolCalls {
			outcome := ExecuteToolCallWithOutcome(ctx, lctx, toolCall)
			if outcome.Status == ToolStatusSuccess {
				delete(failedCalls, toolCall.Function.Name)
			} else {
				failedCalls[toolCall.Function.Name] = outcome.Text
			}
			*lctx.Messages = append(*lctx.Messages, types.Message{Role: "tool", Name: toolCall.Function.Name, ToolCallID: toolCall.ID, Content: outcome.Text})
			if outcome.Status == ToolStatusCanceled {
				for _, skipped := range assistantMsg.ToolCalls[callIndex+1:] {
					*lctx.Messages = append(*lctx.Messages, types.Message{
						Role: "tool", Name: skipped.Function.Name, ToolCallID: skipped.ID,
						Content: "[TOOL NOT EXECUTED]: A preceding tool call was canceled.",
					})
				}
				if err := p.persist(lctx); err != nil {
					return false, fmt.Errorf("persist canceled tool results: %w", err)
				}
				if outcome.Err != nil {
					return false, outcome.Err
				}
				if err := ctx.Err(); err != nil {
					return false, err
				}
				return false, fmt.Errorf("tool %q was canceled", toolCall.Function.Name)
			}
			if outcome.NeedsInput != nil || outcome.Blocked != nil || outcome.HookErr != nil {
				for _, skipped := range assistantMsg.ToolCalls[callIndex+1:] {
					*lctx.Messages = append(*lctx.Messages, types.Message{Role: "tool", Name: skipped.Function.Name, ToolCallID: skipped.ID, Content: "[TOOL NOT EXECUTED]: A preceding tool requested user input or a configured hook failed."})
				}
				if err := p.persist(lctx); err != nil {
					return false, fmt.Errorf("persist stopped tool batch: %w", err)
				}
				if outcome.NeedsInput != nil {
					lctx.PendingQuestion = outcome.NeedsInput
					return false, &LoopOutcomeError{State: TaskNeedsInput, Question: outcome.NeedsInput}
				}
				if outcome.Blocked != nil {
					return false, &LoopOutcomeError{State: TaskBlocked, Err: errors.New(outcome.Blocked.Reason), Evidence: outcome.Blocked.Evidence}
				}
				return false, &LoopOutcomeError{State: TaskBlocked, Err: outcome.HookErr}
			}
		}
		if err := p.persist(lctx); err != nil {
			return false, fmt.Errorf("persist tool batch: %w", err)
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

	content := CleanModelResponseContent(chatResp.Choices[0].Message.Content)
	content = strings.TrimPrefix(content, "```json")
	content = strings.TrimPrefix(content, "```")
	content = strings.TrimSuffix(content, "```")

	var result struct {
		Steps []string `json:"steps"`
	}
	if err := json.Unmarshal([]byte(content), &result); err != nil {
		return nil, err
	}

	return result.Steps, nil
}

func (p *PlanExecuteLoop) persist(lctx *LoopContext) error {
	if lctx.SessionDir != "" {
		return SaveSessionHistory(lctx.SessionDir, *lctx.Messages)
	}
	return nil
}
