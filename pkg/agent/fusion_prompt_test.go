package agent

import (
	"context"
	"strings"
	"testing"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func newFusionPromptTestContext(llm *scriptedLLM, messages *[]types.Message, maxContext int) (*LoopContext, *FusionRuntime) {
	runtime := &FusionRuntime{}
	model := "local-default"
	registry := tools.NewRegistry()
	registry.Register(NewFusionDelegateTool(runtime))
	return &LoopContext{
		LLMClient: llm, ModelID: &model, Registry: registry, Security: NewSecurityGuard(),
		Messages: messages, MaxContextLength: maxContext, Role: RoleOrchestrator, Fusion: runtime,
		DisableEscalation: true,
	}, runtime
}

func TestReActFusionGuidanceIsRequestOnlyBudgetedAndNotDuplicated(t *testing.T) {
	baseSystem := "Preserve project instructions exactly."
	messages := []types.Message{{Role: "system", Content: baseSystem}, {Role: "user", Content: "Inspect the repository and report."}}
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("First response."), scriptedResponse("Second response.")}}
	lctx, _ := newFusionPromptTestContext(llm, &messages, 4096)
	loop := NewReActLoop(4)
	for turn := 0; turn < 2; turn++ {
		if err := loop.step(context.Background(), lctx, 0); err != nil {
			t.Fatalf("turn %d: %v", turn, err)
		}
	}
	if len(llm.requests) != 2 {
		t.Fatalf("request count = %d", len(llm.requests))
	}
	for i, request := range llm.requests {
		if countFusionGuidance(request.Messages) != 1 {
			t.Fatalf("request %d guidance count = %d", i, countFusionGuidance(request.Messages))
		}
		assertRequestBudgetIncludesMessages(t, request, lctx.MaxContextLength, 4096)
	}
	if messages[0].Content != baseSystem || countFusionGuidance(messages) != 0 {
		t.Fatalf("request-only guidance changed canonical history: %+v", messages)
	}

	lctx.Fusion = nil
	lctx.Role = RoleStandard
	llm.responses = append(llm.responses, scriptedResponse("Fusion is off."))
	if err := loop.step(context.Background(), lctx, 0); err != nil {
		t.Fatalf("off-mode turn: %v", err)
	}
	if countFusionGuidance(llm.requests[2].Messages) != 0 {
		t.Fatal("Fusion guidance remained in the request after Fusion was disabled")
	}
}

func TestPlanExecuteFusionGuidanceIsRequestOnlyAndBudgeted(t *testing.T) {
	baseSystem := "Do not alter existing system instructions."
	messages := []types.Message{{Role: "system", Content: baseSystem}, {Role: "user", Content: "Plan a small inspection."}}
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse(`{"task":"inspect","steps":["read files"]}`)}}
	lctx, _ := newFusionPromptTestContext(llm, &messages, 4096)
	if _, err := NewPlanExecuteLoop(4).generatePlan(context.Background(), lctx); err != nil {
		t.Fatal(err)
	}
	if len(llm.requests) != 1 || countFusionGuidance(llm.requests[0].Messages) != 1 {
		t.Fatalf("planner request missing unique Fusion guidance: %+v", llm.requests)
	}
	assertRequestBudgetIncludesMessages(t, llm.requests[0], lctx.MaxContextLength, 2048)
	if len(messages) != 2 || messages[0].Content != baseSystem || countFusionGuidance(messages) != 0 {
		t.Fatalf("planner overlay changed canonical history: %+v", messages)
	}
}

func assertRequestBudgetIncludesMessages(t *testing.T, request types.ChatRequest, maxContext, desiredOutput int) {
	t.Helper()
	inputTokens := EstimateMessageTokens(request.Messages, request.Tools)
	if request.MaxTokens <= 0 || inputTokens+request.MaxTokens > maxContext {
		t.Fatalf("request exceeds context budget: input=%d output=%d max=%d", inputTokens, request.MaxTokens, maxContext)
	}
	expected, err := CalculateDynamicMaxTokens(request.Messages, request.Tools, maxContext, desiredOutput)
	if err != nil {
		t.Fatal(err)
	}
	if request.MaxTokens != expected {
		t.Fatalf("request max_tokens=%d, want %d calculated from overlaid messages", request.MaxTokens, expected)
	}
}

func countFusionGuidance(messages []types.Message) int {
	count := 0
	for _, message := range messages {
		count += strings.Count(message.Content, fusionPromptGuidanceMarker)
	}
	return count
}
