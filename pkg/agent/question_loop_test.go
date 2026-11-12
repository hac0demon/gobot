package agent

import (
	"context"
	"encoding/json"
	"errors"
	"testing"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

type oneResponseClient struct{ response *types.ChatResponse }

func (c oneResponseClient) CallLLM(context.Context, types.ChatRequest) (*types.ChatResponse, error) {
	return c.response, nil
}

type countedDangerousTool struct{ calls int }

func (t *countedDangerousTool) Name() string      { return "counted_dangerous" }
func (t *countedDangerousTool) IsDangerous() bool { return true }
func (t *countedDangerousTool) Definition() tools.ToolDefinition {
	return tools.ToolDefinition{Type: "function", Function: tools.FunctionDef{Name: t.Name(), Parameters: map[string]any{"type": "object"}}}
}
func (t *countedDangerousTool) Execute(context.Context, json.RawMessage) (string, error) {
	t.calls++
	return "mutated", nil
}

func TestAskUserStopsFollowingToolCallsAndPreservesPairing(t *testing.T) {
	registry := tools.NewRegistry()
	registry.Register(&tools.AskUserTool{})
	dangerous := &countedDangerousTool{}
	registry.Register(dangerous)
	model := "test-model"
	messages := []types.Message{{Role: "user", Content: "Please choose."}}
	client := oneResponseClient{response: &types.ChatResponse{Choices: []types.ChatChoice{{FinishReason: "tool_calls", Message: types.Message{Role: "assistant", ToolCalls: []types.ToolCall{
		{ID: "call-question", Type: "function", Function: types.ToolCallFunction{Name: "ask_user", Arguments: `{"prompt":"Which option?","options":["A","B"]}`}},
		{ID: "call-write", Type: "function", Function: types.ToolCallFunction{Name: "counted_dangerous", Arguments: `{}`}},
	}}}}}}
	lctx := &LoopContext{LLMClient: client, ModelID: &model, Registry: registry, Security: NewSecurityGuard(), Messages: &messages, MaxContextLength: 8192, SessionDir: t.TempDir()}
	err := NewReActLoop(4).Run(context.Background(), lctx)
	var outcome *LoopOutcomeError
	if err == nil || !errorsAs(err, &outcome) || outcome.State != TaskNeedsInput {
		t.Fatalf("expected needs_input, got %v", err)
	}
	if dangerous.calls != 0 {
		t.Fatalf("following tool executed %d times after explicit question", dangerous.calls)
	}
	if len(messages) < 4 {
		t.Fatalf("expected assistant call and paired results, got %d messages", len(messages))
	}
	assistant := messages[1]
	if assistant.Role != "assistant" || len(assistant.ToolCalls) != 2 {
		t.Fatalf("assistant tool calls lost: %#v", assistant)
	}
	if messages[2].Role != "tool" || messages[2].ToolCallID != "call-question" {
		t.Fatalf("ask_user result is not paired: %#v", messages[2])
	}
	if messages[3].Role != "tool" || messages[3].ToolCallID != "call-write" || messages[3].Content == "mutated" {
		t.Fatalf("skipped call result is not paired: %#v", messages[3])
	}
	if lctx.PendingQuestion == nil || lctx.PendingQuestion.Prompt != "Which option?" {
		t.Fatalf("pending question missing: %#v", lctx.PendingQuestion)
	}
}

func errorsAs(err error, target any) bool { return errors.As(err, target) }

func TestAskUserNeedsInputSurvivesToolError(t *testing.T) {
	tool := &functionalTestTool{
		name: "ask_user",
		fn: func(json.RawMessage) (string, error) {
			return `{"status":"needs_input","question":{"prompt":"Which option?","options":["A","B"]}}`, errors.New("question recorded with warning")
		},
	}
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("", scriptedCall("call-question-error", "ask_user", `{"prompt":"Which option?"}`))}}
	lctx := newLoopContext(llm, tool, "choose")
	// Keep the session runtime from replacing the fixture ask_user tool.
	lctx.SkipTaskLifecycle = true
	err := NewReActLoop(4).Run(context.Background(), lctx)
	var outcome *LoopOutcomeError
	if !errors.As(err, &outcome) || outcome.State != TaskNeedsInput || outcome.Question == nil || outcome.Question.Prompt != "Which option?" {
		t.Fatalf("Run error=%v, want needs_input outcome despite the tool error", err)
	}
}
