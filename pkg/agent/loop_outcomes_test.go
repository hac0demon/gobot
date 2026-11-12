package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gobot/pkg/config"
	"gobot/pkg/events"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

type scriptedLLM struct {
	responses []*types.ChatResponse
	errors    []error
	requests  []types.ChatRequest
}

func (s *scriptedLLM) CallLLM(_ context.Context, request types.ChatRequest) (*types.ChatResponse, error) {
	s.requests = append(s.requests, request)
	if len(s.errors) > 0 {
		err := s.errors[0]
		s.errors = s.errors[1:]
		return nil, err
	}
	if len(s.responses) == 0 {
		return nil, errors.New("no scripted response")
	}
	response := s.responses[0]
	s.responses = s.responses[1:]
	return response, nil
}

func scriptedResponse(content string, calls ...types.ToolCall) *types.ChatResponse {
	return &types.ChatResponse{Choices: []types.ChatChoice{{Message: types.Message{Role: "assistant", Content: content, ToolCalls: calls}}}}
}

func scriptedCall(id, name, args string) types.ToolCall {
	return types.ToolCall{ID: id, Type: "function", Function: types.ToolCallFunction{Name: name, Arguments: args}}
}

type functionalTestTool struct {
	name   string
	schema map[string]any
	fn     func(json.RawMessage) (string, error)
	calls  int
}

func (t *functionalTestTool) Name() string { return t.name }
func (t *functionalTestTool) Definition() tools.ToolDefinition {
	parameters := t.schema
	if parameters == nil {
		parameters = map[string]any{"type": "object"}
	}
	return tools.ToolDefinition{Type: "function", Function: tools.FunctionDef{Name: t.name, Parameters: parameters}}
}
func (t *functionalTestTool) Execute(_ context.Context, raw json.RawMessage) (string, error) {
	t.calls++
	return t.fn(raw)
}
func (*functionalTestTool) IsDangerous() bool { return false }

func newLoopContext(llm *scriptedLLM, tool tools.Tool, prompt string) *LoopContext {
	model := "local-default"
	registry := tools.NewRegistry()
	registry.Register(tool)
	messages := []types.Message{{Role: "user", Content: prompt}}
	return &LoopContext{
		LLMClient: llm, ModelID: &model, HTTPClient: &http.Client{}, Registry: registry,
		Security: &SecurityGuard{mode: ModeAuto}, Messages: &messages, MaxContextLength: 32768,
		DisableEscalation: true,
	}
}

func TestToolCallSignatureUsesCanonicalFullArguments(t *testing.T) {
	a := scriptedCall("1", "write_file", `{"filepath":"a.go","content":"one"}`)
	b := scriptedCall("2", "write_file", `{ "content" : "one", "filepath" : "a.go" }`)
	c := scriptedCall("3", "write_file", `{"filepath":"a.go","content":"two"}`)
	if toolCallSignature(a) != toolCallSignature(b) {
		t.Fatal("JSON formatting changed canonical signature")
	}
	if toolCallSignature(a) == toolCallSignature(c) {
		t.Fatal("different file edits collapsed to same signature")
	}
	largeA := scriptedCall("4", "fixture", `{"number":9007199254740992}`)
	largeB := scriptedCall("5", "fixture", `{"number":9007199254740993}`)
	if toolCallSignature(largeA) == toolCallSignature(largeB) {
		t.Fatal("distinct large JSON integers collapsed to the same signature")
	}
}

func TestReActEmptyTerminalResponseIsFailure(t *testing.T) {
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("  \n ")}}
	lctx := newLoopContext(llm, &functionalTestTool{name: "fixture"}, "do the task")
	if err := NewReActLoop(4).Run(context.Background(), lctx); err == nil || !strings.Contains(err.Error(), "empty terminal") {
		t.Fatalf("Run error=%v, want empty terminal response failure", err)
	}
}

func TestReActPropagatesSessionAndQwenProfileToFakeClient(t *testing.T) {
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("completed")}}
	tool := &functionalTestTool{name: "fixture"}
	lctx := newLoopContext(llm, tool, "do the task")
	model := "Qwen3.8-Local"
	lctx.ModelID = &model
	lctx.SessionID = "session-loop"
	lctx.UserID = "user-loop"
	if err := NewReActLoop(4).Run(context.Background(), lctx); err != nil {
		t.Fatal(err)
	}
	if len(llm.requests) != 1 {
		t.Fatalf("LLM calls=%d, want 1", len(llm.requests))
	}
	request := llm.requests[0]
	if request.SessionID != "session-loop" || request.UserID != "user-loop" || request.RequestID == "" {
		t.Fatalf("loop request identity missing: %+v", request)
	}
	if request.Temperature != 1 || request.TopP == nil || *request.TopP != 0.95 || request.TopK == nil || *request.TopK != 20 {
		t.Fatalf("Qwen 3.8 sampling defaults missing: %+v", request)
	}
	if request.ReasoningEffort != "xhigh" || request.ChatTemplateKwargs["reasoning_effort"] != "xhigh" {
		t.Fatalf("Qwen 3.8 template defaults missing: %+v", request)
	}
}

func TestReActDoesNotEmitTurnCompleteBeforeCompletionHookPasses(t *testing.T) {
	project, session := t.TempDir(), t.TempDir()
	writeHooksConfig(t, project, HookConfig{Hooks: []HookDefinition{{
		Event: "before_complete", Command: []string{hookTestProgram(t, "false")}, TimeoutSeconds: 5,
	}}})
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("model response is complete")}}
	lctx := newLoopContext(llm, &functionalTestTool{name: "fixture"}, "complete the task")
	lctx.Hooks = NewHookRunner(project, session, approvedHookSecurity())
	var output bytes.Buffer
	lctx.Emitter = &events.Emitter{Format: "stream-json", Writer: &output}
	err := NewReActLoop(4).Run(context.Background(), lctx)
	if err == nil || !strings.Contains(err.Error(), "before_complete hook") {
		t.Fatalf("Run error=%v, want completion-hook failure", err)
	}
	if len(llm.requests) != 1 || len(*lctx.Messages) != 2 || (*lctx.Messages)[1].Content != "model response is complete" {
		t.Fatalf("expected complete model response before failing hook, requests=%d history=%#v", len(llm.requests), *lctx.Messages)
	}
	if strings.Contains(output.String(), string(events.EventTurnComplete)) {
		t.Fatalf("failed completion hook emitted a successful turn completion: %s", output.String())
	}
}

func TestReActParsesQwenTextToolCallUsingRegisteredSchema(t *testing.T) {
	var received map[string]any
	tool := &functionalTestTool{
		name: "fixture",
		schema: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"count": map[string]any{"type": "integer"},
				"label": map[string]any{"type": "string"},
			},
		},
		fn: func(raw json.RawMessage) (string, error) {
			if err := json.Unmarshal(raw, &received); err != nil {
				return "", err
			}
			return "tool succeeded", nil
		},
	}
	llm := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse("<tool_call>\n<function=fixture>\n<parameter=count>\n3\n</parameter>\n<parameter=label>\nthree\n</parameter>\n</function>\n</tool_call>"),
		scriptedResponse("completed"),
	}}
	lctx := newLoopContext(llm, tool, "run fixture with count three")
	model := "Qwen3.6-Local"
	lctx.ModelID = &model
	lctx.SessionID = "session-qwen-tool"
	if err := NewReActLoop(4).Run(context.Background(), lctx); err != nil {
		t.Fatal(err)
	}
	if len(llm.requests) != 2 || tool.calls != 1 {
		t.Fatalf("LLM requests=%d tool calls=%d; want two and one", len(llm.requests), tool.calls)
	}
	if received["count"] != float64(3) || received["label"] != "three" {
		t.Fatalf("Qwen schema did not preserve typed arguments: %#v", received)
	}
	for _, request := range llm.requests {
		if request.SessionID != "session-qwen-tool" || request.RequestID == "" {
			t.Fatalf("follow-up request lost session identity: %+v", request)
		}
	}
}

func TestReActCanceledModelErrorDoesNotEscalate(t *testing.T) {
	llm := &scriptedLLM{errors: []error{errors.Join(errors.New("request stopped"), context.Canceled)}}
	lctx := newLoopContext(llm, &functionalTestTool{name: "fixture"}, "do the task")
	lctx.DisableEscalation = false
	lctx.ModelsConfig = &config.ModelsConfig{DefaultLocalModel: "local-default", ComplexLocalModel: "local-complex"}
	err := NewReActLoop(8).Run(context.Background(), lctx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Run error=%v, want context cancellation", err)
	}
	if *lctx.ModelID != "local-default" || len(llm.requests) != 1 {
		t.Fatalf("canceled request escalated: model=%q requests=%d", *lctx.ModelID, len(llm.requests))
	}
}

func TestReActPropagatesUnresolvedToolFailure(t *testing.T) {
	tool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "partial output", errors.New("command failed") }}
	llm := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse("", scriptedCall("call-1", "fixture", `{}`)),
		scriptedResponse("I cannot complete the task after that failure."),
	}}
	lctx := newLoopContext(llm, tool, "do the task")
	err := NewReActLoop(10).Run(context.Background(), lctx)
	if err == nil || !strings.Contains(err.Error(), "unresolved") {
		t.Fatalf("Run error=%v, want unresolved tool failure", err)
	}
	if len(llm.requests) != 2 {
		t.Fatalf("LLM calls=%d, want tool feedback round", len(llm.requests))
	}
	found := false
	for _, message := range *lctx.Messages {
		if message.Role == "tool" && strings.Contains(message.Content, "partial output") {
			found = true
		}
	}
	if !found {
		t.Fatal("tool failure output was not provided back to the model")
	}
}

func TestReActBoundsRepeatedFailedToolCalls(t *testing.T) {
	tool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "", errors.New("always fails") }}
	call := scriptedCall("call", "fixture", `{}`)
	llm := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse("", call), scriptedResponse("", call), scriptedResponse("", call),
	}}
	if err := NewReActLoop(10).Run(context.Background(), newLoopContext(llm, tool, "do task")); err == nil {
		t.Fatal("expected repeated-call failure")
	}
	if tool.calls != 2 || len(llm.requests) != 3 {
		t.Fatalf("tool calls=%d model calls=%d; want 2 and 3", tool.calls, len(llm.requests))
	}
}

func TestPlanStepKeepsUnresolvedFailureAfterSuccessfulRetry(t *testing.T) {
	tool := &functionalTestTool{name: "fixture"}
	tool.fn = func(raw json.RawMessage) (string, error) {
		var args struct {
			Action string `json:"action"`
		}
		_ = json.Unmarshal(raw, &args)
		if args.Action == "broken" {
			return "partial", errors.New("failed first attempt")
		}
		return "done", nil
	}
	llm := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse("", scriptedCall("first", "fixture", `{"action":"broken"}`)),
		scriptedResponse("I need to retry.", scriptedCall("retry", "fixture", `{"action":"fixed"}`)),
		scriptedResponse("The step is done."),
	}}
	lctx := newLoopContext(llm, tool, "complete one step")
	done, err := NewPlanExecuteLoop(8).executeStep(context.Background(), lctx, 1, 1, "complete the work")
	// A later success of the same tool must not erase the earlier failure: the
	// step stays failed so the loop cannot report terminal success over it.
	if done || err == nil || !strings.Contains(err.Error(), "unresolved") {
		t.Fatalf("done=%t err=%v, want unresolved failure", done, err)
	}
	if len(llm.requests) != 3 || tool.calls != 2 {
		t.Fatalf("model calls=%d tool calls=%d", len(llm.requests), tool.calls)
	}
}

func TestPlanStepBoundsToolRoundsAndPropagatesCancellation(t *testing.T) {
	tool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "", errors.New("failed") }}
	responses := make([]*types.ChatResponse, maxPlanStepToolRounds+1)
	for i := range responses {
		responses[i] = scriptedResponse("", scriptedCall("repeat", "fixture", `{}`))
	}
	llm := &scriptedLLM{responses: responses}
	done, err := NewPlanExecuteLoop(8).executeStep(context.Background(), newLoopContext(llm, tool, "work"), 1, 1, "step")
	if done || err == nil {
		t.Fatalf("done=%t err=%v", done, err)
	}
	if len(llm.requests) != maxPlanStepToolRounds || tool.calls != maxPlanStepToolRounds {
		t.Fatalf("unbounded rounds: LLM=%d tool=%d", len(llm.requests), tool.calls)
	}

	canceledTool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "before cancel", context.Canceled }}
	canceledLLM := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("", scriptedCall("cancel", "fixture", `{}`)), scriptedResponse("should not be called")}}
	done, err = NewPlanExecuteLoop(8).executeStep(context.Background(), newLoopContext(canceledLLM, canceledTool, "work"), 1, 1, "step")
	if done || err == nil || len(canceledLLM.requests) != 1 {
		t.Fatalf("done=%t err=%v model calls=%d", done, err, len(canceledLLM.requests))
	}
}

func TestPlanCanceledPlannerPropagatesCancellationWithoutEscalation(t *testing.T) {
	llm := &scriptedLLM{
		errors:    []error{context.Canceled},
		responses: []*types.ChatResponse{scriptedResponse(`{"task":"t","steps":["run the fixture"]}`)},
	}
	tool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "ok", nil }}
	lctx := newLoopContext(llm, tool, "do the task")
	lctx.DisableEscalation = false
	lctx.ModelsConfig = &config.ModelsConfig{DefaultLocalModel: "local-default", ComplexLocalModel: "local-complex"}
	err := NewPlanExecuteLoop(4).Run(context.Background(), lctx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("Run error=%v, want context.Canceled to propagate", err)
	}
	if len(llm.requests) != 1 {
		t.Fatalf("planner calls=%d, want no second planner call on a canceled turn", len(llm.requests))
	}
	if *lctx.ModelID != "local-default" {
		t.Fatalf("canceled turn escalated to %q", *lctx.ModelID)
	}
}

func TestPlanStepEmptyTerminalResponseDoesNotComplete(t *testing.T) {
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("   \n")}}
	lctx := newLoopContext(llm, &functionalTestTool{name: "fixture"}, "work")
	done, err := NewPlanExecuteLoop(8).executeStep(context.Background(), lctx, 1, 1, "step")
	if done || err == nil || !strings.Contains(err.Error(), "empty terminal") {
		t.Fatalf("done=%t err=%v, want empty terminal response failure", done, err)
	}
}

func TestGeneratePlanEmptyHistoryReturnsError(t *testing.T) {
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse(`{"task":"t","steps":["s"]}`)}}
	lctx := newLoopContext(llm, &functionalTestTool{name: "fixture"}, "work")
	empty := []types.Message{}
	lctx.Messages = &empty
	if _, err := NewPlanExecuteLoop(4).generatePlan(context.Background(), lctx); err == nil {
		t.Fatal("generatePlan on empty history returned nil error")
	}
}

func TestEscalationRaisesHTTPTimeoutAcrossAllLoops(t *testing.T) {
	failingTool := func() *functionalTestTool {
		return &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "", errors.New("command failed") }}
	}
	models := &config.ModelsConfig{DefaultLocalModel: "local-default", ComplexLocalModel: "local-complex"}

	t.Run("react", func(t *testing.T) {
		llm := &scriptedLLM{responses: []*types.ChatResponse{
			scriptedResponse("", scriptedCall("call-1", "fixture", `{}`)),
			scriptedResponse("handled after escalation"),
		}}
		lctx := newLoopContext(llm, failingTool(), "do the task")
		lctx.DisableEscalation = false
		lctx.ModelsConfig = models
		if err := NewReActLoop(6).Run(context.Background(), lctx); err == nil {
			t.Fatal("expected unresolved failure")
		}
		if lctx.HTTPClient.Timeout != escalatedHTTPTimeout {
			t.Fatalf("react escalation timeout=%v, want %v", lctx.HTTPClient.Timeout, escalatedHTTPTimeout)
		}
	})

	t.Run("plan", func(t *testing.T) {
		llm := &scriptedLLM{
			errors:    []error{errors.New("planner hiccup")},
			responses: []*types.ChatResponse{scriptedResponse(`{"task":"t","steps":["finish"]}`), scriptedResponse("step done")},
		}
		lctx := newLoopContext(llm, &functionalTestTool{name: "fixture"}, "do the task")
		lctx.DisableEscalation = false
		lctx.ModelsConfig = models
		if err := NewPlanExecuteLoop(4).Run(context.Background(), lctx); err != nil {
			t.Fatalf("Run error=%v", err)
		}
		if lctx.HTTPClient.Timeout != escalatedHTTPTimeout {
			t.Fatalf("plan escalation timeout=%v, want %v", lctx.HTTPClient.Timeout, escalatedHTTPTimeout)
		}
	})

	t.Run("hierarchical", func(t *testing.T) {
		llm := &scriptedLLM{
			errors:    []error{errors.New("probe failed")},
			responses: []*types.ChatResponse{scriptedResponse(`{"task":"t","steps":["finish"]}`), scriptedResponse("worker done")},
		}
		lctx := newLoopContext(llm, &functionalTestTool{name: "fixture"}, "do the task")
		lctx.DisableEscalation = false
		lctx.ModelsConfig = models
		err := NewHierarchicalLoop(4, 4).Run(context.Background(), lctx)
		if err != nil && !strings.Contains(err.Error(), "unresolved") {
			t.Fatalf("Run error=%v", err)
		}
		if lctx.HTTPClient.Timeout != escalatedHTTPTimeout {
			t.Fatalf("hierarchical escalation timeout=%v, want %v", lctx.HTTPClient.Timeout, escalatedHTTPTimeout)
		}
	})
}

func TestHierarchicalEscalationWithNilHTTPClientDoesNotPanic(t *testing.T) {
	llm := &scriptedLLM{
		errors:    []error{errors.New("probe failed")},
		responses: []*types.ChatResponse{scriptedResponse(`{"task":"t","steps":["finish"]}`), scriptedResponse("worker done")},
	}
	lctx := newLoopContext(llm, &functionalTestTool{name: "fixture"}, "do the task")
	lctx.HTTPClient = nil
	lctx.DisableEscalation = false
	lctx.ModelsConfig = &config.ModelsConfig{DefaultLocalModel: "local-default", ComplexLocalModel: "local-complex"}
	if err := NewHierarchicalLoop(4, 4).Run(context.Background(), lctx); err != nil && !errors.Is(err, context.Canceled) {
		t.Fatalf("Run error=%v, want completion after tier escalation without HTTPClient", err)
	}
	if *lctx.ModelID != "local-complex" {
		t.Fatalf("model=%q, want the complex tier after escalation", *lctx.ModelID)
	}
}

func TestTruncatedModelResponseCannotCompleteStep(t *testing.T) {
	response := scriptedResponse("Partial answer")
	response.Choices[0].FinishReason = "length"
	llm := &scriptedLLM{responses: []*types.ChatResponse{response}}
	tool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "", nil }}
	done, err := NewPlanExecuteLoop(8).executeStep(context.Background(), newLoopContext(llm, tool, "work"), 1, 1, "step")
	if done || err == nil || !strings.Contains(err.Error(), "truncated") {
		t.Fatalf("done=%t err=%v", done, err)
	}
}

func TestCanceledMultiToolCallCompletesToolReplySlots(t *testing.T) {
	tool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "partial", context.Canceled }}
	call1 := scriptedCall("cancel-first", "fixture", `{}`)
	call2 := scriptedCall("skipped-second", "fixture", `{ "action": "second" }`)
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("", call1, call2)}}
	lctx := newLoopContext(llm, tool, "do work")
	if err := NewReActLoop(10).Run(context.Background(), lctx); !errors.Is(err, context.Canceled) {
		t.Fatalf("Run error=%v", err)
	}
	got := map[string]string{}
	for _, message := range *lctx.Messages {
		if message.Role == "tool" {
			got[message.ToolCallID] = message.Content
		}
	}
	if !strings.Contains(got[call1.ID], "partial") {
		t.Fatalf("missing canceled call output: %q", got[call1.ID])
	}
	if !strings.Contains(got[call2.ID], "NOT EXECUTED") {
		t.Fatalf("missing skipped slot for second call: %q", got[call2.ID])
	}
}

func TestPlanRunReplansFailedStepAndRunsRevisedFirstStepWithoutEscalation(t *testing.T) {
	tool := &functionalTestTool{name: "fixture", fn: func(raw json.RawMessage) (string, error) {
		var args struct {
			Action string `json:"action"`
		}
		_ = json.Unmarshal(raw, &args)
		if args.Action == "broken" {
			return "failed", errors.New("failure")
		}
		return "success", nil
	}}
	llm := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse(`{"task":"task","steps":["broken step"]}`),
		scriptedResponse("", scriptedCall("bad", "fixture", `{"action":"broken"}`)),
		scriptedResponse("This step did not complete."),
		scriptedResponse(`{"steps":["revised step"]}`),
		scriptedResponse("", scriptedCall("good", "fixture", `{"action":"revised"}`)),
		scriptedResponse("The revised step is complete."),
	}}
	lctx := newLoopContext(llm, tool, "complete task")
	lctx.ModelsConfig = &config.ModelsConfig{DefaultLocalModel: "local-default", ComplexLocalModel: "complex-model"}
	if err := NewPlanExecuteLoop(8).Run(context.Background(), lctx); err != nil {
		t.Fatal(err)
	}
	if tool.calls != 2 {
		t.Fatalf("tool calls=%d; revised step was skipped or repeated", tool.calls)
	}
	for _, req := range llm.requests {
		if req.Model != "local-default" {
			t.Fatalf("DisableEscalation ignored; request model=%s", req.Model)
		}
	}
}

func TestHierarchicalLoopDoesNotEscalateOnPromptLengthAlone(t *testing.T) {
	tool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "", nil }}
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("Done.")}}
	lctx := newLoopContext(llm, tool, strings.Repeat("long prompt ", 700))
	lctx.DisableEscalation = false
	lctx.ModelsConfig = &config.ModelsConfig{DefaultLocalModel: "local-default", ComplexLocalModel: "complex-model"}
	if err := NewHierarchicalLoop(3, 5).Run(context.Background(), lctx); err != nil {
		t.Fatal(err)
	}
	if len(llm.requests) != 1 || llm.requests[0].Model != "local-default" {
		t.Fatalf("length alone escalated model: %+v", llm.requests)
	}
}

func TestHierarchicalLoopContinuesPlanningWhenProbeHasNoAnswerContent(t *testing.T) {
	tool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "", nil }}
	llm := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse(""),
		scriptedResponse(`{"task":"task","steps":["subtask"]}`),
		scriptedResponse("Subtask completed."),
	}}
	lctx := newLoopContext(llm, tool, "task")
	if err := NewHierarchicalLoop(3, 5).Run(context.Background(), lctx); err != nil {
		t.Fatal(err)
	}
	if len(llm.requests) != 3 {
		t.Fatalf("model calls=%d, want probe, plan, and worker", len(llm.requests))
	}
}

func TestPlanACPHandoffFailsClosedWithoutAuthorization(t *testing.T) {
	llm := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse(`{"task":"t","steps":["s1","s2"]}`),
		scriptedResponse("step 1 done"),
	}}
	lctx := newLoopContext(llm, &functionalTestTool{name: "fixture"}, "task")
	lctx.DisableEscalation = false
	guard := NewSecurityGuard()
	guard.SetNonInteractive(true)
	lctx.Security = guard
	err := NewPlanExecuteLoop(1).Run(context.Background(), lctx)
	if err == nil || !strings.Contains(err.Error(), "ACP delegation was not authorized") {
		t.Fatalf("Run error=%v, want fail-closed ACP authorization error", err)
	}
}

func TestToolBatchOutcomesAreIdenticalAcrossLoops(t *testing.T) {
	type batchScenario struct {
		name     string
		toolName string
		args     string
		toolFn   func(json.RawMessage) (string, error)
		setup    func(t *testing.T, lctx *LoopContext)
		assert   func(t *testing.T, err error)
	}
	scenarios := []batchScenario{
		{
			name: "needs_input", toolName: "ask_user", args: `{}`,
			toolFn: func(json.RawMessage) (string, error) {
				return `{"status":"needs_input","question":{"prompt":"Which option?","options":["A","B"]}}`, nil
			},
			assert: func(t *testing.T, err error) {
				var outcome *LoopOutcomeError
				if !errors.As(err, &outcome) || outcome.State != TaskNeedsInput || outcome.Question == nil || outcome.Question.Prompt != "Which option?" {
					t.Fatalf("outcome=%v, want needs_input with the question", err)
				}
			},
		},
		{
			name: "blocked", toolName: "report_task_status", args: `{}`,
			toolFn: func(json.RawMessage) (string, error) {
				return `{"status":"blocked","reason":"missing credentials","evidence":"env absent"}`, nil
			},
			assert: func(t *testing.T, err error) {
				var outcome *LoopOutcomeError
				if !errors.As(err, &outcome) || outcome.State != TaskBlocked || outcome.Evidence != "env absent" {
					t.Fatalf("outcome=%v, want blocked with evidence", err)
				}
			},
		},
		{
			name: "hook_failure", toolName: "write_file", args: `{"path":"hook-target.txt"}`,
			toolFn: func(json.RawMessage) (string, error) { return "written", nil },
			setup: func(t *testing.T, lctx *LoopContext) {
				project := t.TempDir()
				writeHooksConfig(t, project, HookConfig{Hooks: []HookDefinition{{Event: "after_edit", Command: []string{hookTestProgram(t, "false")}, CWD: ".", TimeoutSeconds: 5}}})
				lctx.Hooks = NewHookRunner(project, t.TempDir(), approvedHookSecurity())
			},
			assert: func(t *testing.T, err error) {
				var outcome *LoopOutcomeError
				if !errors.As(err, &outcome) || outcome.State != TaskBlocked {
					t.Fatalf("outcome=%v, want blocked hook failure", err)
				}
			},
		},
		{
			name: "canceled", toolName: "fixture", args: `{}`,
			toolFn: func(json.RawMessage) (string, error) { return "partial work", context.Canceled },
			assert: func(t *testing.T, err error) {
				if !errors.Is(err, context.Canceled) {
					t.Fatalf("err=%v, want context.Canceled", err)
				}
			},
		},
	}
	for _, scenario := range scenarios {
		t.Run(scenario.name, func(t *testing.T) {
			calls := []types.ToolCall{scriptedCall("c1", scenario.toolName, scenario.args), scriptedCall("c2", scenario.toolName, scenario.args)}

			reactTool := &functionalTestTool{name: scenario.toolName, fn: scenario.toolFn}
			reactLLM := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("", calls...)}}
			reactCtx := newLoopContext(reactLLM, reactTool, "work")
			// The batch semantics are the subject; keep the session runtime from
			// registering the real ask_user/report_task_status tools over fixtures.
			reactCtx.SkipTaskLifecycle = true
			if scenario.setup != nil {
				scenario.setup(t, reactCtx)
			}
			reactErr := NewReActLoop(4).Run(context.Background(), reactCtx)
			scenario.assert(t, reactErr)

			planTool := &functionalTestTool{name: scenario.toolName, fn: scenario.toolFn}
			planLLM := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("", calls...)}}
			planCtx := newLoopContext(planLLM, planTool, "work")
			planCtx.SkipTaskLifecycle = true
			if scenario.setup != nil {
				scenario.setup(t, planCtx)
			}
			_, planErr := NewPlanExecuteLoop(8).executeStep(context.Background(), planCtx, 1, 1, "step")
			scenario.assert(t, planErr)

			// Both loops must pair the executed call and mark the skipped one.
			for label, lctx := range map[string]*LoopContext{"react": reactCtx, "plan": planCtx} {
				messages := *lctx.Messages
				var executed, skipped types.Message
				for _, message := range messages {
					if message.Role != "tool" {
						continue
					}
					switch message.ToolCallID {
					case "c1":
						executed = message
					case "c2":
						skipped = message
					}
				}
				if executed.ToolCallID != "c1" || executed.Content == "" {
					t.Fatalf("%s loop lost the executed call result: %#v", label, messages)
				}
				if skipped.ToolCallID != "c2" || !strings.Contains(skipped.Content, "[TOOL NOT EXECUTED]") {
					t.Fatalf("%s loop did not fill the skipped call: %#v", label, messages)
				}
			}
		})
	}
}

func TestToolBatchPersistsIdenticallyAcrossLoops(t *testing.T) {
	tool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "ok", nil }}
	reactLLM := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse("", scriptedCall("c1", "fixture", `{}`)),
		scriptedResponse("done"),
	}}
	reactCtx := newLoopContext(reactLLM, tool, "work")
	reactCtx.SessionDir = t.TempDir()
	if err := NewReActLoop(4).Run(context.Background(), reactCtx); err != nil {
		t.Fatal(err)
	}
	reactHistory, err := os.ReadFile(filepath.Join(reactCtx.SessionDir, "history.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(reactHistory), "c1") {
		t.Fatalf("react history missing the tool result: %s", reactHistory)
	}

	planTool := &functionalTestTool{name: "fixture", fn: func(json.RawMessage) (string, error) { return "ok", nil }}
	planLLM := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse("", scriptedCall("c1", "fixture", `{}`)),
		scriptedResponse("step complete"),
	}}
	planCtx := newLoopContext(planLLM, planTool, "work")
	planCtx.SessionDir = t.TempDir()
	done, err := NewPlanExecuteLoop(8).executeStep(context.Background(), planCtx, 1, 1, "step")
	if err != nil || !done {
		t.Fatalf("done=%t err=%v", done, err)
	}
	planHistory, err := os.ReadFile(filepath.Join(planCtx.SessionDir, "history.json"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(planHistory), "c1") {
		t.Fatalf("plan step history missing the tool result: %s", planHistory)
	}
}

func TestToolBatchFailsClosedOnApprovalDeniedInNonInteractiveMode(t *testing.T) {
	calls := []types.ToolCall{scriptedCall("c1", "fixture", `{}`), scriptedCall("c2", "fixture", `{}`)}
	llm := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("", calls...)}}
	lctx := newLoopContext(llm, outcomeTestTool{dangerous: true}, "work")
	guard := NewSecurityGuard()
	guard.SetNonInteractive(true)
	lctx.Security = guard
	lctx.SessionDir = t.TempDir()
	lctx.TaskState = NewTaskStateStore(lctx.SessionDir)
	lctx.Hooks = NewHookRunner(t.TempDir(), lctx.SessionDir, guard)

	err := NewReActLoop(4).Run(context.Background(), lctx)
	var outcome *LoopOutcomeError
	if !errors.As(err, &outcome) || outcome.State != TaskBlocked {
		t.Fatalf("outcome=%v, want blocked approval denial", err)
	}
	if !errors.Is(err, ErrApprovalDenied) {
		t.Fatalf("err=%v, want typed ErrApprovalDenied sentinel", err)
	}
	if snap := lctx.TaskState.Snapshot(); snap.Status != TaskBlocked {
		t.Fatalf("durable task status=%s, want blocked", snap.Status)
	}
	messages := *lctx.Messages
	var executed, skipped types.Message
	for _, message := range messages {
		if message.Role != "tool" {
			continue
		}
		switch message.ToolCallID {
		case "c1":
			executed = message
		case "c2":
			skipped = message
		}
	}
	if executed.ToolCallID != "c1" || !strings.Contains(executed.Content, "blocked by security policy") {
		t.Fatalf("executed denial call not paired with the denial result: %#v", messages)
	}
	if skipped.ToolCallID != "c2" || !strings.Contains(skipped.Content, "[TOOL NOT EXECUTED]") {
		t.Fatalf("second call was not marked unexecuted after the denial: %#v", messages)
	}
}
