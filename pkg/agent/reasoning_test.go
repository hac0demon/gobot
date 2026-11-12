package agent

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	"gobot/pkg/config"
	"gobot/pkg/types"
)

func TestNormalizeReasoningEffortsOrdersLevels(t *testing.T) {
	ladder := normalizeReasoningEfforts([]string{"XHIGH", "low", "medium", "low", ""})
	want := []string{"low", "medium", "xhigh"}
	if len(ladder) != len(want) {
		t.Fatalf("ladder = %v, want %v", ladder, want)
	}
	for i, level := range want {
		if ladder[i] != level {
			t.Fatalf("ladder[%d] = %q, want %q", i, ladder[i], level)
		}
	}
}

func TestReasoningStateForModelUsesProviderLevels(t *testing.T) {
	state := ReasoningStateForModel("ISTA-DASLab/Qwen3.8-Flash:Q2_0", []ProviderModel{
		{ID: "other-model"},
		{ID: "ISTA-DASLab/Qwen3.8-Flash:Q2_0", ReasoningEfforts: []string{"xhigh", "low", "medium"}, ReasoningEffortName: "low"},
	})

	if state.CurrentEffort() != "low" {
		t.Fatalf("current effort = %q, want the provider default low", state.CurrentEffort())
	}
	if got := state.Ladder(); len(got) != 3 || got[0] != "low" || got[2] != "xhigh" {
		t.Fatalf("ladder = %v, want low, medium, xhigh", got)
	}
	if !state.SetEffort("MEDIUM") {
		t.Fatalf("medium should be an accepted level")
	}
	if state.SetEffort("ultra") {
		t.Fatalf("unknown level must be rejected")
	}
}

func TestReasoningDeepenWalksTheLadder(t *testing.T) {
	state := ReasoningStateForModel("qwen3.8-local", []ProviderModel{
		{ID: "qwen3.8-local", ReasoningEfforts: []string{"low", "medium", "xhigh"}, ReasoningEffortName: "low"},
	})

	for _, want := range []string{"medium", "xhigh"} {
		note, ok := state.Deepen()
		if !ok || state.Effort != want {
			t.Fatalf("Deepen() = (%q, %v), effort=%q, want %q", note, ok, state.Effort, want)
		}
	}
	if _, ok := state.Deepen(); ok {
		t.Fatalf("Deepen() should stop at the deepest available level")
	}
}

func TestReasoningDeepenExplainsExhaustedLevels(t *testing.T) {
	state := ReasoningStateForModel("qwen3.8-local", []ProviderModel{
		{ID: "qwen3.8-local", ReasoningEfforts: []string{"low", "medium", "xhigh"}, ReasoningEffortName: "xhigh"},
	})

	note, raised := state.Deepen()
	if raised {
		t.Fatalf("Deepen() reported a change at the deepest level: %q", note)
	}
	if !strings.Contains(note, "deepest level this provider offers [xhigh]") {
		t.Fatalf("note = %q, want an explanation that xhigh is already the deepest level", note)
	}
}

func TestReasoningDeepenEnablesThinkingWithoutEffortLevels(t *testing.T) {
	state := ReasoningStateForModel("broadcom/gemma-4-26b-a4b", []ProviderModel{
		{ID: "broadcom/gemma-4-26b-a4b", ContextLength: 32768},
	})
	if !config.ProfileForModel("broadcom/gemma-4-26b-a4b").SupportsThinking {
		t.Skip("Gemma profile no longer supports thinking; this fallback needs a thinking-capable profile")
	}

	note, ok := state.Deepen()
	if !ok || state.Thinking == nil || !*state.Thinking {
		t.Fatalf("Deepen() = (%q, %v), thinking=%v, want thinking enabled", note, ok, state.Thinking)
	}
	if _, ok := state.Deepen(); ok {
		t.Fatalf("Deepen() must not repeat an already-applied change")
	}
}

func TestReasoningStateApplyFillsRequestFields(t *testing.T) {
	state := ReasoningStateForModel("qwen3.8-local", []ProviderModel{
		{ID: "qwen3.8-local", ReasoningEfforts: []string{"low", "medium"}, ReasoningEffortName: "low"},
	})
	state.Effort = "medium"
	enabled := true
	state.Thinking = &enabled

	request := state.Apply(types.ChatRequest{Model: "qwen3.8-local"})
	if request.ReasoningEffort != "medium" || request.Thinking == nil || !*request.Thinking {
		t.Fatalf("request = %+v, want medium effort and thinking on", request)
	}

	// An explicit request value must survive the session default.
	explicit := state.Apply(types.ChatRequest{Model: "qwen3.8-local", ReasoningEffort: "low"})
	if explicit.ReasoningEffort != "low" {
		t.Fatalf("explicit effort was overwritten: %q", explicit.ReasoningEffort)
	}
}

func TestReActRaisesThinkingLevelWhenNoLargerModelTierExists(t *testing.T) {
	llm := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse("", scriptedCall("call-1", "fixture", `{}`)),
		scriptedResponse("Recovered with deeper thinking."),
	}}
	tool := &functionalTestTool{
		name: "fixture",
		fn:   func(json.RawMessage) (string, error) { return "", errors.New("command failed") },
	}

	lctx := newLoopContext(llm, tool, "do the task")
	lctx.DisableEscalation = false
	lctx.ModelsConfig = &config.ModelsConfig{DefaultLocalModel: "local-default"}
	lctx.Reasoning = ReasoningStateForModel("local-default", []ProviderModel{
		{ID: "local-default", ReasoningEfforts: []string{"low", "medium", "xhigh"}, ReasoningEffortName: "low"},
	})

	if err := NewReActLoop(10).Run(context.Background(), lctx); err == nil {
		t.Fatal("expected the unresolved tool failure to surface")
	}
	if *lctx.ModelID != "local-default" {
		t.Fatalf("model changed to %q, want the single provider model to stay", *lctx.ModelID)
	}
	if lctx.Reasoning.Effort != "medium" {
		t.Fatalf("thinking level = %q, want it raised to medium", lctx.Reasoning.Effort)
	}
	if len(llm.requests) < 2 {
		t.Fatalf("LLM calls=%d, want the follow-up request to carry the raised level", len(llm.requests))
	}
	if llm.requests[1].ReasoningEffort != "medium" {
		t.Fatalf("follow-up request reasoning_effort=%q, want medium", llm.requests[1].ReasoningEffort)
	}
	if llm.requests[0].ReasoningEffort != "low" {
		t.Fatalf("first request reasoning_effort=%q, want the provider default", llm.requests[0].ReasoningEffort)
	}
}

func TestPlanExecutorRaisesThinkingLevelAfterToolFailure(t *testing.T) {
	llm := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse(`{"task":"fix the fixture","steps":["run the fixture"]}`),
		scriptedResponse("", scriptedCall("call-1", "fixture", `{}`)),
		scriptedResponse("step complete after deeper thinking"),
	}}
	tool := &functionalTestTool{
		name: "fixture",
		fn:   func(json.RawMessage) (string, error) { return "", errors.New("command failed") },
	}

	lctx := newLoopContext(llm, tool, "fix the fixture")
	lctx.DisableEscalation = false
	lctx.Reasoning = ReasoningStateForModel("local-default", []ProviderModel{
		{ID: "local-default", ReasoningEfforts: []string{"low", "medium", "xhigh"}, ReasoningEffortName: "low"},
	})

	if err := NewPlanExecuteLoop(4).Run(context.Background(), lctx); err == nil {
		t.Fatal("expected the unresolved tool failure to surface")
	}
	if lctx.Reasoning.Effort == "low" {
		t.Fatalf("thinking level stayed at %q, want it raised after the tool failure", lctx.Reasoning.Effort)
	}
	if len(llm.requests) < 3 {
		t.Fatalf("LLM calls=%d, want a replan request after the tool failure", len(llm.requests))
	}
	if llm.requests[1].ReasoningEffort != "low" {
		t.Fatalf("step attempt reasoning_effort=%q, want the level in force before the failure", llm.requests[1].ReasoningEffort)
	}
	if llm.requests[2].ReasoningEffort == "low" {
		t.Fatalf("replan request reasoning_effort=%q, want the raised level", llm.requests[2].ReasoningEffort)
	}
}

func TestReActStillEscalatesToComplexModelWhenAvailable(t *testing.T) {
	llm := &scriptedLLM{responses: []*types.ChatResponse{
		scriptedResponse("", scriptedCall("call-1", "fixture", `{}`)),
		scriptedResponse("handled by the bigger model."),
	}}
	tool := &functionalTestTool{
		name: "fixture",
		fn:   func(json.RawMessage) (string, error) { return "", errors.New("command failed") },
	}

	lctx := newLoopContext(llm, tool, "do the task")
	lctx.DisableEscalation = false
	lctx.ModelsConfig = &config.ModelsConfig{DefaultLocalModel: "local-default", ComplexLocalModel: "local-complex"}
	lctx.Reasoning = ReasoningStateForModel("local-default", []ProviderModel{
		{ID: "local-default", ReasoningEfforts: []string{"low", "medium"}, ReasoningEffortName: "low"},
	})

	if err := NewReActLoop(10).Run(context.Background(), lctx); err == nil {
		t.Fatal("expected the unresolved tool failure to surface")
	}
	if *lctx.ModelID != "local-complex" {
		t.Fatalf("model = %q, want the complex tier to be used instead of deeper thinking", *lctx.ModelID)
	}
	if lctx.Reasoning.Effort != "low" {
		t.Fatalf("thinking level changed to %q, want the model tier to handle escalation", lctx.Reasoning.Effort)
	}
}
