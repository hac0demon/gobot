package config

import (
	"testing"

	"gobot/pkg/types"
)

func TestApplyRequestProfileDefaultsPreservesExplicitKwargs(t *testing.T) {
	kwargs := map[string]any{"enable_thinking": false, "preserve_thinking": false, "reasoning_effort": "low"}
	req := ApplyRequestProfileDefaults(types.ChatRequest{Model: "Qwen3.8", ChatTemplateKwargs: kwargs})
	if req.Thinking == nil || *req.Thinking || req.PreserveThinking == nil || *req.PreserveThinking || req.ReasoningEffort != "low" {
		t.Fatalf("explicit kwargs were overwritten: %+v", req)
	}
	if req.ChatTemplateKwargs["enable_thinking"] != false || req.ChatTemplateKwargs["preserve_thinking"] != false || req.ChatTemplateKwargs["reasoning_effort"] != "low" {
		t.Fatalf("explicit kwargs lost: %#v", req.ChatTemplateKwargs)
	}
	if kwargs["enable_thinking"] != false || kwargs["reasoning_effort"] != "low" {
		t.Fatalf("input kwargs map mutated: %#v", kwargs)
	}

	input := map[string]any{"enable_thinking": true, "preserve_thinking": true, "reasoning_effort": "xhigh"}
	thinking, preserve := false, false
	resolved := ApplyRequestProfileDefaults(types.ChatRequest{
		Model: "Qwen3.8", Thinking: &thinking, PreserveThinking: &preserve,
		ReasoningEffort: "low", ChatTemplateKwargs: input,
	})
	if resolved.ChatTemplateKwargs["enable_thinking"] != false || resolved.ChatTemplateKwargs["preserve_thinking"] != false || resolved.ChatTemplateKwargs["reasoning_effort"] != "low" {
		t.Fatalf("top-level request options did not take precedence: %#v", resolved.ChatTemplateKwargs)
	}
	if input["enable_thinking"] != true || input["preserve_thinking"] != true || input["reasoning_effort"] != "xhigh" {
		t.Fatalf("conflicting input kwargs map mutated: %#v", input)
	}
}
