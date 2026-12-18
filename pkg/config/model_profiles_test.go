package config

import "testing"

func TestProfileForModel(t *testing.T) {
	tests := []struct {
		model, name, protocol string
		thinking, preserve    bool
	}{
		{"broadcom/gemma-4-26b", "gemma", "gemma", true, false},
		{"mellum-4b", "mellum", "hermes", false, true},
		{"vendor/model", "openai", "openai", false, true},
		{"deepseek-v4.1-flash", "deepseek", "openai", true, true},
	}
	for _, tt := range tests {
		t.Run(tt.model, func(t *testing.T) {
			p := ProfileForModel(tt.model)
			if p.Name != tt.name || p.ToolProtocol != tt.protocol || p.SupportsThinking != tt.thinking || p.PreserveReasoning != tt.preserve {
				t.Fatalf("unexpected profile: %+v", p)
			}
		})
	}
}

func TestDeepSeekProfileKeepsReasoningAndTemplateDefaults(t *testing.T) {
	profile := ProfileForModel("deepseek-v4.1-flash")
	if !profile.SupportsThinking || !profile.ThinkingDefault || !profile.PreserveThinkingDefault || !profile.PreserveReasoning {
		t.Fatalf("DeepSeek thinking profile is incomplete: %+v", profile)
	}
	if profile.DefaultTemperature != 1 || profile.DefaultTopP != 0.95 {
		t.Fatalf("DeepSeek sampling defaults: %+v", profile)
	}
}

func TestQwenProfilesArePreciseAndCarryTemplateDefaults(t *testing.T) {
	tests := []struct {
		model, name string
		temperature float64
		preserve    bool
		effort      string
	}{
		{"Qwen/Qwen3.6-35B-A3B", "qwen3.6", 0.6, false, ""},
		{"mlx-community/QWEN3_7-Coder-8B", "qwen3.7", 0.6, false, ""},
		{"Qwen-3.8-27B-A3B", "qwen3.8", 1, true, "xhigh"},
	}
	for _, test := range tests {
		t.Run(test.model, func(t *testing.T) {
			profile := ProfileForModel(test.model)
			if profile.Name != test.name || profile.ToolProtocol != "qwen" || !profile.SupportsThinking || !profile.ThinkingDefault {
				t.Fatalf("unexpected Qwen profile: %+v", profile)
			}
			if profile.DefaultTemperature != test.temperature || profile.DefaultTopP != 0.95 || profile.DefaultTopK != 20 {
				t.Fatalf("unexpected sampling defaults: %+v", profile)
			}
			if profile.PreserveThinkingDefault != test.preserve || profile.ReasoningEffortDefault != test.effort {
				t.Fatalf("unexpected thinking defaults: %+v", profile)
			}
		})
	}
	for _, oldModel := range []string{"Qwen3-8B", "Qwen3.5-8B", "Qwen3.60-8B", "Qwen2.5-7B", "notqwen3.8-27B", "Qwen3.8abc-27B"} {
		if profile := ProfileForModel(oldModel); profile.ToolProtocol == "qwen" {
			t.Errorf("old or non-target model %q was matched to Qwen native profile %+v", oldModel, profile)
		}
	}
	for _, model := range []string{"mlx-community/Qwen3.8-27B-A3B", "Qwen_3.8_27B", "Qwen-3.8:27B"} {
		if profile := ProfileForModel(model); profile.Name != "qwen3.8" {
			t.Errorf("recognized alias %q got profile %+v", model, profile)
		}
	}
	if len(Qwen38ModelProfile.ReasoningEfforts) != 3 || Qwen38ModelProfile.ReasoningEfforts[0] != "low" || Qwen38ModelProfile.ReasoningEfforts[1] != "medium" || Qwen38ModelProfile.ReasoningEfforts[2] != "xhigh" {
		t.Fatalf("Qwen 3.8 reasoning choices=%v", Qwen38ModelProfile.ReasoningEfforts)
	}
}
