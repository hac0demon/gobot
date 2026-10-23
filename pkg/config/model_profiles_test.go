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
