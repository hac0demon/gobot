package types

import (
	"strings"
	"testing"
)

func TestEstimateMessageTokens(t *testing.T) {
	messages := []Message{
		{Role: "system", Content: "You are a helpful assistant."},
		{Role: "user", Content: "Hello world!"},
	}

	tokens := EstimateMessageTokens(messages, nil)
	if tokens <= 0 {
		t.Fatalf("expected positive token count, got %d", tokens)
	}
}

func TestEstimateMessageTokensIncludesReasoningAndToolArguments(t *testing.T) {
	base := []Message{{Role: "assistant", Content: "visible"}}
	withHiddenPayload := []Message{{
		Role: "assistant", Content: "visible", ReasoningContent: "private reasoning payload",
		ToolCalls: []ToolCall{{ID: "call-id", Type: "function", Function: ToolCallFunction{Name: "edit", Arguments: `{"code":"long argument"}`}}},
	}}
	if got, baseTokens := EstimateMessageTokens(withHiddenPayload, nil), EstimateMessageTokens(base, nil); got <= baseTokens {
		t.Fatalf("estimator ignored reasoning/tool payloads: base=%d full=%d", baseTokens, got)
	}
}

func TestEstimateMessageTokensIncludesToolSchemas(t *testing.T) {
	messages := []Message{{Role: "user", Content: "hello"}}
	withoutTools := EstimateMessageTokens(messages, nil)
	withTools := EstimateMessageTokens(messages, map[string]any{"name": "run", "description": strings.Repeat("schema detail ", 100)})
	if withTools <= withoutTools {
		t.Fatalf("estimator ignored tool schemas: without=%d with=%d", withoutTools, withTools)
	}
}

func TestCalculateDynamicMaxTokens(t *testing.T) {
	tests := []struct {
		name                string
		messages            []Message
		tools               interface{}
		maxContext          int
		desiredOutputTokens int
		wantMaxTokens       int
		wantErr             bool
	}{
		{
			name: "Standard allocation fits comfortably",
			messages: []Message{
				{Role: "user", Content: "Short prompt"},
			},
			maxContext:          8192,
			desiredOutputTokens: 2048,
			wantMaxTokens:       2048,
			wantErr:             false,
		},
		{
			name: "Clamped output space due to tight context",
			messages: []Message{
				// 19246 bytes content + 4 chars "user" role = 19250 chars.
				// 19250 / 3.5 = 5500 tokens.
				// maxInputCeiling for 10000 is 6500 (65%). 5500 fits safely under.
				{Role: "user", Content: string(make([]byte, 19246))},
			},
			maxContext:          10000,
			desiredOutputTokens: 5000,
			wantMaxTokens:       4500, // 10000 context - 5500 prompt = 4500 available space
			wantErr:             false,
		},
		{
			name: "Prompt exceeds max context limit",
			messages: []Message{
				// 35000 chars = 10000 tokens, larger than the whole context window.
				{Role: "user", Content: string(make([]byte, 35000))},
			},
			maxContext:          8192,
			desiredOutputTokens: 2048,
			wantMaxTokens:       0,
			wantErr:             true,
		},
		{
			name: "Zero default fallbacks",
			messages: []Message{
				{Role: "user", Content: "Hello"},
			},
			maxContext:          0, // Defaults to 32768
			desiredOutputTokens: 0, // Defaults to 4096
			wantMaxTokens:       4096,
			wantErr:             false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := CalculateDynamicMaxTokens(tt.messages, tt.tools, tt.maxContext, tt.desiredOutputTokens)
			if (err != nil) != tt.wantErr {
				t.Errorf("CalculateDynamicMaxTokens() error = %v, wantErr %v", err, tt.wantErr)
				return
			}
			if !tt.wantErr && got != tt.wantMaxTokens {
				t.Errorf("CalculateDynamicMaxTokens() = %v, want %v", got, tt.wantMaxTokens)
			}
		})
	}
}
