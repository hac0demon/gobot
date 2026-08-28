package types

import (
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
				{Role: "user", Content: string(make([]byte, 21000))}, // 21000 bytes + 4 chars role = 21004 / 3.5 = 6001 tokens
			},
			maxContext:          7000,
			desiredOutputTokens: 2048,
			wantMaxTokens:       999, // 7000 - 6001 = 999
			wantErr:             false,
		},
		{
			name: "Prompt exceeds max context limit",
			messages: []Message{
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
