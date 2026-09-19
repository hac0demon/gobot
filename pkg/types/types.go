package types

import (
	"context"
	"encoding/json"
	"fmt"
)

// --- OpenAI API Data Structures ---

// Message represents a single turn in the LLM conversation history
type Message struct {
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	Name       string     `json:"name,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
}

// ToolCall represents a model-requested tool invocation
type ToolCall struct {
	ID       string           `json:"id"`
	Type     string           `json:"type"`
	Function ToolCallFunction `json:"function"`
}

// ToolCallFunction contains function arguments requested by the LLM
type ToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

// ChatRequest represents the payload sent to LM Studio / OpenAI-compatible endpoint
type ChatRequest struct {
	Model       string      `json:"model"`
	Messages    []Message   `json:"messages"`
	Tools       interface{} `json:"tools,omitempty"`
	Temperature float64     `json:"temperature"`
	MaxTokens   int         `json:"max_tokens,omitempty"`
}

type ChatChoice struct {
	Index        int     `json:"index"`
	Message      Message `json:"message"`
	FinishReason string  `json:"finish_reason"`
}

// ChatResponse represents the response from the LLM completion endpoint
type ChatResponse struct {
	Choices []ChatChoice `json:"choices"`
}

type LLMClient interface {
	CallLLM(ctx context.Context, req ChatRequest) (*ChatResponse, error)
}

// EstimateMessageTokens provides a token estimate for messages and tools (~3.5 chars per token)
func EstimateMessageTokens(messages []Message, tools interface{}) int {
	totalChars := 0
	for _, msg := range messages {
		totalChars += len(msg.Content) + len(msg.Role) + len(msg.Name)
		for _, tc := range msg.ToolCalls {
			totalChars += len(tc.Function.Name) + len(tc.Function.Arguments)
		}
	}

	if tools != nil {
		if toolsBytes, err := json.Marshal(tools); err == nil {
			totalChars += len(toolsBytes)
		}
	}

	return int(float64(totalChars) / 3.5)
}

// CalculateDynamicMaxTokens implements safe prompt token budgeting and clamps MaxTokens
func CalculateDynamicMaxTokens(messages []Message, tools interface{}, maxContext int, desiredOutputTokens int) (int, error) {
	if maxContext <= 0 {
		maxContext = 32768
	}

	// 1. Enforce 65% maximum input context ceiling (reserves 35% for thinking & output)
	maxInputCeiling := int(float64(maxContext) * 0.65)

	// Set sensible default if no desired tokens are provided
	if desiredOutputTokens <= 0 {
		desiredOutputTokens = 4096
	}

	promptTokens := EstimateMessageTokens(messages, tools)

	// Check if input prompt breaches 65% hard ceiling
	if promptTokens > maxInputCeiling {
		return 0, fmt.Errorf("input context (%d tokens) exceeds the 65%% input limit (%d tokens of %d total window)",
			promptTokens, maxInputCeiling, maxContext)
	}

	availableOutputSpace := maxContext - promptTokens
	safeguardedMaxTokens := desiredOutputTokens

	// Clamp to available space if desired output exceeds remaining context
	if availableOutputSpace < safeguardedMaxTokens {
		safeguardedMaxTokens = availableOutputSpace
	}

	return safeguardedMaxTokens, nil
}
