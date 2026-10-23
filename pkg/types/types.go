package types

import (
	"context"
	"encoding/json"
	"fmt"
)

// --- OpenAI API Data Structures ---

// Message represents a single turn in the LLM conversation history
type Message struct {
	Role             string     `json:"role"`
	Content          string     `json:"content"`
	ReasoningContent string     `json:"reasoning_content,omitempty"`
	Name             string     `json:"name,omitempty"`
	ToolCalls        []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID       string     `json:"tool_call_id,omitempty"`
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
	SessionID   string      `json:"session_id,omitempty"`
	UserID      string      `json:"user_id,omitempty"`
	RequestID   string      `json:"request_id,omitempty"`
	Tools       interface{} `json:"tools,omitempty"`
	Temperature float64     `json:"temperature"`
	MaxTokens   int         `json:"max_tokens,omitempty"`
	TopP        *float64    `json:"top_p,omitempty"`
	TopK        *int        `json:"top_k,omitempty"`
	Thinking    *bool       `json:"thinking,omitempty"`
}

type ChatChoice struct {
	Index        int     `json:"index"`
	Message      Message `json:"message"`
	FinishReason string  `json:"finish_reason"`
}

// ChatResponse represents the response from the LLM completion endpoint
type ChatResponse struct {
	ID                string       `json:"id,omitempty"`
	Object            string       `json:"object,omitempty"`
	Created           int64        `json:"created,omitempty"`
	Model             string       `json:"model,omitempty"`
	Choices           []ChatChoice `json:"choices"`
	Usage             *Usage       `json:"usage,omitempty"`
	Timings           *Timings     `json:"timings,omitempty"`
	PromptCache       *PromptCache `json:"prompt_cache,omitempty"`
	SystemFingerprint string       `json:"system_fingerprint,omitempty"`
}

type Usage struct {
	PromptTokens            int           `json:"prompt_tokens,omitempty"`
	CompletionTokens        int           `json:"completion_tokens,omitempty"`
	TotalTokens             int           `json:"total_tokens,omitempty"`
	PromptTokensDetails     *TokenDetails `json:"prompt_tokens_details,omitempty"`
	CompletionTokensDetails *TokenDetails `json:"completion_tokens_details,omitempty"`
}

type TokenDetails struct {
	CachedTokens    int `json:"cached_tokens,omitempty"`
	ReasoningTokens int `json:"reasoning_tokens,omitempty"`
}

type Timings struct {
	PromptN            int     `json:"prompt_n,omitempty"`
	PredictedN         int     `json:"predicted_n,omitempty"`
	CacheN             int     `json:"cache_n,omitempty"`
	CacheReuse         int     `json:"cache_reuse,omitempty"`
	PromptPerSecond    float64 `json:"prompt_per_second,omitempty"`
	PredictedPerSecond float64 `json:"predicted_per_second,omitempty"`
	PromptMs           float64 `json:"prompt_ms,omitempty"`
	PredictedMs        float64 `json:"predicted_ms,omitempty"`
}

type PromptCache struct {
	CachedTokens int  `json:"cached_tokens,omitempty"`
	CacheHit     bool `json:"cache_hit,omitempty"`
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
