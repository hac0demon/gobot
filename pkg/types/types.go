package types

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"sync/atomic"
	"time"
)

var requestFallbackCounter atomic.Uint64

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
	Model     string    `json:"model"`
	Messages  []Message `json:"messages"`
	SessionID string    `json:"session_id,omitempty"`
	UserID    string    `json:"user_id,omitempty"`
	RequestID string    `json:"request_id,omitempty"`
	// User is the standard OpenAI top-level "user" string field. For auxiliary
	// micro-model traffic it carries a cache-namespace value such as
	// "slot-reducer"; main-model traffic leaves it empty. It replaces the older
	// custom X-Gobot-Slot header while staying 100% OpenAI-spec compliant.
	User        string      `json:"user,omitempty"`
	Tools       interface{} `json:"tools,omitempty"`
	Temperature float64     `json:"temperature"`
	// TemperatureSet distinguishes an intentional zero from an unset value
	// when a model profile supplies a sampling default.
	TemperatureSet     bool           `json:"-"`
	MaxTokens          int            `json:"max_tokens,omitempty"`
	TopP               *float64       `json:"top_p,omitempty"`
	TopK               *int           `json:"top_k,omitempty"`
	Thinking           *bool          `json:"thinking,omitempty"`
	PreserveThinking   *bool          `json:"preserve_thinking,omitempty"`
	ReasoningEffort    string         `json:"reasoning_effort,omitempty"`
	ChatTemplateKwargs map[string]any `json:"chat_template_kwargs,omitempty"`
	// OnDelta opts the HTTP client into streaming and receives display-safe
	// content and reasoning deltas. It is deliberately excluded from JSON.
	OnDelta func(StreamDelta) `json:"-"`
}

// StreamDelta is one user-displayable fragment received before generation ends.
// Structured tool calls remain authoritative only in the completed response.
type StreamDelta struct {
	Content   string
	Reasoning string
}

type RequestIdentity struct {
	SessionID string
	UserID    string
}

// NewRequestID creates an opaque request identifier suitable for correlation
// across clients and server logs. It never reuses a process-local counter.
func NewRequestID() string {
	var bytes [16]byte
	if _, err := rand.Read(bytes[:]); err == nil {
		return "req_" + hex.EncodeToString(bytes[:])
	}
	// The fallback remains unique enough for diagnostics if the OS random source
	// fails; include a monotonically unique address-free timestamp component.
	return fmt.Sprintf("req_fallback_%d_%d", time.Now().UnixNano(), requestFallbackCounter.Add(1))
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
	CachedTokens int `json:"cached_tokens,omitempty"`
	// CacheWriteTokens is the provider-reported prompt-cache write count. The
	// Anthropic route reports cache_creation_input_tokens separately from
	// cache_read_input_tokens, so a write is never mistaken for a reuse.
	CacheWriteTokens int `json:"cache_write_tokens,omitempty"`
	ReasoningTokens  int `json:"reasoning_tokens,omitempty"`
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
		totalChars += len(msg.Content) + len(msg.ReasoningContent) + len(msg.Role) + len(msg.Name) + len(msg.ToolCallID)
		for _, tc := range msg.ToolCalls {
			totalChars += len(tc.ID) + len(tc.Type) + len(tc.Function.Name) + len(tc.Function.Arguments)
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

	// Set sensible default if no desired tokens are provided
	if desiredOutputTokens <= 0 {
		desiredOutputTokens = 4096
	}

	promptTokens := EstimateMessageTokens(messages, tools)

	availableOutputSpace := maxContext - promptTokens
	if availableOutputSpace <= 0 {
		return 0, fmt.Errorf("input context (%d tokens) leaves no room in the %d token window", promptTokens, maxContext)
	}
	safeguardedMaxTokens := desiredOutputTokens

	// Reserve actual prompt space, including tools and reasoning, before clamping output.
	if availableOutputSpace < safeguardedMaxTokens {
		safeguardedMaxTokens = availableOutputSpace
	}

	return safeguardedMaxTokens, nil
}
