package context

import (
	"context"
	"fmt"
	"gobot/pkg/prompts"
	"gobot/pkg/types"
	"net/http"
)

type GenericMessage struct {
	Role       string `json:"role"`
	Content    string `json:"content"`
	Name       string `json:"name,omitempty"`
	ToolCallID string `json:"tool_call_id,omitempty"`
}

type ContextManager struct {
	maxMessages int
	maxTokens   int
	summarizer  *Summarizer
}

func NewContextManager(maxMessages int, maxTokens int, client *http.Client, baseURL string, promptLoader *prompts.Manager) *ContextManager {
	if maxMessages <= 0 {
		maxMessages = 15
	}
	if maxTokens <= 0 {
		maxTokens = 4096
	}
	return &ContextManager{
		maxMessages: maxMessages,
		maxTokens:   maxTokens,
		summarizer:  NewSummarizer(promptLoader),
	}
}

func (cm *ContextManager) SetMaxTokens(maxTokens int) {
	if maxTokens > 0 {
		cm.maxTokens = maxTokens
	}
}

func (cm *ContextManager) EstimateTokens(messages []GenericMessage) int {
	converted := make([]types.Message, 0, len(messages))
	for _, m := range messages {
		converted = append(converted, types.Message{Role: m.Role, Content: m.Content, Name: m.Name, ToolCallID: m.ToolCallID})
	}
	return types.EstimateMessageTokens(converted, nil)
}

func (cm *ContextManager) ShouldTrim(messages []GenericMessage) bool {
	if len(messages) > cm.maxMessages {
		return true
	}
	if cm.maxTokens > 0 && cm.EstimateTokens(messages) > (cm.maxTokens*7/10) {
		return true
	}
	return false
}

func (cm *ContextManager) Summarize(
	ctx context.Context,
	client types.LLMClient,
	modelID string,
	maxContextLength int,
	messages []types.Message,
	tools interface{},
	futureOutputReserve int,
	identity ...types.RequestIdentity,
) ([]types.Message, error) {
	if cm.summarizer == nil {
		return nil, fmt.Errorf("summarizer is not configured in ContextManager")
	}
	return cm.summarizer.GenerateProtocol(ctx, client, modelID, maxContextLength, messages, tools, futureOutputReserve, identity...)
}

// SummarizeExtractive routes compaction through an extractive single-shot prompt
// (the micro compactor slot). The economic gate still decides whether to compact;
// this only changes who summarizes and in what shape.
func (cm *ContextManager) SummarizeExtractive(
	ctx context.Context,
	client types.LLMClient,
	modelID string,
	maxContextLength int,
	messages []types.Message,
	tools interface{},
	futureOutputReserve int,
	extractivePrompt string,
	identity ...types.RequestIdentity,
) ([]types.Message, error) {
	if cm.summarizer == nil {
		return nil, fmt.Errorf("summarizer is not configured in ContextManager")
	}
	return cm.summarizer.GenerateExtractiveProtocol(ctx, client, modelID, maxContextLength, messages, tools, futureOutputReserve, extractivePrompt, identity...)
}
