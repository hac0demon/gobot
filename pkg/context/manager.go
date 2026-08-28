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
	totalChars := 0
	for _, m := range messages {
		totalChars += len(m.Content) + len(m.Role) + len(m.Name)
	}
	return totalChars / 4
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
	messages []types.Message,
) ([]types.Message, error) {
	if cm.summarizer == nil {
		return nil, fmt.Errorf("summarizer is not configured in ContextManager")
	}
	return cm.summarizer.GenerateProtocol(ctx, client, modelID, cm.maxTokens, messages)
}
