package context

import (
	"context"
	"fmt"
	"gobot/pkg/prompts"
	"gobot/pkg/types"
)

type Summarizer struct {
	promptLoader *prompts.Manager
}

func NewSummarizer(promptLoader *prompts.Manager) *Summarizer {
	return &Summarizer{
		promptLoader: promptLoader,
	}
}

// GenerateProtocol requests a structured summary of the conversation history from the LLM.
func (s *Summarizer) GenerateProtocol(
	ctx context.Context,
	client types.LLMClient,
	modelID string,
	maxContextLength int,
	messages []types.Message,
) ([]types.Message, error) {
	summarizePrompt, err := s.promptLoader.LoadSummarizePrompt()
	if err != nil {
		return nil, fmt.Errorf("failed loading summarize prompt: %w", err)
	}

	summaryReqMessages := make([]types.Message, 0, len(messages)+1)
	summaryReqMessages = append(summaryReqMessages, messages...)
	summaryReqMessages = append(summaryReqMessages, types.Message{
		Role:    "user",
		Content: summarizePrompt,
	})

	maxTokens, err := types.CalculateDynamicMaxTokens(summaryReqMessages, nil, maxContextLength, 2048)
	if err != nil {
		return nil, fmt.Errorf("summarization context allocation error: %w", err)
	}

	req := types.ChatRequest{
		Model:     modelID,
		Messages:  summaryReqMessages,
		MaxTokens: maxTokens,
	}

	resp, err := client.CallLLM(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("LLM summarization failed: %w", err)
	}

	if len(resp.Choices) == 0 {
		return nil, fmt.Errorf("no choices returned from LLM summarization call")
	}

	summaryText := resp.Choices[0].Message.Content

	systemMsg := messages[0]
	recentStart := len(messages) - 4
	if recentStart < 1 {
		recentStart = 1
	}

	summaryMsg := types.Message{
		Role:    "user",
		Content: fmt.Sprintf("[SYSTEM CONTEXT SUMMARY]:\n%s", summaryText),
	}

	newMessages := make([]types.Message, 0, 6)
	newMessages = append(newMessages, systemMsg, summaryMsg)
	newMessages = append(newMessages, messages[recentStart:]...)

	return newMessages, nil
}
