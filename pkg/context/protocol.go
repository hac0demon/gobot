package context

import (
	"context"
	"fmt"
	"strings"
	"unicode/utf8"

	"gobot/pkg/config"
	"gobot/pkg/prompts"
	"gobot/pkg/types"
)

type Summarizer struct {
	promptLoader *prompts.Manager
}

func NewSummarizer(promptLoader *prompts.Manager) *Summarizer {
	return &Summarizer{promptLoader: promptLoader}
}

func (s *Summarizer) GenerateProtocol(
	ctx context.Context,
	client types.LLMClient,
	modelID string,
	maxContextLength int,
	messages []types.Message,
	tools interface{},
	futureOutputReserve int,
	identity ...types.RequestIdentity,
) ([]types.Message, error) {
	summarizePrompt, err := s.promptLoader.LoadSummarizePrompt()
	if err != nil {
		return nil, fmt.Errorf("failed loading summarize prompt: %w", err)
	}
	return s.summarizeWithPrompt(ctx, client, modelID, maxContextLength, messages, tools, futureOutputReserve, summarizePrompt, identity...)
}

// GenerateExtractiveProtocol summarizes with a caller-supplied extractive prompt
// (the micro compactor's YAML state summary) instead of the loaded narrative
// summarize prompt. Small models drop exact class/file names in prose, so the
// extractive shape preserves them. Everything else — budgeting, tool-group
// pairing, and validation against the target window — is identical.
func (s *Summarizer) GenerateExtractiveProtocol(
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
	if strings.TrimSpace(extractivePrompt) == "" {
		return nil, fmt.Errorf("extractive summary prompt is empty")
	}
	return s.summarizeWithPrompt(ctx, client, modelID, maxContextLength, messages, tools, futureOutputReserve, extractivePrompt, identity...)
}

func (s *Summarizer) summarizeWithPrompt(
	ctx context.Context,
	client types.LLMClient,
	modelID string,
	maxContextLength int,
	messages []types.Message,
	tools interface{},
	futureOutputReserve int,
	summarizePrompt string,
	identity ...types.RequestIdentity,
) ([]types.Message, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if len(messages) == 0 {
		return nil, fmt.Errorf("cannot summarize empty history")
	}
	if maxContextLength <= 0 {
		maxContextLength = 8192
	}
	summaryReserve := min(2048, maxContextLength/4)
	if summaryReserve < 1 {
		return nil, fmt.Errorf("context window %d cannot reserve space for summary output", maxContextLength)
	}
	directiveTokens := types.EstimateMessageTokens([]types.Message{{Role: "user", Content: summarizePrompt}}, nil)
	inputBudget := maxContextLength - summaryReserve - directiveTokens
	if inputBudget < 1 {
		return nil, fmt.Errorf("context window %d cannot fit the summary directive and output reserve", maxContextLength)
	}
	selected, err := selectHistoryForSummary(messages, inputBudget)
	if err != nil {
		return nil, err
	}
	summaryReqMessages := append(append([]types.Message(nil), selected...), types.Message{Role: "user", Content: summarizePrompt})
	maxTokens, err := types.CalculateDynamicMaxTokens(summaryReqMessages, nil, maxContextLength, summaryReserve)
	if err != nil {
		return nil, fmt.Errorf("summarization context allocation error: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	request := types.ChatRequest{Model: modelID, Messages: summaryReqMessages, MaxTokens: maxTokens, RequestID: types.NewRequestID()}
	if len(identity) > 0 {
		request.SessionID = identity[0].SessionID
		request.UserID = identity[0].UserID
	}
	profile := config.ProfileForModel(modelID)
	if profile.DefaultTemperature != 0 {
		request.Temperature = profile.DefaultTemperature
		request.TemperatureSet = true
	}
	request = config.ApplyRequestProfileDefaults(request)
	resp, err := client.CallLLM(ctx, request)
	if err != nil {
		return nil, fmt.Errorf("LLM summarization failed: %w", err)
	}
	if resp == nil || len(resp.Choices) == 0 {
		return nil, fmt.Errorf("no choices returned from LLM summarization call")
	}
	choice := resp.Choices[0]
	if choice.FinishReason == "length" {
		return nil, fmt.Errorf("LLM summary was truncated before completion")
	}
	if len(choice.Message.ToolCalls) > 0 {
		return nil, fmt.Errorf("LLM summary returned tool calls instead of a summary")
	}
	summaryText := strings.TrimSpace(choice.Message.Content)
	if summaryText == "" {
		return nil, fmt.Errorf("LLM returned an empty context summary")
	}
	compacted, err := compactedHistory(messages, summaryText, maxContextLength, tools, futureOutputReserve)
	if err != nil {
		return nil, err
	}
	if used := types.EstimateMessageTokens(compacted, tools) + futureOutputReserve; used > maxContextLength {
		return nil, fmt.Errorf("compacted history needs %d tokens including tools and output reserve, exceeding %d", used, maxContextLength)
	}
	return compacted, nil
}

// selectHistoryForSummary selects complete user-turn groups from newest to oldest.
// Tool calls and their results remain together; oversized outputs become explicit excerpts.
func selectHistoryForSummary(messages []types.Message, budget int) ([]types.Message, error) {
	if len(messages) == 0 {
		return nil, nil
	}
	prefix, rest := instructionPrefix(messages)
	used := types.EstimateMessageTokens(prefix, nil)
	if used > budget {
		return nil, fmt.Errorf("system and developer instructions need %d tokens, exceeding summary input budget %d", used, budget)
	}
	groups := historyGroups(rest)
	if len(groups) == 0 || lastUserMessage(groups[len(groups)-1]) == nil {
		return nil, fmt.Errorf("history has no latest user goal to preserve")
	}
	selected := make([][]types.Message, 0, len(groups))
	selectedFrom := len(groups)
	omittedMarker := types.Message{Role: "user", Content: "[Earlier conversation turns omitted from this summary request to stay within the context budget.]"}
	omissionReserve := 0
	if len(groups) > 0 {
		omissionReserve = types.EstimateMessageTokens([]types.Message{omittedMarker}, nil)
	}
	for i := len(groups) - 1; i >= 0; i-- {
		group := groups[i]
		cost := types.EstimateMessageTokens(group, nil)
		reserve := 0
		if i > 0 {
			reserve = omissionReserve
		}
		if used+cost+reserve <= budget {
			selected = append(selected, group)
			used += cost
			selectedFrom = i
			continue
		}
		if len(selected) == 0 {
			bounded, err := compactOversizedGroup(group, budget-used-reserve)
			if err != nil {
				return nil, err
			}
			selected = append(selected, bounded)
			selectedFrom = i
			used += types.EstimateMessageTokens(bounded, nil)
		} else if available := budget - used - omissionReserve; available > 0 {
			if bounded, err := compactOversizedGroup(group, available); err == nil {
				selected = append(selected, bounded)
				selectedFrom = i
				used += types.EstimateMessageTokens(bounded, nil)
			}
		}
		break
	}
	result := append([]types.Message(nil), prefix...)
	if len(groups) > 0 && selectedFrom > 0 {
		result = append(result, omittedMarker)
	}
	for i := len(selected) - 1; i >= 0; i-- {
		result = append(result, selected[i]...)
	}
	if used := types.EstimateMessageTokens(result, nil); used > budget {
		return nil, fmt.Errorf("selected summary history needs %d tokens, exceeding budget %d", used, budget)
	}
	return result, nil
}

func compactedHistory(original []types.Message, summary string, maxContext int, tools interface{}, outputReserve int) ([]types.Message, error) {
	prefix, rest := instructionPrefix(original)
	toolTokens := types.EstimateMessageTokens(nil, tools)
	budget := maxContext - outputReserve - toolTokens
	if budget < 1 {
		return nil, fmt.Errorf("tools and output reserve leave no room for conversation history")
	}
	used := types.EstimateMessageTokens(prefix, nil)
	if used > budget {
		return nil, fmt.Errorf("system and developer instructions need %d tokens, exceeding available history budget %d", used, budget)
	}
	groups := historyGroups(rest)
	if len(groups) == 0 {
		return nil, fmt.Errorf("history has no user turn to preserve")
	}
	latestGroup := groups[len(groups)-1]
	if lastUserMessage(latestGroup) == nil {
		return nil, fmt.Errorf("latest history group has no user goal to preserve")
	}
	groupBudget := budget - used
	boundedLatest, err := compactOversizedGroup(latestGroup, groupBudget)
	if err != nil {
		return nil, fmt.Errorf("cannot preserve latest user goal: %w", err)
	}
	groupTokens := types.EstimateMessageTokens(boundedLatest, nil)
	used += groupTokens
	if used > budget {
		return nil, fmt.Errorf("latest user goal and tool evidence need %d tokens, exceeding available history budget %d", used, budget)
	}
	remaining := budget - used
	summaryAllowance := min(2048, remaining/2)
	if summaryAllowance < 1 {
		return nil, fmt.Errorf("no room remains for a context summary after preserving the latest goal")
	}
	summaryMsg := types.Message{Role: "user", Content: "[SYSTEM CONTEXT SUMMARY]:\n" + summary}
	summaryMsg = fitSummaryMessage(summaryMsg, summaryAllowance)
	summaryTokens := types.EstimateMessageTokens([]types.Message{summaryMsg}, nil)
	if summaryTokens == 0 {
		return nil, fmt.Errorf("summary cannot fit after preserving the latest goal")
	}
	used += summaryTokens
	remaining = budget - used
	selectedOlder := make([][]types.Message, 0, len(groups)-1)
	omittedMarker := types.Message{Role: "user", Content: "[Additional earlier turns omitted during compaction; the summary and archived full history contain earlier context.]"}
	omissionReserve := 0
	if len(groups) > 1 {
		omissionReserve = types.EstimateMessageTokens([]types.Message{omittedMarker}, nil)
	}
	omittedOlder := false
	for i := len(groups) - 2; i >= 0; i-- {
		cost := types.EstimateMessageTokens(groups[i], nil)
		if cost+omissionReserve <= remaining {
			selectedOlder = append(selectedOlder, groups[i])
			remaining -= cost
			continue
		}
		if available := remaining - omissionReserve; available > 0 {
			if bounded, compactErr := compactOversizedGroup(groups[i], available); compactErr == nil {
				selectedOlder = append(selectedOlder, bounded)
				remaining -= types.EstimateMessageTokens(bounded, nil)
			}
		}
		omittedOlder = true
		break
	}
	result := append([]types.Message(nil), prefix...)
	if omittedOlder || len(selectedOlder) < len(groups)-1 {
		result = append(result, omittedMarker)
	}
	result = append(result, summaryMsg)
	for i := len(selectedOlder) - 1; i >= 0; i-- {
		result = append(result, selectedOlder[i]...)
	}
	result = append(result, boundedLatest...)
	if needed := types.EstimateMessageTokens(result, tools) + outputReserve; needed > maxContext {
		return nil, fmt.Errorf("compacted history needs %d tokens including tools and output reserve, exceeding %d", needed, maxContext)
	}
	return result, nil
}

func instructionPrefix(messages []types.Message) ([]types.Message, []types.Message) {
	index := 0
	for index < len(messages) && (messages[index].Role == "system" || messages[index].Role == "developer") {
		index++
	}
	return append([]types.Message(nil), messages[:index]...), messages[index:]
}

func historyGroups(messages []types.Message) [][]types.Message {
	var groups [][]types.Message
	for i := 0; i < len(messages); {
		start := i
		i++
		for i < len(messages) && messages[i].Role != "user" && messages[i].Role != "system" && messages[i].Role != "developer" {
			i++
		}
		group := completeToolHistory(messages[start:i])
		if len(group) > 0 {
			groups = append(groups, group)
		}
	}
	return groups
}

func lastUserMessage(group []types.Message) *types.Message {
	for i := len(group) - 1; i >= 0; i-- {
		if group[i].Role == "user" {
			message := group[i]
			return &message
		}
	}
	return nil
}

func completeToolHistory(group []types.Message) []types.Message {
	callCounts := make(map[string]int)
	responseCounts := make(map[string]int)
	for _, message := range group {
		if message.Role == "assistant" {
			for _, call := range message.ToolCalls {
				callCounts[call.ID]++
			}
		} else if message.Role == "tool" {
			responseCounts[message.ToolCallID]++
		}
	}
	valid := make(map[string]bool)
	for id, count := range callCounts {
		valid[id] = id != "" && count == 1 && responseCounts[id] == 1
	}
	result := make([]types.Message, 0, len(group))
	for _, message := range group {
		if message.Role == "tool" {
			if valid[message.ToolCallID] {
				result = append(result, message)
			}
			continue
		}
		if message.Role == "assistant" && len(message.ToolCalls) > 0 {
			calls := make([]types.ToolCall, 0, len(message.ToolCalls))
			for _, call := range message.ToolCalls {
				if valid[call.ID] {
					calls = append(calls, call)
				}
			}
			message.ToolCalls = calls
			if len(calls) == 0 && strings.TrimSpace(message.Content) == "" && strings.TrimSpace(message.ReasoningContent) == "" {
				continue
			}
		}
		result = append(result, message)
	}
	return result
}

func compactOversizedGroup(group []types.Message, budget int) ([]types.Message, error) {
	if budget <= 0 {
		return nil, fmt.Errorf("turn does not fit the available context budget")
	}
	if types.EstimateMessageTokens(group, nil) <= budget {
		return append([]types.Message(nil), group...), nil
	}
	bounded := append([]types.Message(nil), group...)
	for i := range bounded {
		if bounded[i].Role == "user" {
			continue
		}
		bounded[i].ReasoningContent = ""
		if bounded[i].Role == "tool" || bounded[i].Role == "assistant" {
			bounded[i].Content = transcriptExcerpt(bounded[i].Content, 4096)
		}
	}
	if tokens := types.EstimateMessageTokens(bounded, nil); tokens <= budget {
		return bounded, nil
	}
	for i := range bounded {
		if bounded[i].Role != "tool" && bounded[i].Role != "assistant" {
			continue
		}
		for len(bounded[i].Content) > 96 && types.EstimateMessageTokens(bounded, nil) > budget {
			bounded[i].Content = transcriptExcerpt(bounded[i].Content, len(bounded[i].Content)*3/4)
		}
	}
	if tokens := types.EstimateMessageTokens(bounded, nil); tokens > budget {
		return nil, fmt.Errorf("latest turn, full user goal, and complete tool-call arguments need %d tokens; available budget is %d", tokens, budget)
	}
	return bounded, nil
}

func transcriptExcerpt(content string, maxBytes int) string {
	if len(content) <= maxBytes {
		return content
	}
	const marker = "\n[transcript excerpt; middle omitted from summary input]"
	if maxBytes <= len(marker)+2 {
		end := min(maxBytes, len(content))
		for end > 0 && end < len(content) && !utf8.RuneStart(content[end]) {
			end--
		}
		return content[:end]
	}
	keep := maxBytes - len(marker)
	front := keep * 2 / 3
	back := keep - front
	for front > 0 && front < len(content) && !utf8.RuneStart(content[front]) {
		front--
	}
	backStart := len(content) - back
	for backStart < len(content) && backStart > 0 && !utf8.RuneStart(content[backStart]) {
		backStart++
	}
	return content[:front] + marker + content[backStart:]
}

func fitSummaryMessage(message types.Message, budget int) types.Message {
	if budget <= 0 {
		return types.Message{}
	}
	if types.EstimateMessageTokens([]types.Message{message}, nil) <= budget {
		return message
	}
	maxBytes := max(0, budget*3-120)
	message.Content = transcriptExcerpt(message.Content, maxBytes)
	return message
}
