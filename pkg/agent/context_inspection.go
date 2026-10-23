package agent

import (
	"encoding/json"
	"math"

	"gobot/pkg/types"
)

// ContextInspection reports estimates based on the same character heuristic as
// request budgeting. AttachmentTokens is a subset of message tokens and is not
// added a second time to TotalPromptTokens.
type ContextInspection struct {
	SystemDeveloperTokens int      `json:"system_developer_tokens"`
	ConversationTokens    int      `json:"conversation_tokens"`
	ReasoningTokens       int      `json:"reasoning_tokens"`
	ToolSchemaTokens      int      `json:"tool_schema_tokens"`
	OtherTokens           int      `json:"other_tokens"`
	AttachmentTokens      int      `json:"attachment_tokens"`
	AttachmentReferences  []string `json:"attachment_references,omitempty"`
	TotalPromptTokens     int      `json:"total_prompt_tokens"`
	ContextLimit          int      `json:"context_limit,omitempty"`
	RemainingTokens       int      `json:"remaining_tokens,omitempty"`
	Estimated             bool     `json:"estimated"`
}

// InspectContext breaks down request token estimates while keeping its total
// exactly aligned with types.EstimateMessageTokens.
func InspectContext(messages []types.Message, tools any, selection ContextSelection, contextLimit int) ContextInspection {
	var systemChars, conversationChars, reasoningChars int
	for _, msg := range messages {
		chars := len(msg.Content) + len(msg.Role) + len(msg.Name) + len(msg.ToolCallID)
		for _, call := range msg.ToolCalls {
			chars += len(call.ID) + len(call.Type) + len(call.Function.Name) + len(call.Function.Arguments)
		}
		if msg.Role == "system" || msg.Role == "developer" {
			systemChars += chars
		} else {
			conversationChars += chars
		}
		reasoningChars += len(msg.ReasoningContent)
	}
	toolChars := 0
	if tools != nil {
		if encoded, err := json.Marshal(tools); err == nil {
			toolChars = len(encoded)
		}
	}
	total := types.EstimateMessageTokens(messages, tools)
	parts := []int{
		int(float64(systemChars) / 3.5),
		int(float64(conversationChars) / 3.5),
		int(float64(reasoningChars) / 3.5),
		int(float64(toolChars) / 3.5),
	}
	used := parts[0] + parts[1] + parts[2] + parts[3]
	result := ContextInspection{
		SystemDeveloperTokens: parts[0],
		ConversationTokens:    parts[1],
		ReasoningTokens:       parts[2],
		ToolSchemaTokens:      parts[3],
		OtherTokens:           int(math.Max(0, float64(total-used))),
		AttachmentTokens:      selection.EstimatedTokens,
		TotalPromptTokens:     total,
		ContextLimit:          contextLimit,
		Estimated:             true,
	}
	if contextLimit > 0 {
		result.RemainingTokens = contextLimit - total
	}
	for _, attachment := range selection.Attachments {
		result.AttachmentReferences = append(result.AttachmentReferences, displayContextReference(attachment.Reference))
	}
	return result
}
