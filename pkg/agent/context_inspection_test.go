package agent

import (
	"testing"

	"gobot/pkg/types"
)

func TestInspectContextBreakdownMatchesRequestEstimate(t *testing.T) {
	messages := []types.Message{
		{Role: "system", Content: "instruction"},
		{Role: "assistant", Content: "answer", ReasoningContent: "thinking"},
	}
	toolSchemas := []map[string]any{{"name": "read_file", "parameters": map[string]any{"path": "string"}}}
	selection := ContextSelection{EstimatedTokens: 7, Attachments: []ContextAttachment{{Reference: ContextReference{Path: "src/a.go"}}}}
	inspection := InspectContext(messages, toolSchemas, selection, 100)
	parts := inspection.SystemDeveloperTokens + inspection.ConversationTokens + inspection.ReasoningTokens + inspection.ToolSchemaTokens + inspection.OtherTokens
	if parts != inspection.TotalPromptTokens {
		t.Fatalf("breakdown %d does not equal total %d", parts, inspection.TotalPromptTokens)
	}
	if inspection.TotalPromptTokens != types.EstimateMessageTokens(messages, toolSchemas) {
		t.Fatalf("inspection total %d differs from request estimator %d", inspection.TotalPromptTokens, types.EstimateMessageTokens(messages, toolSchemas))
	}
	if inspection.AttachmentTokens != 7 || len(inspection.AttachmentReferences) != 1 || inspection.AttachmentReferences[0] != "src/a.go" {
		t.Fatalf("unexpected attachment inspection: %#v", inspection)
	}
}
