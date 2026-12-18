package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"strings"
	"testing"
	"time"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

// TestLiveAnthropicEndpoint is an opt-in check against a real
// Anthropic-compatible endpoint (the local MLX server exposes /v1/messages).
// It skips unless GOBOT_TEST_ANTHROPIC_ENDPOINT is set, so ordinary package
// tests never depend on a running model.
func TestLiveAnthropicEndpoint(t *testing.T) {
	endpoint := strings.TrimSpace(os.Getenv("GOBOT_TEST_ANTHROPIC_ENDPOINT"))
	if endpoint == "" {
		t.Skip("set GOBOT_TEST_ANTHROPIC_ENDPOINT to verify a live Anthropic endpoint")
	}
	model := strings.TrimSpace(os.Getenv("GOBOT_TEST_ANTHROPIC_MODEL"))
	if model == "" {
		model = "deepseek-v4.1-flash"
	}
	client, err := NewAnthropicLLMClient(&http.Client{Timeout: 180 * time.Second}, endpoint, "")
	if err != nil {
		t.Fatalf("create Anthropic client: %v", err)
	}
	messages := []types.Message{
		{Role: "system", Content: "You are terse. Answer with one short sentence."},
		{Role: "user", Content: "Reply with exactly: pong"},
	}

	resp, err := client.CallLLM(context.Background(), types.ChatRequest{
		Model: model, Messages: messages, MaxTokens: 64,
		Temperature: 0.1, TemperatureSet: true,
	})
	if err != nil {
		t.Fatalf("non-stream call: %v", err)
	}
	message := resp.Choices[0].Message
	if strings.TrimSpace(message.Content) == "" && strings.TrimSpace(message.ReasoningContent) == "" {
		t.Fatalf("empty live response: %+v", message)
	}
	if resp.Choices[0].FinishReason == "" {
		t.Fatalf("live response has no finish reason: %+v", resp)
	}
	t.Logf("non-stream: model=%s finish=%s content=%q reasoning=%d bytes usage=%+v cache=%+v",
		resp.Model, resp.Choices[0].FinishReason, truncateForLog(message.Content),
		len(message.ReasoningContent), resp.Usage, resp.PromptCache)

	var streamedContent, streamedReasoning strings.Builder
	streamResp, err := client.CallLLM(context.Background(), types.ChatRequest{
		Model: model, Messages: messages, MaxTokens: 64,
		Temperature: 0.1, TemperatureSet: true,
		OnDelta: func(delta types.StreamDelta) {
			streamedContent.WriteString(delta.Content)
			streamedReasoning.WriteString(delta.Reasoning)
		},
	})
	if err != nil {
		t.Fatalf("stream call: %v", err)
	}
	if streamedContent.Len() == 0 && streamedReasoning.Len() == 0 {
		t.Fatalf("live stream emitted no deltas: %+v", streamResp.Choices[0].Message)
	}
	if !strings.HasPrefix(streamResp.Choices[0].Message.Content, streamedContent.String()) {
		t.Fatalf("streamed content %q is not a prefix of canonical %q", streamedContent.String(), streamResp.Choices[0].Message.Content)
	}
	if !strings.HasPrefix(streamResp.Choices[0].Message.ReasoningContent, streamedReasoning.String()) {
		t.Fatalf("streamed reasoning %q is not a prefix of canonical %q", streamedReasoning.String(), streamResp.Choices[0].Message.ReasoningContent)
	}
	t.Logf("stream: content=%q reasoning=%d bytes finish=%s", truncateForLog(streamedContent.String()),
		streamedReasoning.Len(), streamResp.Choices[0].FinishReason)

	toolDefs := []tools.ToolDefinition{{
		Type: "function",
		Function: tools.FunctionDef{
			Name:        "read_local_file",
			Description: "Read a workspace file.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"filepath": map[string]any{"type": "string", "description": "Workspace-relative path."},
				},
				"required": []string{"filepath"},
			},
		},
	}}
	toolResp, err := client.CallLLM(context.Background(), types.ChatRequest{
		Model: model,
		Messages: []types.Message{
			{Role: "system", Content: "Call the read_local_file tool with filepath AGENTS.md. Do not answer in prose."},
			{Role: "user", Content: "Read AGENTS.md now."},
		},
		MaxTokens: 256, Temperature: 0.1, TemperatureSet: true, Tools: toolDefs,
	})
	if err != nil {
		t.Fatalf("tool call: %v", err)
	}
	if calls := toolResp.Choices[0].Message.ToolCalls; len(calls) > 0 {
		if calls[0].Function.Name != "read_local_file" {
			t.Fatalf("unexpected live tool name: %+v", calls[0])
		}
		var args map[string]any
		if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &args); err != nil {
			t.Fatalf("live tool arguments are not a JSON object: %q", calls[0].Function.Arguments)
		}
		t.Logf("tool call: id=%s name=%s arguments=%s", calls[0].ID, calls[0].Function.Name, calls[0].Function.Arguments)
	} else {
		t.Logf("tool call: model answered without a tool_use block (finish=%s content=%q)",
			toolResp.Choices[0].FinishReason, truncateForLog(toolResp.Choices[0].Message.Content))
	}
}

func truncateForLog(value string) string {
	value = strings.ReplaceAll(value, "\n", " ")
	if len(value) > 200 {
		return value[:200] + "..."
	}
	return value
}
