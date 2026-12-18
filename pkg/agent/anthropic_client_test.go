package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func anthropicTestClient(t *testing.T, handler http.HandlerFunc) (*AnthropicLLMClient, *httptest.Server) {
	t.Helper()
	server := httptest.NewServer(handler)
	client, err := NewAnthropicLLMClient(server.Client(), server.URL+"/v1", "")
	if err != nil {
		server.Close()
		t.Fatalf("create Anthropic client: %v", err)
	}
	return client, server
}

func TestAnthropicClientNonStreamMapsThinkingToolUseAndCache(t *testing.T) {
	var gotPath, gotMethod string
	client, server := anthropicTestClient(t, func(w http.ResponseWriter, r *http.Request) {
		gotPath, gotMethod = r.URL.Path, r.Method
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
  "id":"msg_1","type":"message","role":"assistant","model":"deepseek-v4.1-flash",
  "content":[
    {"type":"thinking","thinking":"I should answer.","signature":""},
    {"type":"text","text":"pong"},
    {"type":"tool_use","id":"toolu_1","name":"read_local_file","input":{"filepath":"AGENTS.md"}}
  ],
  "stop_reason":"tool_use",
  "usage":{"input_tokens":120,"output_tokens":7,"cache_creation_input_tokens":80,"cache_read_input_tokens":40}
}`))
	})
	defer server.Close()

	resp, err := client.CallLLM(context.Background(), types.ChatRequest{
		Model: "deepseek-v4.1-flash",
		Messages: []types.Message{
			{Role: "system", Content: "be terse"},
			{Role: "user", Content: "hi"},
		},
		MaxTokens: 32, Temperature: 0.1, TemperatureSet: true,
	})
	if err != nil {
		t.Fatalf("CallLLM: %v", err)
	}
	if gotMethod != http.MethodPost || gotPath != "/v1/messages" {
		t.Fatalf("request went to %s %s", gotMethod, gotPath)
	}
	message := resp.Choices[0].Message
	if message.Content != "pong" || message.ReasoningContent != "I should answer." {
		t.Fatalf("content/reasoning split: %+v", message)
	}
	if len(message.ToolCalls) != 1 || message.ToolCalls[0].Function.Name != "read_local_file" {
		t.Fatalf("tool call mapping: %+v", message.ToolCalls)
	}
	if message.ToolCalls[0].Function.Arguments != `{"filepath":"AGENTS.md"}` {
		t.Fatalf("tool arguments: %q", message.ToolCalls[0].Function.Arguments)
	}
	if resp.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("finish reason: %q", resp.Choices[0].FinishReason)
	}
	if resp.Usage == nil || resp.Usage.PromptTokens != 120 || resp.Usage.CompletionTokens != 7 {
		t.Fatalf("usage: %+v", resp.Usage)
	}
	if resp.Usage.PromptTokensDetails == nil || resp.Usage.PromptTokensDetails.CachedTokens != 40 || resp.Usage.PromptTokensDetails.CacheWriteTokens != 80 {
		t.Fatalf("cache details: %+v", resp.Usage.PromptTokensDetails)
	}
	if resp.PromptCache == nil || !resp.PromptCache.CacheHit || resp.PromptCache.CachedTokens != 40 {
		t.Fatalf("prompt cache: %+v", resp.PromptCache)
	}
}

func TestAnthropicClientStreamAssemblesDeltasAndToolInput(t *testing.T) {
	client, server := anthropicTestClient(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		events := []string{
			"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_2\",\"model\":\"deepseek-v4.1-flash\",\"usage\":{\"input_tokens\":120,\"cache_read_input_tokens\":40,\"cache_creation_input_tokens\":80}}}\n\n",
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"I should\"}}\n\n",
			"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"pong\"}}\n\n",
			"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
			"event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_2\",\"name\":\"read_local_file\",\"input\":{}}}\n\n",
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"filepath\\\":\"}}\n\n",
			"event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"\\\"AGENTS.md\\\"}\"}}\n\n",
			"event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
			"event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":7},\"prompt_cache\":{\"cached_tokens\":40,\"cache_hit\":true}}\n\n",
			"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n",
		}
		for _, event := range events {
			_, _ = w.Write([]byte(event))
		}
	})
	defer server.Close()

	var content, reasoning strings.Builder
	resp, err := client.CallLLM(context.Background(), types.ChatRequest{
		Model:     "deepseek-v4.1-flash",
		Messages:  []types.Message{{Role: "system", Content: "be terse"}, {Role: "user", Content: "hi"}},
		MaxTokens: 32, Temperature: 0.1, TemperatureSet: true,
		OnDelta: func(delta types.StreamDelta) {
			content.WriteString(delta.Content)
			reasoning.WriteString(delta.Reasoning)
		},
	})
	if err != nil {
		t.Fatalf("CallLLM stream: %v", err)
	}
	if content.String() != "pong" || reasoning.String() != "I should" {
		t.Fatalf("emitted deltas content=%q reasoning=%q", content.String(), reasoning.String())
	}
	message := resp.Choices[0].Message
	if message.Content != "pong" || message.ReasoningContent != "I should" {
		t.Fatalf("canonical content: %+v", message)
	}
	if len(message.ToolCalls) != 1 || message.ToolCalls[0].ID != "toolu_2" {
		t.Fatalf("streamed tool call: %+v", message.ToolCalls)
	}
	if message.ToolCalls[0].Function.Arguments != `{"filepath":"AGENTS.md"}` {
		t.Fatalf("streamed tool arguments: %q", message.ToolCalls[0].Function.Arguments)
	}
	if resp.PromptCache == nil || resp.PromptCache.CachedTokens != 40 || !resp.PromptCache.CacheHit {
		t.Fatalf("stream prompt cache: %+v", resp.PromptCache)
	}
	if resp.Choices[0].FinishReason != "tool_calls" {
		t.Fatalf("stream finish reason: %q", resp.Choices[0].FinishReason)
	}
}

func TestAnthropicPayloadConvertsHistoryAndMarksCacheBreakpoints(t *testing.T) {
	definitions := []tools.ToolDefinition{{Type: "function", Function: tools.FunctionDef{Name: "read_local_file"}}}
	payload, err := BuildAnthropicPayload(types.ChatRequest{
		Model: "deepseek-v4.1-flash",
		Messages: []types.Message{
			{Role: "system", Content: "system rules"},
			{Role: "user", Content: "first"},
			{Role: "assistant", Content: "ok", ReasoningContent: "thought", ToolCalls: []types.ToolCall{{ID: "toolu_1", Type: "function", Function: types.ToolCallFunction{Name: "read_local_file", Arguments: `{"filepath":"a"}`}}}},
			{Role: "tool", ToolCallID: "toolu_1", Content: "file body"},
			{Role: "user", Content: "second"},
		},
		MaxTokens: 64, Temperature: 2, TemperatureSet: true,
		Tools: definitions,
	})
	if err != nil {
		t.Fatalf("BuildAnthropicPayload: %v", err)
	}
	if payload.MaxTokens != 64 || payload.Temperature == nil || *payload.Temperature != 1 {
		t.Fatalf("sampling clamp: max=%d temperature=%v", payload.MaxTokens, payload.Temperature)
	}
	system, ok := payload.System.([]any)
	if !ok || len(system) != 1 {
		t.Fatalf("system block shape: %#v", payload.System)
	}
	block := system[0].(map[string]any)
	if block["text"] != "system rules" || block["cache_control"] == nil {
		t.Fatalf("system block: %#v", block)
	}
	if len(payload.Messages) != 3 {
		t.Fatalf("expected merged alternating messages, got %d: %+v", len(payload.Messages), payload.Messages)
	}
	if payload.Messages[1].Role != "assistant" || len(payload.Messages[1].Content) != 3 {
		t.Fatalf("assistant blocks: %+v", payload.Messages[1])
	}
	last := payload.Messages[2]
	if last.Role != "user" || len(last.Content) != 2 || last.Content[0]["type"] != "tool_result" || last.Content[1]["text"] != "second" {
		t.Fatalf("tool result and following user turn should merge: %+v", last)
	}
	if last.Content[len(last.Content)-1]["cache_control"] == nil {
		t.Fatalf("last user cache breakpoint: %+v", last)
	}
	encoded, err := json.Marshal(payload.Tools)
	if err != nil || !strings.Contains(string(encoded), `read_local_file`) || !strings.Contains(string(encoded), `input_schema`) {
		t.Fatalf("tool schema forwarding: %s", encoded)
	}
	if strings.Contains(string(encoded), `"function"`) {
		t.Fatalf("tools must use the Anthropic shape, not OpenAI shape: %s", encoded)
	}
}

func TestAnthropicClientRejectsWrongEndpoint(t *testing.T) {
	if _, err := NewAnthropicLLMClient(nil, "ftp://example.com", ""); err == nil {
		t.Fatal("expected invalid scheme to be rejected")
	}
}
