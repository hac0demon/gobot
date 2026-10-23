package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"gobot/pkg/types"
)

func TestPreparePayloadPreservesArgumentsAndOptionalFields(t *testing.T) {
	topP, topK, thinking := 0.85, 40, true
	req := types.ChatRequest{
		Model: "mellum", SessionID: "session-7", UserID: "user-3", RequestID: "req-9", TopP: &topP, TopK: &topK, Thinking: &thinking,
		Messages: []types.Message{{Role: "assistant", Content: "", ReasoningContent: "separate thought", ToolCalls: []types.ToolCall{{ID: "call-1", Type: "function", Function: types.ToolCallFunction{Name: "edit", Arguments: `{"code":"line 1\nline 2"}`}}}}, {Role: "tool", ToolCallID: "call-1", Content: "ok"}},
	}
	out := PreparePayloadForGemmaTemplate(req)
	if out.SessionID != req.SessionID || out.UserID != req.UserID || out.RequestID != req.RequestID || out.TopP == nil || *out.TopP != topP || out.TopK == nil || *out.TopK != topK || out.Thinking == nil || !*out.Thinking {
		t.Fatalf("request options lost: %+v", out)
	}
	if out.Messages[0].ToolCalls[0].Function.Arguments != req.Messages[0].ToolCalls[0].Function.Arguments {
		t.Fatal("canonical JSON arguments changed")
	}
	if out.Messages[0].ReasoningContent != "separate thought" || out.Temperature != 0 {
		t.Fatalf("reasoning or explicit zero temperature was lost: %+v", out.Messages[0])
	}
	if out.Messages[0].Role != "assistant" || out.Messages[1].Role != "tool" || out.Messages[1].ToolCallID != "call-1" {
		t.Fatalf("tool linkage changed: %+v", out.Messages)
	}
}

func TestCallLLMPreservesResponseMetadataAndDistinguishesClientErrors(t *testing.T) {
	t.Run("response round trip", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			var payload map[string]any
			if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
				t.Error(err)
			}
			if payload["session_id"] != "s1" || payload["user_id"] != "u1" || payload["request_id"] != "r1" {
				t.Errorf("request metadata missing: %#v", payload)
			}
			if temp, ok := payload["temperature"]; !ok || temp != float64(0) {
				t.Errorf("explicit zero temperature omitted: %#v", payload)
			}
			_, _ = w.Write([]byte(`{"id":"resp1","model":"gemma","usage":{"prompt_tokens":11,"completion_tokens":3,"total_tokens":14,"prompt_tokens_details":{"cached_tokens":5}},"timings":{"prompt_ms":4.5},"prompt_cache":{"cached_tokens":5,"cache_hit":true},"choices":[{"index":0,"message":{"role":"assistant","content":"<|channel>thought\nprivate via channel\n<channel|>answer","reasoning_content":"api reason"},"finish_reason":"stop"},{"index":1,"message":{"role":"assistant","content":"<|tool_call>call:edit{note:<|\"|><think>literal</think> \u0060<|channel>thought\u0060<|\"|>}<tool_call|>"},"finish_reason":"tool_calls"}]}`))
		}))
		defer server.Close()
		resp, err := NewDefaultLLMClient(server.Client(), server.URL).CallLLM(context.Background(), types.ChatRequest{Model: "gemma", SessionID: "s1", UserID: "u1", RequestID: "r1"})
		if err != nil {
			t.Fatal(err)
		}
		if resp.ID != "resp1" || resp.Usage == nil || resp.Usage.PromptTokensDetails.CachedTokens != 5 || resp.Timings.PromptMs != 4.5 || !resp.PromptCache.CacheHit {
			t.Fatalf("response metadata lost: %+v", resp)
		}
		if resp.Choices[0].Message.Content != "answer" || resp.Choices[0].Message.ReasoningContent != "private via channel\napi reason" {
			t.Fatalf("reasoning/display separation failed: %+v", resp.Choices[0].Message)
		}
		if len(resp.Choices[1].Message.ToolCalls) != 1 || resp.Choices[1].Message.Content != "" {
			t.Fatalf("native tool call did not become structured history: %+v", resp.Choices[1].Message)
		}
		var args map[string]any
		if err := json.Unmarshal([]byte(resp.Choices[1].Message.ToolCalls[0].Function.Arguments), &args); err != nil {
			t.Fatal(err)
		}
		if args["note"] != "<think>literal</think> `<|channel>thought`" {
			t.Fatalf("reasoning markers in tool args were changed: %#v", args)
		}
	})
	t.Run("4xx is not retried", func(t *testing.T) {
		count := 0
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			count++
			http.Error(w, "bad request", http.StatusBadRequest)
		}))
		defer server.Close()
		_, err := NewDefaultLLMClient(server.Client(), server.URL).CallLLM(context.Background(), types.ChatRequest{Model: "x"})
		if err == nil || !strings.Contains(err.Error(), "HTTP 400") || count != 1 {
			t.Fatalf("expected one 400 error, count=%d err=%v", count, err)
		}
	})
	t.Run("empty choices rejected", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write([]byte(`{"choices":[]}`)) }))
		defer server.Close()
		_, err := NewDefaultLLMClient(server.Client(), server.URL).CallLLM(context.Background(), types.ChatRequest{Model: "x"})
		if err == nil || !strings.Contains(err.Error(), "no choices") {
			t.Fatalf("expected empty choices error, got %v", err)
		}
	})
}

func TestQwenProfileDefaultsAndExplicitZeroTemperature(t *testing.T) {
	lctx := &LoopContext{SessionID: "session-q", UserID: "user-q"}
	request := PrepareLoopRequest(lctx, types.ChatRequest{Model: "Qwen3.6-Local"})
	if request.SessionID != "session-q" || request.UserID != "user-q" || request.RequestID == "" {
		t.Fatalf("request identity not populated: %+v", request)
	}
	second := PrepareLoopRequest(lctx, types.ChatRequest{Model: "Qwen3.6-Local"})
	if second.RequestID == request.RequestID {
		t.Fatalf("request ID reused across invocations: %q", request.RequestID)
	}
	if request.Temperature != 0.6 || request.TopP == nil || *request.TopP != 0.95 || request.TopK == nil || *request.TopK != 20 {
		t.Fatalf("Qwen 3.6 profile defaults missing: %+v", request)
	}
	if request.Thinking == nil || !*request.Thinking || request.PreserveThinking == nil || *request.PreserveThinking {
		t.Fatalf("Qwen 3.6 thinking defaults missing: %+v", request)
	}
	var kwargs map[string]any
	encoded, err := json.Marshal(request.ChatTemplateKwargs)
	if err != nil || json.Unmarshal(encoded, &kwargs) != nil || kwargs["enable_thinking"] != true || kwargs["preserve_thinking"] != false {
		t.Fatalf("Qwen template kwargs missing: %s, err=%v", encoded, err)
	}

	request = PrepareLoopRequest(lctx, types.ChatRequest{Model: "Qwen3.8-Local", TemperatureSet: true})
	if request.Temperature != 0 {
		t.Fatalf("explicit zero temperature was replaced: %+v", request)
	}
	if request.ReasoningEffort != "xhigh" || request.ChatTemplateKwargs["reasoning_effort"] != "xhigh" {
		t.Fatalf("Qwen 3.8 reasoning defaults missing: %+v", request)
	}
}

func TestPrepareRequestMetadataFillsMissingIdentityAndPreservesExplicitValues(t *testing.T) {
	prepared := PrepareRequestMetadata(types.ChatRequest{}, types.RequestIdentity{SessionID: "session-a", UserID: "user-a"})
	if prepared.SessionID != "session-a" || prepared.UserID != "user-a" || prepared.RequestID == "" {
		t.Fatalf("request identity not populated: %+v", prepared)
	}
	firstRequestID := prepared.RequestID

	explicit := PrepareRequestMetadata(types.ChatRequest{
		SessionID: "request-session", UserID: "request-user", RequestID: "request-id",
	}, types.RequestIdentity{SessionID: "fallback-session", UserID: "fallback-user"})
	if explicit.SessionID != "request-session" || explicit.UserID != "request-user" || explicit.RequestID != "request-id" {
		t.Fatalf("explicit request identity was overwritten: %+v", explicit)
	}
	if firstRequestID == explicit.RequestID {
		t.Fatalf("generated and explicit request IDs unexpectedly matched: %q", firstRequestID)
	}
}

func TestDirectQwenPayloadKeepsZeroTemperatureAndCarriesTemplateKwargs(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Error(err)
		}
		if payload["temperature"] != float64(0) {
			t.Errorf("direct zero temperature changed: %#v", payload["temperature"])
		}
		kwargs, ok := payload["chat_template_kwargs"].(map[string]any)
		if !ok || kwargs["enable_thinking"] != true || kwargs["preserve_thinking"] != true || kwargs["reasoning_effort"] != "xhigh" {
			t.Errorf("Qwen 3.8 kwargs missing: %#v", payload["chat_template_kwargs"])
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}]}`))
	}))
	defer server.Close()
	if _, err := NewDefaultLLMClient(server.Client(), server.URL).CallLLM(context.Background(), types.ChatRequest{Model: "Qwen3.8"}); err != nil {
		t.Fatal(err)
	}
}

func TestCallLLMParsesQwenTextCallWithRegisteredSchema(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		if err := json.NewDecoder(r.Body).Decode(&payload); err != nil {
			t.Error(err)
		}
		if payload["session_id"] != "session-http-qwen" || payload["request_id"] == "" {
			t.Errorf("request identity missing: %#v", payload)
		}
		response := types.ChatResponse{Choices: []types.ChatChoice{{Message: types.Message{Role: "assistant", Content: "<tool_call>\n<function=fixture>\n<parameter=count>\n4\n</parameter>\n<parameter=label>\nfour\n</parameter>\n</function>\n</tool_call>"}, FinishReason: "tool_calls"}}}
		encoded, _ := json.Marshal(response)
		_, _ = w.Write(encoded)
	}))
	defer server.Close()
	definitions := []map[string]any{{
		"type": "function",
		"function": map[string]any{
			"name": "fixture",
			"parameters": map[string]any{"type": "object", "properties": map[string]any{
				"count": map[string]any{"type": "integer"},
				"label": map[string]any{"type": "string"},
			}},
		},
	}}
	response, err := NewDefaultLLMClient(server.Client(), server.URL).CallLLM(context.Background(), types.ChatRequest{
		Model: "Qwen3.6-Local", SessionID: "session-http-qwen", Tools: definitions,
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(response.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("text tool call not recovered: %+v", response.Choices[0].Message)
	}
	call := response.Choices[0].Message.ToolCalls[0]
	var args map[string]any
	if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
		t.Fatal(err)
	}
	if call.Function.Name != "fixture" || args["count"] != float64(4) || args["label"] != "four" {
		t.Fatalf("Qwen call schema types incorrect: %+v %#v", call, args)
	}
}

func TestCallLLMStructuredToolCallsRemainAuthoritative(t *testing.T) {
	textCall := "<tool_call>\n<function=fixture>\n<parameter=count>\n4\n</parameter>\n</function>\n</tool_call>"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		response := types.ChatResponse{Choices: []types.ChatChoice{{Message: types.Message{
			Role: "assistant", Content: textCall,
			ToolCalls: []types.ToolCall{{ID: "api-call", Type: "function", Function: types.ToolCallFunction{Name: "api", Arguments: `{"source":"structured"}`}}},
		}, FinishReason: "tool_calls"}}}
		encoded, _ := json.Marshal(response)
		_, _ = w.Write(encoded)
	}))
	defer server.Close()
	response, err := NewDefaultLLMClient(server.Client(), server.URL).CallLLM(context.Background(), types.ChatRequest{Model: "Qwen3.6-Local"})
	if err != nil {
		t.Fatal(err)
	}
	message := response.Choices[0].Message
	if len(message.ToolCalls) != 1 || message.ToolCalls[0].ID != "api-call" || message.ToolCalls[0].Function.Name != "api" {
		t.Fatalf("structured API call was replaced: %+v", message.ToolCalls)
	}
	if message.Content != "" {
		t.Fatalf("recognized textual duplicate was not removed from visible content: %q", message.Content)
	}
}
