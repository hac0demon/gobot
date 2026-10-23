package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"gobot/pkg/types"
)

func TestCallLLMStreamsBeforeCompletionAndAssemblesMetadataAndTools(t *testing.T) {
	release := make(chan struct{})
	requestSeen := make(chan bool, 1)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		_ = json.NewDecoder(r.Body).Decode(&payload)
		requestSeen <- payload["stream"] == true
		w.Header().Set("Content-Type", "text/event-stream")
		flusher := w.(http.Flusher)
		fmt.Fprint(w, `data: {"id":"c1","choices":[{"index":0,"delta":{"content":"hello "},"finish_reason":null}]}`+"\r\n\r\n")
		flusher.Flush()
		<-release
		fmt.Fprint(w, `data: {"choices":[{"index":0,"delta":{"content":"world","reasoning_content":"think","tool_calls":[{"index":0,"id":"call_x","type":"function","function":{"name":"read","arguments":"{\"p\":1}"}}]},"finish_reason":null}]}`+"\n\n")
		fmt.Fprint(w, `data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`+"\n\n")
		fmt.Fprint(w, "data: {\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":3},\n")
		fmt.Fprint(w, "data: \"timings\":{\"prompt_n\":7,\"predicted_n\":3,\"prompt_ms\":2},\n")
		fmt.Fprint(w, "data: \"prompt_cache\":{\"cached_tokens\":4,\"cache_hit\":true}}\n\n")
		fmt.Fprint(w, "data: [DONE]\r\n\r\n")
		flusher.Flush()
	}))
	defer server.Close()

	deltas := make(chan types.StreamDelta, 4)
	req := types.ChatRequest{Model: "generic", OnDelta: func(d types.StreamDelta) { deltas <- d }}
	result := make(chan struct {
		resp *types.ChatResponse
		err  error
	}, 1)
	go func() {
		resp, err := NewDefaultLLMClient(server.Client(), server.URL).CallLLM(context.Background(), req)
		result <- struct {
			resp *types.ChatResponse
			err  error
		}{resp, err}
	}()
	select {
	case streamed := <-requestSeen:
		if !streamed {
			t.Fatal("request did not enable streaming")
		}
	case <-time.After(time.Second):
		t.Fatal("server did not receive request")
	}
	select {
	case delta := <-deltas:
		if delta.Content != "hello " {
			t.Fatalf("first delta = %#v", delta)
		}
	case <-time.After(time.Second):
		t.Fatal("first token was not delivered while generation was waiting")
	}
	select {
	case <-result:
		t.Fatal("CallLLM completed before the server finished generation")
	default:
	}
	close(release)
	out := <-result
	if out.err != nil {
		t.Fatal(out.err)
	}
	if got := out.resp.Choices[0].Message.Content; got != "hello world" {
		t.Fatalf("content = %q", got)
	}
	if got := out.resp.Choices[0].Message.ReasoningContent; got != "think" {
		t.Fatalf("reasoning = %q", got)
	}
	if got := out.resp.Choices[0].Message.ToolCalls; len(got) != 1 || got[0].Function.Arguments != `{"p":1}` {
		t.Fatalf("tool calls = %#v", got)
	}
	if out.resp.Usage == nil || out.resp.Usage.PromptTokens != 7 || out.resp.Timings == nil || out.resp.Timings.PromptN != 7 || out.resp.PromptCache == nil || !out.resp.PromptCache.CacheHit {
		t.Fatalf("metadata not assembled: %#v", out.resp)
	}
}

func TestCallLLMStreamingHoldsProtocolMarkerAndRejectsIncompleteWithoutRetry(t *testing.T) {
	requests := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requests++
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"visible <tool_call>secret\"}}]}\n\n")
	}))
	defer server.Close()
	var fragments []string
	resp, err := NewDefaultLLMClient(server.Client(), server.URL).CallLLM(context.Background(), types.ChatRequest{
		Model: "generic", OnDelta: func(delta types.StreamDelta) { fragments = append(fragments, delta.Content) },
	})
	if err == nil || resp != nil {
		t.Fatalf("incomplete stream = (%#v, %v), want error", resp, err)
	}
	if requests != 1 {
		t.Fatalf("streaming request retried %d times", requests)
	}
	if got := strings.Join(fragments, ""); got != "visible " {
		t.Fatalf("leaked or lost streamed content: %q", got)
	}
}

func TestCallLLMStreamRejectsInvalidCompletionAndChoiceIndices(t *testing.T) {
	tests := []struct {
		name string
		data string
	}{
		{
			name: "done without finish reason",
			data: `data: {"choices":[{"index":0,"delta":{"content":"partial"}}]}` + "\n\n" + "data: [DONE]\n\n",
		},
		{
			name: "nonzero choice index",
			data: `data: {"choices":[{"index":2147483647,"delta":{"content":"partial"}}]}` + "\n\n" + `data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}` + "\n\n" + "data: [DONE]\n\n",
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				_, _ = fmt.Fprint(w, test.data)
			}))
			defer server.Close()
			resp, err := NewDefaultLLMClient(server.Client(), server.URL).CallLLM(context.Background(), types.ChatRequest{
				Model: "generic", OnDelta: func(types.StreamDelta) {},
			})
			if err == nil || resp != nil {
				t.Fatalf("invalid stream returned (%#v, %v)", resp, err)
			}
		})
	}
}

func TestCallLLMStreamEmitsPrefixBeforeProtocolMarkerExactlyOnce(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"choices":[{"index":0,"delta":{"content":"visible<tool_call>{\"name\":\"read\",\"arguments\":{\"p\":1}}</tool_call>"}}]}`+"\n\n")
		_, _ = fmt.Fprint(w, `data: {"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}`+"\n\n")
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
	}))
	defer server.Close()
	var got strings.Builder
	resp, err := NewDefaultLLMClient(server.Client(), server.URL).CallLLM(context.Background(), types.ChatRequest{
		Model: "broadcom/mellum-2.1",
		Tools: []map[string]any{{"type": "function", "function": map[string]any{
			"name": "read", "parameters": map[string]any{"type": "object", "properties": map[string]any{"p": map[string]any{"type": "integer"}}},
		}}},
		OnDelta: func(delta types.StreamDelta) { got.WriteString(delta.Content) },
	})
	if err != nil {
		t.Fatal(err)
	}
	if got.String() != "visible" {
		t.Fatalf("streamed content = %q", got.String())
	}
	if resp.Choices[0].Message.Content != "visible" || len(resp.Choices[0].Message.ToolCalls) != 1 {
		t.Fatalf("canonical response = %#v", resp.Choices[0].Message)
	}
}
