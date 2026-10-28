package agent

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"gobot/pkg/types"
)

func TestProviderLLMClientBearerAuthForNonStreamingAndStreaming(t *testing.T) {
	const key = "fusion-test-secret"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/chat/completions" {
			http.Error(w, "unexpected path", http.StatusNotFound)
			return
		}
		if got := r.Header.Get("Authorization"); got != "Bearer "+key {
			http.Error(w, "missing bearer auth", http.StatusUnauthorized)
			return
		}
		if strings.Contains(r.Header.Get("Accept"), "text/event-stream") {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"streamed\"},\"finish_reason\":null}]}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"choices":[{"index":0,"message":{"role":"assistant","content":"ordinary"},"finish_reason":"stop"}]}`)
	}))
	defer server.Close()

	client, err := NewProviderLLMClient(server.Client(), server.URL+"/v1/", key)
	if err != nil {
		t.Fatal(err)
	}
	request := types.ChatRequest{Model: "fusion-model", Messages: []types.Message{{Role: "user", Content: "hello"}}}
	response, err := client.CallLLM(context.Background(), request)
	if err != nil || response.Choices[0].Message.Content != "ordinary" {
		t.Fatalf("non-stream response = (%+v, %v)", response, err)
	}
	var delta strings.Builder
	request.OnDelta = func(fragment types.StreamDelta) { delta.WriteString(fragment.Content) }
	response, err = client.CallLLM(context.Background(), request)
	if err != nil || response.Choices[0].Message.Content != "streamed" || delta.String() != "streamed" {
		t.Fatalf("stream response = (%+v, %v), emitted %q", response, err, delta.String())
	}
}

func TestProviderLLMClientRejectsUnsafeEndpoint(t *testing.T) {
	for _, endpoint := range []string{"file:///tmp/v1", "https://user:pass@example.com/v1", "https://example.com/v1?x=y", "https://example.com/v1#fragment"} {
		if client, err := NewProviderLLMClient(nil, endpoint, "key"); err == nil || client != nil {
			t.Errorf("endpoint %q accepted: client=%+v err=%v", endpoint, client, err)
		}
	}
}
