package agent

import (
	"context"
	"testing"

	"gobot/pkg/types"
)

type observerFixtureClient struct {
	request  types.ChatRequest
	response *types.ChatResponse
}

func (c *observerFixtureClient) CallLLM(_ context.Context, request types.ChatRequest) (*types.ChatResponse, error) {
	c.request = request
	return c.response, nil
}

func TestObservedLLMClientPreservesMetadataAndAggregatesActualResponseStats(t *testing.T) {
	inner := &observerFixtureClient{response: &types.ChatResponse{
		Usage:       &types.Usage{PromptTokens: 120, CompletionTokens: 18, CompletionTokensDetails: &types.TokenDetails{ReasoningTokens: 7}},
		Timings:     &types.Timings{PromptN: 80, PromptMs: 12.5, PredictedMs: 3.5},
		PromptCache: &types.PromptCache{CachedTokens: 90, CacheHit: true},
	}}
	metrics := &SessionMetrics{}
	client := &ObservedLLMClient{Inner: inner, Observer: metrics}
	req := types.ChatRequest{Model: "mellum-4b", SessionID: "session-a", UserID: "user-a", RequestID: "request-a"}
	if _, err := client.CallLLM(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	if inner.request.SessionID != req.SessionID || inner.request.UserID != req.UserID || inner.request.RequestID != req.RequestID || inner.request.Model != req.Model {
		t.Fatalf("request metadata changed: %#v", inner.request)
	}
	snapshot := metrics.Snapshot()
	if snapshot.RequestCount != 1 || snapshot.UsageRequestCount != 1 || snapshot.PromptTokens != 120 || snapshot.CompletionTokens != 18 || snapshot.ReasoningTokens != 7 {
		t.Fatalf("unexpected actual usage metrics: %#v", snapshot)
	}
	if snapshot.PromptN != 80 || snapshot.PromptMs != 12.5 || snapshot.PredictedMs != 3.5 || snapshot.RequestWallTimeMs <= 0 {
		t.Fatalf("unexpected timing metrics: %#v", snapshot)
	}
	if snapshot.PromptCacheHitCount != 1 || snapshot.PromptCacheTokens != 90 || !snapshot.PromptCacheStatusAvailable || snapshot.LatestPromptCache == nil || !snapshot.LatestPromptCache.CacheHit {
		t.Fatalf("unexpected cache metrics: %#v", snapshot)
	}
}

func TestObserveLoopLLMReplacesObserverForNewSessionMetrics(t *testing.T) {
	inner := &observerFixtureClient{response: &types.ChatResponse{}}
	firstMetrics := &SessionMetrics{}
	first := &ObservedLLMClient{Inner: inner, Observer: firstMetrics}
	secondMetrics := &SessionMetrics{}
	lctx := &LoopContext{LLMClient: first, Metrics: secondMetrics}
	ObserveLoopLLM(lctx)
	wrapped, ok := lctx.LLMClient.(*ObservedLLMClient)
	if !ok || wrapped.Observer != secondMetrics {
		t.Fatal("loop did not get a wrapper for its own session metrics")
	}
	if wrapped == first || wrapped.Inner != inner {
		t.Fatal("observer replacement mutated or nested the prior session wrapper")
	}
	_, _ = wrapped.CallLLM(context.Background(), types.ChatRequest{RequestID: "next"})
	if secondMetrics.Snapshot().RequestCount != 1 || firstMetrics.Snapshot().RequestCount != 0 {
		t.Fatal("observation went to the wrong session metrics")
	}
}
