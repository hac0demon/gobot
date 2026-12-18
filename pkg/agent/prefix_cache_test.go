package agent

import (
	"context"
	"testing"

	"gobot/pkg/types"
)

func TestFingerprintSessionPrefixIgnoresConversationTail(t *testing.T) {
	base := []types.Message{
		{Role: "system", Content: "rules"},
		{Role: "user", Content: "first"},
	}
	tools := []string{"schema"}
	first := FingerprintSessionPrefix("deepseek-v4.1-flash", base, tools)
	appended := append(append([]types.Message(nil), base...), types.Message{Role: "assistant", Content: "answer"})
	second := FingerprintSessionPrefix("deepseek-v4.1-flash", appended, tools)
	if first.Fingerprint != second.Fingerprint {
		t.Fatalf("appending a turn must not change the stable prefix: %s vs %s", first.Fingerprint, second.Fingerprint)
	}
	if first.SystemBytes != len("rules") || first.ToolBytes == 0 {
		t.Fatalf("prefix sizes: %+v", first)
	}
}

func TestFingerprintSessionPrefixChangesOnSystemToolOrModelChange(t *testing.T) {
	messages := []types.Message{{Role: "system", Content: "rules"}, {Role: "user", Content: "go"}}
	tools := []string{"schema"}
	base := FingerprintSessionPrefix("model-a", messages, tools)
	cases := map[string]SessionPrefixFingerprint{
		"system": FingerprintSessionPrefix("model-a", []types.Message{{Role: "system", Content: "different rules"}, {Role: "user", Content: "go"}}, tools),
		"tools":  FingerprintSessionPrefix("model-a", messages, []string{"other schema"}),
		"model":  FingerprintSessionPrefix("model-b", messages, tools),
	}
	for label, changed := range cases {
		if changed.Fingerprint == base.Fingerprint {
			t.Fatalf("%s change must change the prefix fingerprint", label)
		}
	}
}

type prefixFixtureClient struct {
	response *types.ChatResponse
}

func (c *prefixFixtureClient) CallLLM(_ context.Context, _ types.ChatRequest) (*types.ChatResponse, error) {
	return c.response, nil
}

func TestSessionMetricsAttributesPrefixChangesAndCacheReuse(t *testing.T) {
	metrics := &SessionMetrics{}
	client := &ObservedLLMClient{Inner: &prefixFixtureClient{response: &types.ChatResponse{
		Usage:       &types.Usage{PromptTokens: 100, PromptTokensDetails: &types.TokenDetails{CachedTokens: 80}},
		PromptCache: &types.PromptCache{CachedTokens: 80, CacheHit: true},
	}}, Observer: metrics}
	req := types.ChatRequest{
		Model:    "deepseek-v4.1-flash",
		Messages: []types.Message{{Role: "system", Content: "rules"}, {Role: "user", Content: "first"}},
		Tools:    []string{"schema"},
	}
	if _, err := client.CallLLM(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	snapshot := metrics.Snapshot()
	if snapshot.LatestPrefixFingerprint == "" || snapshot.PrefixChangeCount != 0 {
		t.Fatalf("first request prefix telemetry: %+v", snapshot)
	}
	if snapshot.LatestCacheEconomics == nil || snapshot.LatestCacheEconomics.PrefixFingerprint != snapshot.LatestPrefixFingerprint {
		t.Fatalf("cache economics must carry the prefix: %+v", snapshot.LatestCacheEconomics)
	}
	req.Messages[0].Content = "changed rules"
	if _, err := client.CallLLM(context.Background(), req); err != nil {
		t.Fatal(err)
	}
	snapshot = metrics.Snapshot()
	if snapshot.PrefixChangeCount != 1 {
		t.Fatalf("prefix change count: %d", snapshot.PrefixChangeCount)
	}
}
