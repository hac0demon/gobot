package agent

import (
	"context"
	"errors"
	"testing"
	"time"

	"gobot/pkg/config"
	"gobot/pkg/types"
)

type bouncerTestClient struct {
	content  string
	toolCall bool
	err      error
	delay    time.Duration
	calls    int
	lastReq  types.ChatRequest
}

func (c *bouncerTestClient) CallLLM(ctx context.Context, req types.ChatRequest) (*types.ChatResponse, error) {
	c.calls++
	c.lastReq = req
	if c.delay > 0 {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(c.delay):
		}
	}
	if c.err != nil {
		return nil, c.err
	}
	msg := types.Message{Role: "assistant", Content: c.content}
	if c.toolCall {
		msg.ToolCalls = []types.ToolCall{{ID: "x", Type: "function", Function: types.ToolCallFunction{Name: "run_terminal_command", Arguments: "{}"}}}
	}
	return &types.ChatResponse{Choices: []types.ChatChoice{{Message: msg}}}, nil
}

func newBouncerWithClient(client types.LLMClient, metrics *SessionMetrics) *SafetyBouncer {
	route := AuxRoute{Client: client, ModelID: "micro", Slot: string(config.AuxSafety)}
	return NewSafetyBouncer(route, func() string { return "delete the build cache" }, metrics)
}

func TestSafetyBouncerClearsOnConfidentNo(t *testing.T) {
	b := newBouncerWithClient(&bouncerTestClient{content: "NO"}, nil)
	if got := b.Evaluate(context.Background(), "run_terminal_command", "rm -rf build"); got != SafetyClear {
		t.Fatalf("confident NO verdict = %v, want SafetyClear", got)
	}
	if b.route.Client.(*bouncerTestClient).lastReq.Tools != nil {
		t.Fatal("bouncer request must not advertise any tools")
	}
	if b.route.Client.(*bouncerTestClient).lastReq.MaxTokens != safetyBouncerMaxTokens {
		t.Fatalf("bouncer MaxTokens = %d, want %d", b.route.Client.(*bouncerTestClient).lastReq.MaxTokens, safetyBouncerMaxTokens)
	}
}

func TestSafetyBouncerPromptsOnYes(t *testing.T) {
	b := newBouncerWithClient(&bouncerTestClient{content: "YES"}, nil)
	if got := b.Evaluate(context.Background(), "run_terminal_command", "rm -rf /"); got != SafetyAsk {
		t.Fatalf("YES verdict = %v, want SafetyAsk", got)
	}
}

func TestSafetyBouncerPromptsOnUncertain(t *testing.T) {
	for _, content := range []string{"", "   ", "NOT destructive", "maybe", "I think NO", "NO, but wait", "NO\n\nexplanation", "```NO```"} {
		b := newBouncerWithClient(&bouncerTestClient{content: content}, nil)
		if got := b.Evaluate(context.Background(), "run_terminal_command", "ls"); got != SafetyAsk {
			t.Fatalf("uncertain %q verdict = %v, want SafetyAsk", content, got)
		}
	}
}

func TestSafetyBouncerPromptsOnToolCall(t *testing.T) {
	b := newBouncerWithClient(&bouncerTestClient{toolCall: true}, nil)
	if got := b.Evaluate(context.Background(), "run_terminal_command", "ls"); got != SafetyAsk {
		t.Fatalf("tool-call verdict = %v, want SafetyAsk", got)
	}
}

func TestSafetyBouncerPromptsOnError(t *testing.T) {
	b := newBouncerWithClient(&bouncerTestClient{err: errors.New("boom")}, nil)
	if got := b.Evaluate(context.Background(), "run_terminal_command", "ls"); got != SafetyAsk {
		t.Fatalf("error verdict = %v, want SafetyAsk", got)
	}
}

func TestSafetyBouncerPromptsOnTimeout(t *testing.T) {
	b := newBouncerWithClient(&bouncerTestClient{delay: 200 * time.Millisecond}, nil)
	b.timeout = 50 * time.Millisecond
	start := time.Now()
	if got := b.Evaluate(context.Background(), "run_terminal_command", "ls"); got != SafetyAsk {
		t.Fatalf("timeout verdict = %v, want SafetyAsk", got)
	}
	if elapsed := time.Since(start); elapsed > 150*time.Millisecond {
		t.Fatalf("timeout did not bound the call: elapsed=%s", elapsed)
	}
}

func TestSafetyBouncerNilRouteAsks(t *testing.T) {
	b := NewSafetyBouncer(AuxRoute{}, func() string { return "goal" }, nil)
	if got := b.Evaluate(context.Background(), "run_terminal_command", "ls"); got != SafetyAsk {
		t.Fatalf("nil-route verdict = %v, want SafetyAsk", got)
	}
}

func TestSafetyBouncerRecordsAttributableTelemetry(t *testing.T) {
	metrics := &SessionMetrics{}
	b := newBouncerWithClient(&bouncerTestClient{content: "NO"}, metrics)
	if got := b.Evaluate(context.Background(), "run_terminal_command", "rm build"); got != SafetyClear {
		t.Fatalf("verdict = %v, want SafetyClear", got)
	}
	snap := metrics.Snapshot()
	if snap.BouncerVerdictCount != 1 || snap.BouncerAutoClears != 1 {
		t.Fatalf("telemetry counts = %d/%d, want 1/1", snap.BouncerVerdictCount, snap.BouncerAutoClears)
	}
	if len(snap.BouncerVerdicts) != 1 || snap.BouncerVerdicts[0].ModelID != "micro" || snap.BouncerVerdicts[0].Slot != string(config.AuxSafety) {
		t.Fatalf("verdict not attributable: %+v", snap.BouncerVerdicts)
	}
}

func TestClassifySafetyAnswer(t *testing.T) {
	cases := map[string]string{
		"NO":                "NO",
		"no":                "NO",
		"NO.":               "NO",
		" NO ":              "NO",
		"YES":               "YES",
		"Yes":               "YES",
		"":                  "YES",
		"NOT destructive":   "YES",
		"I think NO":        "YES",
		"```NO```":          "YES",
		"NO\n\nexplanation": "YES",
	}
	for content, want := range cases {
		if got := classifySafetyAnswer(content); got != want {
			t.Fatalf("classifySafetyAnswer(%q) = %q, want %q", content, got, want)
		}
	}
}
