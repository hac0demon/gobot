package agent

import (
	"context"
	"fmt"
	"strings"
	"time"
	"unicode/utf8"

	"gobot/pkg/prompts"
	"gobot/pkg/types"
)

// SafetyVerdict is the advisory outcome of a micro-model safety bouncer call.
// The SecurityGuard is the sole authorization authority: SafetyClear only lets
// the guard SKIP the human prompt for a call it already classified as needing
// approval. It never approves a blocked call and never changes the dangerous
// classification.
type SafetyVerdict int

const (
	// SafetyAsk means "interrupt the human". It is the default for YES, empty, a
	// tool call, malformed output, timeout, or an absent/unconfigured route.
	SafetyAsk SafetyVerdict = iota
	// SafetyClear means an unambiguous NO: the guard may auto-execute this one
	// call without prompting. It is a single pass, never a persistent grant.
	SafetyClear
)

// BouncerVerdict is attributable telemetry for one bouncer evaluation, so an
// auto-executed dangerous call can be traced back to the model that cleared it.
type BouncerVerdict struct {
	ToolName  string  `json:"tool_name"`
	ModelID   string  `json:"model_id,omitempty"`
	Slot      string  `json:"slot,omitempty"`
	Answer    string  `json:"answer"`
	Cleared   bool    `json:"cleared"`
	LatencyMs float64 `json:"latency_ms"`
}

const (
	// safetyBouncerTimeout bounds the advisory call so a slow micro model can
	// never hang the turn; a timeout is treated as "ask the human".
	safetyBouncerTimeout = 10 * time.Second
	// safetyBouncerMaxTokens keeps the YES/NO reply tiny so a bouncer call cannot
	// wander into a long explanation or burn the model budget.
	safetyBouncerMaxTokens = 8
)

// SafetyBouncer screens a pending, already-dangerous tool call using a micro
// model. It is advisory only; the SecurityGuard remains the sole authority.
type SafetyBouncer struct {
	route   AuxRoute
	goal    func() string
	metrics *SessionMetrics
	timeout time.Duration
}

// NewSafetyBouncer builds a bouncer over a resolved auxiliary route. goal returns
// the current user task; metrics records each verdict.
func NewSafetyBouncer(route AuxRoute, goal func() string, metrics *SessionMetrics) *SafetyBouncer {
	return &SafetyBouncer{route: route, goal: goal, metrics: metrics, timeout: safetyBouncerTimeout}
}

// Evaluate asks the micro model whether the pending call is safe. It returns
// SafetyClear only on an unambiguous NO; every other outcome — including any
// error, timeout, empty reply, tool call, or malformed output — is SafetyAsk,
// so an uncertain or missing answer always prompts the human.
func (b *SafetyBouncer) Evaluate(ctx context.Context, toolName, detail string) SafetyVerdict {
	if b == nil || b.route.Client == nil {
		return SafetyAsk
	}
	if ctx == nil {
		ctx = context.Background()
	}
	goal := ""
	if b.goal != nil {
		goal = b.goal()
	}
	user := fmt.Sprintf("TASK: %s\nTOOL: %s\nARGS: %s\nAnswer (NO or YES):",
		boundForBouncer(goal, 4000),
		boundForBouncer(toolName, 120),
		boundForBouncer(detail, 2000),
	)
	req := types.ChatRequest{
		Model: b.route.ModelID,
		Messages: []types.Message{
			{Role: "system", Content: prompts.SafetySingleShotPrompt()},
			{Role: "user", Content: user},
		},
		Temperature:    0,
		TemperatureSet: true,
		MaxTokens:      safetyBouncerMaxTokens,
	}
	req = PrepareRequestMetadata(req, types.RequestIdentity{})

	callCtx, cancel := context.WithTimeout(ctx, b.timeout)
	defer cancel()

	start := time.Now()
	resp, err := b.route.Client.CallLLM(callCtx, req)
	latency := float64(time.Since(start)) / float64(time.Millisecond)

	verdict := SafetyAsk
	answer := ""
	switch {
	case err != nil:
		answer = "error"
	case resp != nil && len(resp.Choices) > 0 && len(resp.Choices[0].Message.ToolCalls) > 0:
		answer = "tool_call"
	case resp != nil && len(resp.Choices) > 0:
		answer = classifySafetyAnswer(CleanModelResponseContent(resp.Choices[0].Message.Content))
		if answer == "NO" {
			verdict = SafetyClear
		}
	default:
		answer = "empty"
	}

	b.record(toolName, answer, verdict == SafetyClear, latency)
	return verdict
}

func (b *SafetyBouncer) record(toolName, answer string, cleared bool, latencyMs float64) {
	if b == nil || b.metrics == nil {
		return
	}
	b.metrics.ObserveSafetyBouncer(BouncerVerdict{
		ToolName:  toolName,
		ModelID:   b.route.ModelID,
		Slot:      b.route.Slot,
		Answer:    answer,
		Cleared:   cleared,
		LatencyMs: latencyMs,
	})
}

// classifySafetyAnswer reduces the model reply to a single token. It returns
// "NO" only when the entire reply is a bare NO (optionally with trailing
// punctuation). Extra words, hesitation, code fences, or a non-answer are all
// treated as uncertainty and fail toward prompting the human.
func classifySafetyAnswer(content string) string {
	trimmed := strings.TrimSpace(content)
	if trimmed == "" {
		return "YES"
	}
	stripped := strings.Trim(trimmed, ".,:;!?\"' \t\r\n")
	if strings.EqualFold(stripped, "NO") {
		return "NO"
	}
	return "YES"
}

// boundForBouncer caps a payload on a rune boundary so the bounded prompt never
// splits a multi-byte character.
func boundForBouncer(s string, maxBytes int) string {
	if len(s) <= maxBytes {
		return s
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(s[cut]) {
		cut--
	}
	return s[:cut] + "…"
}
