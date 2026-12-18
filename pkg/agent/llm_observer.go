package agent

import (
	"context"
	"sync"
	"time"

	"gobot/pkg/types"
)

// LLMCallObservation contains actual response metadata, never estimates presented
// as model usage. The original request identity and model are retained.
type LLMCallObservation struct {
	SessionID   string
	UserID      string
	RequestID   string
	Model       string
	Duration    time.Duration
	Usage       *types.Usage
	Timings     *types.Timings
	PromptCache *types.PromptCache
	// Prefix fields describe the stable request prefix a provider can cache.
	PrefixFingerprint string
	PrefixSystemBytes int
	PrefixToolBytes   int
	Err               error
}

type LLMCallObserver interface {
	ObserveLLMCall(LLMCallObservation)
}

// CacheEconomics is the prompt-cache data of a single request joined to that
// request's identity and prompt size, so compaction's cache-rewrite cost is
// computable per request rather than as a session aggregate. Absent cache
// metadata is reported as Available=false — never as a zero cost — so a missing
// field cannot be mistaken for "no cache to protect".
type CacheEconomics struct {
	Available    bool   `json:"available"`
	RequestID    string `json:"request_id,omitempty"`
	Model        string `json:"model,omitempty"`
	PromptTokens int64  `json:"prompt_tokens"`
	CachedTokens int64  `json:"cached_tokens"`
	CacheHit     bool   `json:"cache_hit"`
	// PrefixFingerprint joins this request's cache reuse to the exact prefix it
	// reused, so a later change can be attributed instead of guessed.
	PrefixFingerprint string `json:"prefix_fingerprint,omitempty"`
	PrefixBytes       int    `json:"prefix_bytes,omitempty"`
}

// ObservedLLMClient transparently delegates canonical requests to an LLMClient
// and reports actual response usage, timing, cache, and errors to an observer.
type ObservedLLMClient struct {
	Inner    types.LLMClient
	Observer LLMCallObserver
}

// ObserveLoopLLM installs one observer wrapper for all calls made through the
// loop's shared client. Call it once before planner/worker/escalation dispatch.
func ObserveLoopLLM(lctx *LoopContext) {
	if lctx == nil || lctx.LLMClient == nil || lctx.Metrics == nil {
		return
	}
	if observed, ok := lctx.LLMClient.(*ObservedLLMClient); ok {
		if observed.Observer == lctx.Metrics {
			return
		}
		lctx.LLMClient = &ObservedLLMClient{Inner: observed.Inner, Observer: lctx.Metrics}
		return
	}
	lctx.LLMClient = &ObservedLLMClient{Inner: lctx.LLMClient, Observer: lctx.Metrics}
}

func (c *ObservedLLMClient) CallLLM(ctx context.Context, req types.ChatRequest) (*types.ChatResponse, error) {
	started := time.Now()
	prefix := FingerprintSessionPrefix(req.Model, req.Messages, req.Tools)
	resp, err := c.Inner.CallLLM(ctx, req)
	if c.Observer != nil {
		observation := LLMCallObservation{
			SessionID:         req.SessionID,
			UserID:            req.UserID,
			RequestID:         req.RequestID,
			Model:             req.Model,
			Duration:          time.Since(started),
			PrefixFingerprint: prefix.Fingerprint,
			PrefixSystemBytes: prefix.SystemBytes,
			PrefixToolBytes:   prefix.ToolBytes,
			Err:               err,
		}
		if resp != nil {
			if resp.Usage != nil {
				usage := *resp.Usage
				if usage.PromptTokensDetails != nil {
					details := *usage.PromptTokensDetails
					usage.PromptTokensDetails = &details
				}
				if usage.CompletionTokensDetails != nil {
					details := *usage.CompletionTokensDetails
					usage.CompletionTokensDetails = &details
				}
				observation.Usage = &usage
			}
			if resp.Timings != nil {
				timings := *resp.Timings
				observation.Timings = &timings
			}
			if resp.PromptCache != nil {
				cache := *resp.PromptCache
				observation.PromptCache = &cache
			}
		}
		c.Observer.ObserveLLMCall(observation)
	}
	return resp, err
}

type SessionMetricsSnapshot struct {
	RequestCount               int                `json:"request_count"`
	FailedRequestCount         int                `json:"failed_request_count"`
	UsageRequestCount          int                `json:"usage_request_count"`
	PromptTokens               int64              `json:"prompt_tokens"`
	CompletionTokens           int64              `json:"completion_tokens"`
	ReasoningTokens            int64              `json:"reasoning_tokens"`
	PromptN                    int64              `json:"prompt_n"`
	PromptMs                   float64            `json:"prompt_ms"`
	PredictedMs                float64            `json:"predicted_ms"`
	RequestWallTimeMs          float64            `json:"request_wall_time_ms"`
	PromptCacheHitCount        int                `json:"prompt_cache_hit_count"`
	PromptCacheTokens          int64              `json:"prompt_cache_tokens"`
	LatestModel                string             `json:"latest_model,omitempty"`
	PromptCacheStatusAvailable bool               `json:"prompt_cache_status_available"`
	LatestPromptCache          *types.PromptCache `json:"latest_prompt_cache,omitempty"`
	// LatestCacheEconomics joins the most recent request's cache reuse to that
	// request's prompt size and identity, so the compaction economic gate can
	// weigh rewriting the prefix against the warm cache it would destroy.
	LatestCacheEconomics *CacheEconomics `json:"latest_cache_economics,omitempty"`
	// Prefix telemetry attributes a warm cache to the exact stable prefix and
	// counts resets, so /cache can explain a cold turn instead of guessing.
	LatestPrefixFingerprint string           `json:"latest_prefix_fingerprint,omitempty"`
	LatestPrefixSystemBytes int              `json:"latest_prefix_system_bytes,omitempty"`
	LatestPrefixToolBytes   int              `json:"latest_prefix_tool_bytes,omitempty"`
	PrefixChangeCount       int              `json:"prefix_change_count"`
	BouncerVerdictCount     int              `json:"bouncer_verdict_count"`
	BouncerAutoClears       int              `json:"bouncer_auto_clears"`
	BouncerVerdicts         []BouncerVerdict `json:"bouncer_verdicts,omitempty"`
}

// SessionMetrics aggregates actual usage and response telemetry per session.
type SessionMetrics struct {
	mu       sync.RWMutex
	snapshot SessionMetricsSnapshot
}

func (m *SessionMetrics) ObserveLLMCall(observation LLMCallObservation) {
	if m == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.snapshot.RequestCount++
	m.snapshot.RequestWallTimeMs += float64(observation.Duration) / float64(time.Millisecond)
	m.snapshot.LatestModel = observation.Model
	if observation.PrefixFingerprint != "" {
		if m.snapshot.LatestPrefixFingerprint != "" && m.snapshot.LatestPrefixFingerprint != observation.PrefixFingerprint {
			m.snapshot.PrefixChangeCount++
		}
		m.snapshot.LatestPrefixFingerprint = observation.PrefixFingerprint
		m.snapshot.LatestPrefixSystemBytes = observation.PrefixSystemBytes
		m.snapshot.LatestPrefixToolBytes = observation.PrefixToolBytes
	}
	if observation.Err != nil {
		m.snapshot.FailedRequestCount++
	}
	if observation.Usage != nil {
		m.snapshot.UsageRequestCount++
		m.snapshot.PromptTokens += int64(observation.Usage.PromptTokens)
		m.snapshot.CompletionTokens += int64(observation.Usage.CompletionTokens)
		if observation.Usage.CompletionTokensDetails != nil {
			m.snapshot.ReasoningTokens += int64(observation.Usage.CompletionTokensDetails.ReasoningTokens)
		}
	}
	if observation.Timings != nil {
		m.snapshot.PromptN += int64(observation.Timings.PromptN)
		m.snapshot.PromptMs += observation.Timings.PromptMs
		m.snapshot.PredictedMs += observation.Timings.PredictedMs
	}
	if observation.PromptCache != nil {
		if observation.PromptCache.CacheHit {
			m.snapshot.PromptCacheHitCount++
		}
		m.snapshot.PromptCacheTokens += int64(observation.PromptCache.CachedTokens)
		cache := *observation.PromptCache
		m.snapshot.LatestPromptCache = &cache
		m.snapshot.PromptCacheStatusAvailable = true
		var promptTokens int64
		if observation.Usage != nil {
			promptTokens = int64(observation.Usage.PromptTokens)
		}
		m.snapshot.LatestCacheEconomics = &CacheEconomics{
			Available:         true,
			RequestID:         observation.RequestID,
			Model:             observation.Model,
			PromptTokens:      promptTokens,
			CachedTokens:      int64(observation.PromptCache.CachedTokens),
			CacheHit:          observation.PromptCache.CacheHit,
			PrefixFingerprint: observation.PrefixFingerprint,
			PrefixBytes:       observation.PrefixSystemBytes + observation.PrefixToolBytes,
		}
	} else {
		m.snapshot.LatestPromptCache = nil
		m.snapshot.PromptCacheStatusAvailable = false
		m.snapshot.LatestCacheEconomics = &CacheEconomics{
			Available:         false,
			RequestID:         observation.RequestID,
			Model:             observation.Model,
			PrefixFingerprint: observation.PrefixFingerprint,
			PrefixBytes:       observation.PrefixSystemBytes + observation.PrefixToolBytes,
		}
	}
}

// maxBouncerVerdicts bounds the attributable verdict list so an unbounded number
// of advisory calls cannot grow session telemetry without limit.
const maxBouncerVerdicts = 50

// ObserveSafetyBouncer records one micro-model bouncer verdict for attribution.
func (m *SessionMetrics) ObserveSafetyBouncer(verdict BouncerVerdict) {
	if m == nil {
		return
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	m.snapshot.BouncerVerdictCount++
	if verdict.Cleared {
		m.snapshot.BouncerAutoClears++
	}
	m.snapshot.BouncerVerdicts = append(m.snapshot.BouncerVerdicts, verdict)
	if len(m.snapshot.BouncerVerdicts) > maxBouncerVerdicts {
		m.snapshot.BouncerVerdicts = append([]BouncerVerdict(nil), m.snapshot.BouncerVerdicts[len(m.snapshot.BouncerVerdicts)-maxBouncerVerdicts:]...)
	}
}

func (m *SessionMetrics) Snapshot() SessionMetricsSnapshot {
	if m == nil {
		return SessionMetricsSnapshot{}
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	result := m.snapshot
	if result.LatestPromptCache != nil {
		cache := *result.LatestPromptCache
		result.LatestPromptCache = &cache
	}
	if result.LatestCacheEconomics != nil {
		economics := *result.LatestCacheEconomics
		result.LatestCacheEconomics = &economics
	}
	if len(result.BouncerVerdicts) > 0 {
		verdicts := make([]BouncerVerdict, len(result.BouncerVerdicts))
		copy(verdicts, result.BouncerVerdicts)
		result.BouncerVerdicts = verdicts
	}
	return result
}

// LatestCacheEconomics returns the most recent request's joined cache data. A
// nil metrics object or a request without cache metadata returns Available=false
// (unavailable), never a zero-cost result, so callers cannot treat missing data
// as "no warm cache to protect."
func (m *SessionMetrics) LatestCacheEconomics() CacheEconomics {
	if m == nil {
		return CacheEconomics{}
	}
	m.mu.RLock()
	defer m.mu.RUnlock()
	if m.snapshot.LatestCacheEconomics == nil {
		return CacheEconomics{}
	}
	return *m.snapshot.LatestCacheEconomics
}
