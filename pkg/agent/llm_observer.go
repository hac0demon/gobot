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
	Err         error
}

type LLMCallObserver interface {
	ObserveLLMCall(LLMCallObservation)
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
	resp, err := c.Inner.CallLLM(ctx, req)
	if c.Observer != nil {
		observation := LLMCallObservation{
			SessionID: req.SessionID,
			UserID:    req.UserID,
			RequestID: req.RequestID,
			Model:     req.Model,
			Duration:  time.Since(started),
			Err:       err,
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
	} else {
		m.snapshot.LatestPromptCache = nil
		m.snapshot.PromptCacheStatusAvailable = false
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
	return result
}
