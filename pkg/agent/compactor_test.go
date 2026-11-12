package agent

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"testing"

	"gobot/pkg/config"
	gobotContext "gobot/pkg/context"
	"gobot/pkg/prompts"
	"gobot/pkg/types"
)

func warmMetrics(cached int, hit bool) *SessionMetrics {
	m := &SessionMetrics{}
	m.ObserveLLMCall(LLMCallObservation{
		RequestID:   "r1",
		Model:       "main-model",
		Usage:       &types.Usage{PromptTokens: 20000},
		PromptCache: &types.PromptCache{CachedTokens: cached, CacheHit: hit},
	})
	return m
}

func TestEvaluateCompactionEconomicsRejectsWarmCache(t *testing.T) {
	cache := CacheEconomics{Available: true, CachedTokens: 8000, CacheHit: true}
	compact, reason := evaluateCompactionEconomics(10000, 4096, 32768, cache)
	if compact {
		t.Fatalf("warm cache reuse must reject compaction: %s", reason)
	}
}

func TestEvaluateCompactionEconomicsUnavailableNeverTriggers(t *testing.T) {
	compact, reason := evaluateCompactionEconomics(10000, 4096, 32768, CacheEconomics{})
	if compact {
		t.Fatalf("unavailable cache metadata must not trigger compaction: %s", reason)
	}
}

func TestEvaluateCompactionEconomicsOverflowHardOverride(t *testing.T) {
	// Even a warm cache cannot block a hard window overflow.
	cache := CacheEconomics{Available: true, CachedTokens: 8000, CacheHit: true}
	compact, _ := evaluateCompactionEconomics(40000, 4096, 32768, cache)
	if !compact {
		t.Fatal("window overflow must be a hard override that bypasses the economics")
	}
}

func TestEvaluateCompactionEconomicsColdCacheLargeContext(t *testing.T) {
	cache := CacheEconomics{Available: true, CacheHit: false}
	compact, _ := evaluateCompactionEconomics(20000, 4096, 32768, cache)
	if !compact {
		t.Fatal("cold cache with a large prompt should justify rewriting the prefix")
	}
}

func TestEvaluateCompactionEconomicsColdCacheSmallContext(t *testing.T) {
	cache := CacheEconomics{Available: true, CacheHit: false}
	compact, _ := evaluateCompactionEconomics(5000, 4096, 32768, cache)
	if compact {
		t.Fatal("cold cache but small context should reject the rewrite")
	}
}

func TestLatestCacheEconomicsUnavailableWithoutCacheMetadata(t *testing.T) {
	m := &SessionMetrics{}
	m.ObserveLLMCall(LLMCallObservation{RequestID: "r1", Model: "m", Usage: &types.Usage{PromptTokens: 100}})
	if e := m.LatestCacheEconomics(); e.Available {
		t.Fatal("absent cache metadata must report unavailable, never a zero cost")
	}
}

func TestPruneContextAtBoundaryNoCompactionWhenFitsAndGateRejects(t *testing.T) {
	dir := t.TempDir()
	promptManager := prompts.NewManager(filepath.Join(dir, "prompts"))
	if err := promptManager.EnsureDefaults(); err != nil {
		t.Fatal(err)
	}
	model := "model"
	messages := []types.Message{{Role: "system", Content: "system"}, {Role: "user", Content: "short goal"}}
	client := &scriptedLLM{}
	lctx := &LoopContext{
		Messages:         &messages,
		ModelID:          &model,
		MaxContextLength: 32768,
		CtxManager:       gobotContext.NewContextManager(20, 8192, nil, "", promptManager),
		LLMClient:        client,
		SessionDir:       filepath.Join(dir, "session"),
		Metrics:          warmMetrics(8000, true),
	}
	if err := PruneContextAtBoundary(context.Background(), lctx); err != nil {
		t.Fatalf("boundary prune must not error when history fits: %v", err)
	}
	if len(client.requests) != 0 {
		t.Fatalf("the gate must reject compaction without a summarizer call, got %d calls", len(client.requests))
	}
	if lctx.CompactionCount != 0 {
		t.Fatalf("no compaction expected, got %d", lctx.CompactionCount)
	}
}

func TestPruneContextAtBoundaryOverflowBypassesEconomics(t *testing.T) {
	dir := t.TempDir()
	promptManager := prompts.NewManager(filepath.Join(dir, "prompts"))
	if err := promptManager.EnsureDefaults(); err != nil {
		t.Fatal(err)
	}
	model := "model"
	messages := []types.Message{{Role: "system", Content: "system"}, {Role: "user", Content: strings.Repeat("goal ", 9000)}}
	client := &scriptedLLM{errors: []error{fmt.Errorf("summary unavailable")}}
	lctx := &LoopContext{
		Messages:         &messages,
		ModelID:          &model,
		MaxContextLength: 8192,
		CtxManager:       gobotContext.NewContextManager(20, 8192, nil, "", promptManager),
		LLMClient:        client,
		SessionDir:       filepath.Join(dir, "session"),
		Metrics:          warmMetrics(8000, true),
	}
	err := PruneContextAtBoundary(context.Background(), lctx)
	if err == nil || !strings.Contains(err.Error(), "original history retained") {
		t.Fatalf("overflow must attempt compaction as a hard override, got %v", err)
	}
	// Reaching the archive-before-rewrite step proves the overflow hard override
	// bypassed the economic gate (a warm cache would otherwise reject the trade).
	archives, err := filepath.Glob(filepath.Join(lctx.SessionDir, "history-archive-*.json"))
	if err != nil || len(archives) != 1 {
		t.Fatalf("window overflow must archive full history before rewriting, even with a warm cache: %v (err=%v)", archives, err)
	}
}

func TestPruneContextIfNecessaryRequestPrepDoesNotCompactWhenFits(t *testing.T) {
	dir := t.TempDir()
	promptManager := prompts.NewManager(filepath.Join(dir, "prompts"))
	if err := promptManager.EnsureDefaults(); err != nil {
		t.Fatal(err)
	}
	model := "model"
	messages := []types.Message{{Role: "system", Content: "system"}, {Role: "user", Content: "short goal"}}
	client := &scriptedLLM{}
	lctx := &LoopContext{
		Messages:         &messages,
		ModelID:          &model,
		MaxContextLength: 1024,
		CtxManager:       gobotContext.NewContextManager(20, 8192, nil, "", promptManager),
		LLMClient:        client,
		SessionDir:       filepath.Join(dir, "session"),
		Metrics:          &SessionMetrics{},
	}
	if err := PruneContextIfNecessary(context.Background(), lctx); err != nil {
		t.Fatalf("request-prep prune must not error when history fits: %v", err)
	}
	if len(client.requests) != 0 {
		t.Fatal("the request-preparation path must stay overflow-only and not compact when history fits")
	}
}

func TestSummarizeCompactionUsesMicroRouteWhenConfigured(t *testing.T) {
	dir := t.TempDir()
	promptManager := prompts.NewManager(filepath.Join(dir, "prompts"))
	if err := promptManager.EnsureDefaults(); err != nil {
		t.Fatal(err)
	}
	model := "main-model"
	client := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("files_modified:\n- src/app.go")}}
	lctx := &LoopContext{
		LLMClient:    client,
		ModelID:      &model,
		ModelsConfig: &config.ModelsConfig{Micro: &config.AuxEndpointConfig{Model: "micro-model"}},
		CtxManager:   gobotContext.NewContextManager(20, 8192, nil, "", promptManager),
		SessionDir:   filepath.Join(dir, "session"),
		SessionID:    "s1",
	}
	messages := []types.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "do the thing"}}
	if _, err := summarizeCompaction(context.Background(), lctx, 8192, messages, nil, 1024); err != nil {
		t.Fatal(err)
	}
	if len(client.requests) != 1 {
		t.Fatalf("expected one summarization call, got %d", len(client.requests))
	}
	req := client.requests[0]
	if req.Model != "micro-model" {
		t.Fatalf("micro route model=%q, want micro-model", req.Model)
	}
	last := req.Messages[len(req.Messages)-1]
	if last.Content != prompts.CompactorSingleShotPrompt() {
		t.Fatalf("micro path must use the extractive prompt, got %q", last.Content)
	}
}

func TestSummarizeCompactionKeepsMainModelNarrativeWhenUnconfigured(t *testing.T) {
	dir := t.TempDir()
	promptManager := prompts.NewManager(filepath.Join(dir, "prompts"))
	if err := promptManager.EnsureDefaults(); err != nil {
		t.Fatal(err)
	}
	model := "main-model"
	client := &scriptedLLM{responses: []*types.ChatResponse{scriptedResponse("a narrative summary")}}
	lctx := &LoopContext{
		LLMClient:    client,
		ModelID:      &model,
		ModelsConfig: &config.ModelsConfig{},
		CtxManager:   gobotContext.NewContextManager(20, 8192, nil, "", promptManager),
		SessionDir:   filepath.Join(dir, "session"),
		SessionID:    "s1",
	}
	messages := []types.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "do the thing"}}
	if _, err := summarizeCompaction(context.Background(), lctx, 8192, messages, nil, 1024); err != nil {
		t.Fatal(err)
	}
	req := client.requests[0]
	if req.Model != "main-model" {
		t.Fatalf("unconfigured compactor must use the main model, got %q", req.Model)
	}
	last := req.Messages[len(req.Messages)-1]
	if last.Content == prompts.CompactorSingleShotPrompt() {
		t.Fatal("unconfigured compactor must not use the extractive prompt")
	}
}
