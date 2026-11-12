package agent

import (
	"context"
	"fmt"
	"time"

	"gobot/pkg/config"
	"gobot/pkg/prompts"
	"gobot/pkg/types"
)

const (
	// compactorTimeoutSec / compactorTimeout bound the auxiliary compaction call.
	compactorTimeoutSec = 60
	compactorTimeout    = 60 * time.Second
	// compactWorthwhilePercent is the fraction of the window the current prompt
	// must reach before a cold-cache proactive compaction pays for its own prefix
	// rewrite. Below it, rewriting the (already-fitting) context is not worth the
	// cost, so the gate rejects the trade.
	compactWorthwhilePercent = 50
)

// evaluateCompactionEconomics decides whether to compact at a step/subtask
// boundary from the joined per-request cache data. Window overflow is a hard
// override that bypasses the economics. When the context already fits:
//   - unavailable cache metadata never invents a cost and never triggers
//     compaction on its own;
//   - a warm cache being reused is protected — compaction would destroy the
//     prefix reuse for uncertain benefit;
//   - only a cold cache with a large enough prompt justifies rewriting.
//
// Every decision under window pressure is labelled as an estimate, because the
// token counts feeding it are chars/3.5 estimates, not measured provider usage.
func evaluateCompactionEconomics(promptTokens, outputReserve, maxWindow int, cache CacheEconomics) (bool, string) {
	if promptTokens+outputReserve > maxWindow {
		return true, "window overflow — hard override"
	}
	if !cache.Available {
		return false, "prompt-cache metadata unavailable; no compaction without window pressure (estimate)"
	}
	if cache.CacheHit && cache.CachedTokens > 0 {
		return false, fmt.Sprintf("warm prompt cache reused %d cached tokens; compaction would destroy prefix reuse (estimate)", cache.CachedTokens)
	}
	if promptTokens*100 >= compactWorthwhilePercent*maxWindow {
		return true, fmt.Sprintf("cold cache and %d prompt tokens at or above %d%% of the window; compaction reduces future prompt cost (estimate)", promptTokens, compactWorthwhilePercent)
	}
	return false, fmt.Sprintf("cold cache but %d prompt tokens below the %d%% compaction threshold; rewriting not worthwhile (estimate)", promptTokens, compactWorthwhilePercent)
}

// summarizeCompaction runs the summarization, routing it through the micro
// compactor slot when one is configured (task 12) and otherwise keeping the
// main-model narrative summary exactly as before. The economic gate owns whether
// to compact; this only changes who summarizes and in what shape. A broken
// compactor route falls back to the main model rather than failing compaction,
// because compaction is core infrastructure and the micro slot is an optimization.
func summarizeCompaction(ctx context.Context, lctx *LoopContext, maxWindow int, messages []types.Message, toolsDef interface{}, outputReserve int) ([]types.Message, error) {
	identity := types.RequestIdentity{SessionID: loopSessionID(lctx), UserID: lctx.UserID}
	route, err := ResolveAuxRoute(lctx.ModelsConfig, config.AuxCompactor, lctx.LLMClient, *lctx.ModelID, lctx.HTTPClient, compactorTimeoutSec)
	if err != nil {
		lctx.uiPrintf("🧹 compactor route unavailable (%v); summarizing on the main model", err)
		return lctx.CtxManager.Summarize(ctx, lctx.LLMClient, *lctx.ModelID, maxWindow, messages, toolsDef, outputReserve, identity)
	}
	if route.Slot == "" || route.Client == nil {
		// Nothing configured: main-model narrative summary, unchanged.
		return lctx.CtxManager.Summarize(ctx, lctx.LLMClient, *lctx.ModelID, maxWindow, messages, toolsDef, outputReserve, identity)
	}
	callCtx, cancel := context.WithTimeout(ctx, compactorTimeout)
	defer cancel()
	return lctx.CtxManager.SummarizeExtractive(callCtx, route.Client, route.ModelID, maxWindow, messages, toolsDef, outputReserve, prompts.CompactorSingleShotPrompt(), identity)
}
