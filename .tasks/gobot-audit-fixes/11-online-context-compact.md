# Task 11 — Online Context Compact (economic gate + step boundary)

**Type:** new feature
**Depends on:** task 01 (shared loop executor) — the step boundary must exist in one place first.

## Verdict (audited)

| Sub-part | State |
| --- | --- |
| Trigger at plan-step / subtask completion | **absent** — compaction is never evaluated at a boundary |
| Cache-rewrite economic check | **absent** — no cache cost, pricing, or rewrite-penalty concept exists anywhere |
| Window-pressure fallback | **implemented** — and currently the *only* trigger |

## What exists today

Single entry point `PruneContextIfNecessary` — `pkg/agent/utils.go:1043`.

- Gate: estimated prompt tokens + output reserve; **if they fit the window it returns nil** (`utils.go:1062-1065`). Window defaults to 32768 when unset (`:1050-1053`); reserve is `min(4096, window/3)` (`:1058`).
- On overflow: archives full history first (`:1072` → `ArchiveSessionHistory` `:850`), calls the model-backed summarizer (`:1076` → `ContextManager.Summarize`, `pkg/context/manager.go:60-76` → `GenerateProtocol`/`compactedHistory`, `pkg/context/protocol.go:95-102`, `:170`, `compactOversizedGroup` `:325`), re-checks the fit and **keeps the original history on failure** (`:1077-1085`), then swaps history and bumps `CompactionCount` (`:1086-1087`).
- **All callers are request-preparation paths, never boundaries**: `plan_execute_loop.go:48` (loop start), `plan_execute_loop.go:274` (per round inside `executeStep`), `react_loop.go:101`.
- **Step completion does nothing context-related**: `plan_execute_loop.go:126-135` (`SetStep` → `TaskCompleted`, `i++`, `continue`); `hierarchical_loop.go:143-149` (worker at `:117` inherits compaction only via `react_loop.go:101`).
- No manual `/compact`. `/tools compact` (`cmd/gobot/inspect_commands.go:364`) is a tool-schema profile, unrelated. `ContextManager.ShouldTrim`'s 70%-of-max heuristic (`pkg/context/manager.go:50-58`) is **not** on the loop compaction path.

## Cache metadata: parsed, displayed, never used to decide

- Fields exist: `ChatResponse.PromptCache` (`pkg/types/types.go:103`), `PromptCache{CachedTokens,CacheHit}` (`:131-133`), `Usage.PromptTokensDetails.CachedTokens` (`:116`), `Timings.CacheN/CacheReuse` (`:123-124`).
- Parsed from stream chunks (`utils.go:525`, `:584-585`), captured per call (`llm_observer.go:81-83`), aggregated session-wide (`:140-150` → `PromptCacheHitCount`, `PromptCacheTokens`, `PromptCacheStatusAvailable`). **Absent metadata sets status unavailable rather than zero.**
- **Only consumer is display/JSON telemetry**: `cmd/gobot/inspect_commands.go:272`. No `cache_write`/`cache_creation`/pricing fields exist anywhere. `CompactionCount` is write-only — its sole reference is the increment at `utils.go:1087`.
- No code compares tokens-saved against re-sent-prefix cost.

## Missing inputs the economic gate needs

1. Per-request cache read/write counts **keyed to request identity** — observations are session-aggregate only (`llm_observer.go:140-150`); `RequestIdentity` exists (`utils.go:1076`) but is not joined to cache data.
2. Cache-write / cache-creation counts or pricing — none exist.
3. Prefix length / first-divergence offset, so rewrite cost is computable.
4. A persisted cache identity per session.
5. Note `EstimateMessageTokens` is a **chars/3.5 heuristic** (`pkg/agent/context_inspection.go:21`, `Estimated:true`) — it must stay labelled as an estimate.

## What to do

1. **Join cache data to request identity** so rewrite cost is computable per request rather than session-aggregate.
2. **Add the economic gate** inside `PruneContextIfNecessary` just before the archive/summarize block (`utils.go:1062-1066`) so both callers inherit it. **Window overflow must remain a hard override that bypasses the economics.**
3. **Add the boundary trigger** at `plan_execute_loop.go:126-135` (after the completed-step persist, before `i++`) and `hierarchical_loop.go:143-149`.
4. When cache metadata is unavailable, the gate must **not** invent a cost — fall back to boundary-triggered compaction only under window pressure, and label the decision as an estimate.

## Key points

- Keep estimates labelled as estimates; treat missing cache fields as **unavailable, never zero**.
- Archive full history before any rewrite.
- Keep tool-call/result groups paired; preserve system/developer text and the latest goal.
- Error and keep the original history if a safe compacted view cannot fit.
- Propagate cancellation.
- **There is currently no gratuitous cache destruction** — compaction already only runs under pressure (`utils.go:1063-1064`). The risk in this task is *introducing* it by adding a boundary trigger without the gate. Land the gate **before** the trigger.
- `docs/harness-improvements.md:129` already acknowledges that tool-profile changes break prefix reuse but applies no economic gate.

## Done When

- [ ] Compaction is evaluated at plan-step and subtask completion.
- [ ] The economic check is computed from joined per-request cache data, with window overflow as a hard override.
- [ ] Missing cache metadata yields "unavailable", never zero, and never triggers compaction on its own.
- [ ] Full history is archived before every rewrite; original history retained when compaction fails.
- [ ] A test asserts no compaction occurs when history fits and the gate rejects the trade.
- [ ] `go build ./cmd/gobot` clean; `go test ./pkg/agent ./pkg/context` green.

## Micro-model compactor slot (extends task 12)

The summarizer in `pkg/context/protocol.go` currently uses the **caller's own `modelID`** (the main model). Route compaction through the micro model via task 12 instead:

- Resolve with `ResolveAuxRoute(cfg, config.AuxCompactor, ...)`; fall back to `micro`, then to the main model when neither is configured.
- Tag with slot `compactor` (`X-Gobot-Slot: compactor`) so the summarizer prompt stays prefilled — a persistent "rolling scribe" slot beats cold compaction, which re-prefills the whole transcript each time the KV cache resets.
- Use the **extractive single-shot prompt** from task 12: a YAML list of `files_modified`, `current_objective`, `errors_encountered`. Do **not** ask for a narrative summary — small models drop exact class/file names (e.g. `AnsSecurityIntentTestConfiguration`), which is the failure this shape prevents.
- The economic gate still owns *whether* to compact; the micro slot only changes *who* summarizes. Window overflow remains a hard override; missing cache metadata stays "unavailable, never zero".
- Preserve the invariants: archive full history before any rewrite, keep tool groups paired, keep system/developer text and the latest goal, error and keep original history if the compacted view cannot fit.
- Absent micro route → summarize on the main model as today; the slot is an optimization, not a requirement.
