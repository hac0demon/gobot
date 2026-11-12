# Task 08 — Evidence-Preserving Reducer

**Type:** new feature
**Depends on:** task 06 (head/tail excerpt + stable handle), task 01 (single substitution point).

## Verdict (audited)

| Sub-part | State |
| --- | --- |
| Auxiliary-model reduction of **archived** logs | **absent** — no code path sends an archived artifact to a model |
| >4 KiB build/test-log targeting | **partially** — size-based archiving exists at **6000 bytes for every tool**, not 4 KiB, and **no build/test classification exists anywhere** |
| Deterministic quotation verification | **absent** — nothing confirms extracted text is a verbatim substring of the archived source |

## What exists that is adjacent

- **Archive on overflow**: `executor.go:126-147` → `ArtifactStore.Save` (`:143`); head-only preview via `formatArtifactPreview` (`:161`) / `boundedUTF8Preview`; `storeErr` degrades to inline truncation.
- **Artifact store**: `artifacts.go:18-26` metadata (`ID`/`Path`/`ToolName`/`Status`/`SizeBytes`/`CreatedAt` — **no checksum**), `Save` `:43` (ID carries a per-save nonce, `:51-53`), `Open` `:95`. `Open` has only two non-test callers (`cmd/gobot/terminal_last.go:29`); paging tools use their own `openArtifact` (`pkg/tools/artifact_tools.go:188`).
- **Paging is model-driven, never a gate**: `artifact_tools.go:38` read, `:101` search — deterministic byte-offset substring location (`strings.Index` `:155`, absolute offsets `:169`).
- **The only model-backed reducer is history compaction**, and it reads **truncated previews, never artifacts**: `pkg/context/protocol.go:22-103` summarizer takes `selectHistoryForSummary(messages…)` (`:107`), uses the **caller's own `modelID`** (`:67`), and accepts the summary on non-empty / no-tool-calls checks only (`:78-84`). Called from `utils.go:1076` with `*lctx.ModelID` after `ArchiveSessionHistory` (`:1073`).
- **Auxiliary-call precedent exists but is unreachable**: `cmd/gobot/router.go:49-103` uses a separate `RoutingModel` id, temperature 0, 15s timeout, fail-open fallback — but it lives in `package main`, so `pkg/agent` cannot reuse it.
- **Unverified model-supplied evidence already ships**: `report_task_status` `Evidence` is accepted as-is (`executor.go:104-110`).
- **Nothing records receipt→artifact derivation**: `outcome.Artifact` (`tool_outcome.go:17`) is consumed only inside `executor.go:143-147`; no loop, persist, or event consumer.

## Feasibility constraint — verify before designing

On the tested endpoint **all tiers collapse to one model**: `provider_models.go:284-285` blanks `RoutingModel` for single-model providers (test at `provider_models_test.go:128`). The only lever is `reasoning_effort:"low"` (`config/model_profiles.go:38-39`; `config/request_defaults.go:35-39` fills effort only when empty; `reasoning.go:241-254` likewise) — **that saves reasoning tokens, not model cost.**

> **The reducer must fall back to the head/tail preview when no cheaper route exists.** Do not pay a second full-price model call to save nothing.

## Available today — auxiliary route (implemented this session)

`ResolveAuxRoute(cfg, config.AuxReducer, mainClient, mainModelID, httpClient, timeoutSec)` in `pkg/agent/aux_route.go` already gives the reducer its resolved client + model id, so **do not re-implement route selection**. It returns `AuxRoute{Client, ModelID, ContextLength, SeparateRoute}` with these guarantees:

- **No `reducer` block configured** → `Client` and `ModelID` are the caller's own main route and `SeparateRoute` is false. Use that flag to skip the model call entirely and keep the preview.
- **`model` only** → main endpoint, different model id, `SeparateRoute` still false (endpoint shared, so there is no transport saving).
- **`endpoint` + `model` + `context_length`** → a dedicated client on a different host/port with its own bearer token, `SeparateRoute` true.
- Unusable configuration returns an **error and a zeroed route** — never a silent degrade to the main model.

Config lives in `~/.gobot/models.json` under `"reducer"`; the bearer token comes only from `GOBOT_REDUCER_API_KEY` and is never serialized. `ContextLength` is non-zero **only** for a separate endpoint, so it is a usable signal for whether the reducer can even hold the log.

## Seams

| Piece | Location |
| --- | --- |
| Auxiliary reduction | `executor.go:145` — after successful `Save`, **before** `formatArtifactPreview` (`:147`), calling `ResolveAuxRoute` with `lctx.ModelsConfig` and falling back to `lctx.LLMClient`/`lctx.ModelID` (`loop.go:19-20`, `:30-31`); carry the result as a new `ToolOutcome` field (`tool_outcome.go:14-23`) |
| Loop-side substitution | must happen **before** the tool-message append: `react_loop.go:256` (`toolResult := outcome.Text`) → `:284-289`; equivalents `plan_execute_loop.go:341`, `cmd/gobot/fusion_acp_loop.go:208` |
| Log targeting | threshold constant `executor.go:14`; classifier at `executor.go:126` on tool name + `rawArgs` (precedent `isPotentialFileEdit` `:150`); command patterns already listed at `pkg/tools/terminal_tools.go:49` (timeout-only today) |
| Verifier | call it in `executor.go` where the receipt is minted, re-reading bytes via `ArtifactStore.Open` (`artifacts.go:95`) or the offset matcher (`artifact_tools.go:155-169`); persist derivation in `ArtifactMetadata` (`artifacts.go:18`) or `ToolOutcome` |

## What to do

1. **Classify build/test output** (tool name + command pattern) and set a separate 4 KiB threshold for it, distinct from the general cap.
2. **Reduce from the archived bytes**, not the truncated preview — read via `ArtifactStore.Open`.
3. **Mint a diagnostic receipt** with an auxiliary route; if no cheaper route exists, skip the model call and keep the preview.
4. **Add the deterministic verifier**: every retained quotation must be a verbatim substring of the exact saved artifact path. Because artifact IDs carry a per-save nonce, **re-check the saved path, never re-derive an ID.**
5. **Persist the derivation** so a receipt can be re-checked later and so forks preserve it.
6. **Degrade, never drop**: verification failure falls back to the existing head/tail preview.

## Key points

- Keep the full output recoverable; verification failure must never delete data.
- Preserve `role:"tool"` + `ToolCallID` pairing; never turn a receipt into a user message.
- Archive before compaction (`utils.go:1073`); pass the caller's ctx.
- Headless stdout stays machine-readable — diagnostics to stderr.
- Usage/cache fields remain provider-supplied-only.
- Do not bypass the security guard or registry.
- A receipt is **not** task-completion evidence; only the loop may complete a task.

## Done When

- [ ] A >4 KiB build/test log is reduced from archived bytes, not from a truncated preview.
- [ ] A test asserts a fabricated quotation that is absent from the artifact **fails verification** and degrades to the preview.
- [ ] A test asserts every retained quotation is verified against the exact saved path.
- [ ] With no cheaper route available, no extra model call is made.
- [ ] Receipt→artifact derivation is persisted and survives a session fork.
- [ ] `go build ./cmd/gobot` clean; `go test ./pkg/agent ./pkg/tools` green.

## Micro-model reducer slot (extends task 12)

The micro model (Gemma-4-2B) is the intended reducer route, not just "a cheaper model". Wire it through task 12 rather than inventing a new path:

- Resolve the route with `ResolveAuxRoute(cfg, config.AuxReducer, ...)`; when only `micro` is configured, `auxBlock` falls back to it, so a single micro endpoint backs the reducer. `SeparateRoute` true means the reducer lives on its own host/port and can hold the whole log (`ContextLength` up to 262144 via the server's YaRN window).
- Tag the call with slot `reducer` (`X-Gobot-Slot: reducer` / `slot_id`) so the server keeps the extraction-grammar prompt prefilled at a high cache-hit rate — the whole transcript is not re-prefilled per log.
- Use the **zero-tool single-shot reducer prompt** from task 12 ("extract only the error/stack-trace lines, do not explain"); never attach tool schemas to the micro model.
- The deterministic verifier is the point of using a 2B: only verbatim substring lines that exist in the archived artifact are kept; fabricated output degrades to the head/tail preview.
- Absent micro route → keep the preview, make **no** model call (existing `SeparateRoute=false` rule).
