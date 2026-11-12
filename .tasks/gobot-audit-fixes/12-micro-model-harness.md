# Task 12 — Micro-model harness (config, slots, single-shot prompts)

**Type:** new feature (foundation for 08, 11, 13 and routing)
**Depends on:** the auxiliary-route plumbing already landed (see `00-plan.md` → *Implemented*); server-side slot caches + YaRN 256K for Gemma 4 2B (done this session in `server/runtime.py` / `server/dflash_server.py`).

## Why

Four cheap, high-frequency jobs (log reduction, safety auto-confirm, context compaction, routing probe) should run on a **micro model** (Gemma-4-2B: `broadcom/gemma-4-e2b` / `broadcom/gemma-4-2b`) instead of the 26B/31B main model. Two constraints drive the design:

1. **Small models collapse under big system prompts.** Do not reuse the `Oss20bAdapter`/`GemmaAdapter` tool-schema prompts for them. Each job gets a **single-shot, zero-tool** prompt.
2. **One shared slot thrashes the KV cache.** Router/safety/reducer/compactor share no common prefix, so a single cache rebuilds four times per turn. The server now keeps **per-slot persistent caches** keyed by `X-Gobot-Slot` / `slot_id`; GoBot must tag each aux request with its role slot.

## Server side — DONE (this session, verified)

Applied from `tool.txt`; do **not** redo it. Verified: `python3 -m py_compile` clean, `server/tests/test_runtime.py` 20/20 (6 new `SlotPrefixCache` cases).

- `runtime.py` — `SlotCacheEntry` + `SlotPrefixCache` (slot-scoped KV, common-prefix truncation, per-slot `clear`/`invalidate`).
- `dflash_server.py` — registered `broadcom/gemma-4-e2b` + alias `broadcom/gemma-4-2b` with `max_context_size: 262144` and **YaRN** `rope_scaling` (factor 4.0 over native 65536); `DynamicMLXModelManager` owns `self.slot_cache`, clears it on evict/unload; `prepare_prefix_cache(..., slot_id=)` slot branch; `save_prefix_cache` slot branch; `get_model_bundle` injects YaRN into `config_obj` before load and propagates RoPE attrs after hydration; `extract_slot_id()` reads `slot_id`/`slot` payload, Anthropic `metadata`, Ollama `options`, or the `X-Gobot-Slot` header; `slot_id`/`slot` added to all three request schemas; `slot_id` threaded through the worker and surfaced in `prompt_cache` metrics.

## GoBot side — what to add

### 1. `MicroLocalModel` config + new roles (`pkg/config/models.go`)
- Add roles to `AuxRole`: `AuxSafety AuxRole = "safety"`, `AuxCompactor AuxRole = "compactor"` (reducer/router already exist). `EnvAPIKey()` already yields `GOBOT_SAFETY_API_KEY` / `GOBOT_COMPACTOR_API_KEY` for free.
- Add a dedicated micro-model block to `ModelsConfig`: `Micro *AuxEndpointConfig` (json `"micro"`), so one endpoint/model can back all four slots and stay **on a separate host/port** from the main model. Per-role overrides (`reducer`/`router`/`safety`/`compactor`) remain for a role that needs its own endpoint; `Micro` is the shared default.
- Map the new roles in `auxBlock(cfg, role)` (`pkg/agent/aux_route.go`): a role with no dedicated block falls back to `cfg.Micro`; if neither exists, `ResolveAuxRoute` keeps the current "use the main model" behavior.
- `normalizeAuxEndpoint()` validation must cover `Micro` and the new roles (endpoint requires positive `context_length`).

### 2. Slot routing (`pkg/agent/aux_route.go`, `pkg/agent/utils.go`)
- Add `Slot string` to `AuxRoute` and set it from the `role` (slot id == role name: `router`/`safety`/`reducer`/`compactor`).
- Tag the request so the server keeps the role's cache warm: either set `X-Gobot-Slot: <slot>` in `DefaultLLMClient.authorizeRequest`/request build, or send `"slot_id": <slot>` in the payload body (both dialects accept it). Prefer the header so it works across OpenAI/Anthropic/Ollama shapes without touching payload structs.
- Only send a slot when the route is a separate aux endpoint (`SeparateRoute` true) or the model-only micro route; never tag main-model traffic.

### 3. Single-shot prompts (`pkg/prompts/`)
- Add embedded, **zero-tool** single-shot prompt templates, one per role, loaded independently of the session/project prompt:
  - **reducer** — "Extract only the lines containing the compilation error or stack trace. Do not explain." (verbatim lines only).
  - **safety** — "Given the user's task and this tool call, answer YES if it is destructive or deviates from the task, else NO." (one word).
  - **compactor** — extractive YAML list: `files_modified`, `current_objective`, `errors_encountered`; no narrative prose (small models drop exact class/file names in narrative summaries).
  - **router** — "Does this require codebase search or deep planning, or is it a simple edit of an already-open file?" (short route label).
- These prompts carry **no tool schemas**; temperature 0, small `max_tokens`, short timeout (mirror `routerTimeout` in `cmd/gobot/router.go`).

### 4. `models.json` — separate host/port example
```jsonc
{
  "micro": {
    "endpoint": "http://localhost:11434/v1",
    "model": "broadcom/gemma-4-e2b",
    "context_length": 262144
  }
}
```
Credentials stay out of the file (`GOBOT_SAFETY_API_KEY`, `GOBOT_COMPACTOR_API_KEY`, `GOBOT_MICRO_API_KEY`). Absent `micro` → every role falls back to the main model (current default). The micro endpoint may be a **different host/port** than the main model — that is the point.

## Constraints
- Never send tool schemas to the micro model; a schema-laden prompt is the failure mode this task exists to avoid.
- Missing cache/slot metadata is **unavailable, not zero**; a slot miss is normal and just means a cold prefill.
- Keep aux traffic off the main client's timeout mutations (existing `ResolveAuxRoute` dedicated-client rule).
- Micro output is advisory: safety YES/NO and router labels gate but never authorize; the security guard stays authoritative.

## Done When
- [ ] `AuxRole` has `safety` + `compactor`; `ModelsConfig.Micro` exists; `auxBlock` falls back to `Micro`; validation covers them; tests in `models_aux_test.go` / `aux_route_test.go`.
- [ ] `AuxRoute` carries a `Slot`, and the aux client sends `X-Gobot-Slot` (or `slot_id`) for aux-only requests.
- [ ] Four embedded zero-tool single-shot prompts exist and are used by their roles.
- [ ] `models.json` example documents the separate host/port; `~/.gobot/models.json` left unmodified.
- [ ] `go build ./cmd/gobot` clean; `go test ./pkg/config ./pkg/agent ./pkg/prompts` green.
