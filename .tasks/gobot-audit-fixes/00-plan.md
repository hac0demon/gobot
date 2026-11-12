# Gobot audit + feature plan

Scope: `cmd/gobot`, `pkg/agent`, `pkg/tools`, plus four harness features.

## Baselines (measured in this session, do not trust these after edits)

| Check | Result |
| --- | --- |
| `go build ./cmd/gobot` | `EXIT=0` |
| `go test ./pkg/agent ./pkg/tools ./cmd/gobot` | `EXIT=0` — `ok gobot/pkg/agent`, `ok gobot/pkg/tools`, `ok gobot/cmd/gobot` |
| Size | 28,438 lines across the three folders |

The working tree already carries **unrelated uncommitted user changes** (`cmd/gobot/exec.go`, `main.go`, `model_selector.go`, `docs/terminal.md`, `pkg/agent/{hierarchical_loop,loop,plan_execute_loop,react_loop,utils,executor}.go`, plus new `plan_step_parsing_test.go`, `provider_models*.go`, `reasoning*.go`). Every line number below reflects that **working-tree state, not HEAD**. Re-verify before editing.

## Task groups

### A — `pkg/agent` duplication and correctness (audited + spot-verified)

**Status: complete 2026-11-10.** 02/03 landed earlier; 05, 04 and 01 landed this session (03's leftover inline timeout in `react_loop.go` was removed as part of 01/05). Verified: `go build ./cmd/gobot`, `go test ./...` green, `go test -race ./pkg/agent` clean. Task 04's per-tool `IsDangerous` truth still depends on task 10; PLAN mode fails closed in the meantime.

| Task | Title |
| --- | --- |
| [01](01-shared-loop-executor.md) | Extract the shared model-call + tool-batch executor |
| [02](02-tool-args-repair.md) | Make `RepairToolCallArguments` real or delete it |
| [03](03-escalation-single-path.md) | One escalation path with timeout + nil guard |
| [04](04-approval-flow.md) | Approval-flow correctness (locks, edit-tool list, ACP gate) |
| [05](05-loop-correctness.md) | Loop correctness and headless-output contract |

### B — `cmd/gobot` duplication and correctness

| Task | Title |
| --- | --- |
| [09a](09a-cmdgobot-terminal.md) | Terminal/interactive layer — sole-writer violation, UTF-8 splitting, paste/Ctrl-D semantics, unbounded reads |
| [09b](09b-cmdgobot-session-exec.md) | Session/exec/commands layer — headless exit codes not gated on task state, fork tool deregistration |

The first `cmd/gobot` audit **failed** (40 files exceeded the agent turn budget). It was split into two narrower agents with explicit turn limits; both landed, but each recorded **coverage gaps** — re-audit the listed ranges before acting.

### C — `pkg/tools` duplication and correctness

| Task | Title |
| --- | --- |
| [10](10-pkg-tools-collapse.md) | Collapse the duplicated edit/parse stack; fix failure-as-success and containment |

### D — Harness features

| Task | Title | Verdict |
| --- | --- | --- |
| [06](06-observation-pack.md) | ObservationPack: pass-by-reference + excerpts | **partially implemented** — archive + paging exist; two-round grace, head+tail excerpt, short handle, and per-tool scoping are missing |
| [07](07-action-fusion.md) | Action Fusion | **absent** — nothing injects a follow-up call; model-emitted batches already cover the batched case |
| [08](08-evidence-reducer.md) | Evidence-Preserving Reducer | **absent** — aux-model reduction and quote verification missing; size archiving exists at 6000 B for all tools, not 4 KiB for logs |
| [11](11-online-context-compact.md) | Online Context Compact | **absent** — step-boundary trigger and cache economics missing; window-pressure trigger already implemented |

### E — Micro-model harness (added from `tool.txt`)

| Task | Title | Verdict |
| --- | --- | --- |
| [12](12-micro-model-harness.md) | Micro-model config + slot routing + single-shot prompts | **foundation** — server slot caches + YaRN 256K **done this session**; GoBot `Micro`/`safety`/`compactor` roles, `X-Gobot-Slot`, zero-tool prompts still to add |
| [13](13-micro-safety-bouncer.md) | Micro-model safety bouncer (auto-confirm) | **absent** — advisory YES/NO before the human prompt; extends 04, needs 10 |

Tasks 08 and 11 gained **micro-model slot addenda** (reducer slot / compactor slot) — read them after 12. The micro model is Gemma-4-2B (`broadcom/gemma-4-e2b` / `broadcom/gemma-4-2b`) and may live on a **separate host/port** from the main model via the existing `AuxEndpointConfig` shape.

## Ordering

1. **02, 03, 05 first** — pure correctness, no structural churn, lowest risk.
2. **10** — containment/symlink gaps and failure-as-success are security-relevant; land early.
3. **04** — security/authorization; needs per-tool `IsDangerous` truth from 10, plus new `-race` tests.
4. **01** — largest refactor (~115 duplicated lines); only after 02/03/05 land, because it moves the code those tasks fix.
5. **06** — independent of A; touches `executor.go` truncation + `artifacts.go`.
6. **09b** — the headless exit-code gate is a contract violation, so it outranks 09a.
7. **09a** — terminal/interactive correctness.
8. **08** after 06 (needs head/tail excerpt + stable handle). Its **aux-route plumbing is already done** — see *Implemented* below.
9. **07** after 01 and 06 (needs one substitution point and separate artifacts per sub-action).
10. **11 last** — land the economic gate **before** the boundary trigger, or the new trigger will destroy cache for no benefit.

## Implemented (this session, verified)

**Auxiliary model route** — the config plumbing task 08 needs, so a reducer or router can live on a different host/port and fall back to the main model when absent.

| File | Change |
| --- | --- |
| `pkg/config/models.go` | `AuxEndpointConfig` (endpoint / model / context_length, `APIKey` tagged `json:"-"`), `AuxRole` + `EnvAPIKey()`, `IsConfigured()`, new optional `ModelsConfig.Reducer` and `.Router`, `normalizeAuxEndpoint()` validation wired into `LoadModelsConfig` |
| `pkg/agent/aux_route.go` | `AuxRoute` + `ResolveAuxRoute()` — three fallback shapes, dedicated client for separate endpoints, rejects unsafe endpoints |
| `cmd/gobot/router.go` | classifier now resolves its route instead of hardcoding the main client; `routerTimeout` / `routerTimeoutSec` constants; fails open to `RouteDefault` on unusable config |
| `pkg/config/models_aux_test.go`, `pkg/agent/aux_route_test.go` | shape, rejection, env-credential, non-serialization, role-selection and endpoint tests |

Three accepted block shapes:

```jsonc
// absent entirely  -> use the main model
// model only       -> main endpoint, different model (the shape that matters on
//                     a single-model provider, which has no cheaper tier)
// endpoint + model -> separate host/port, requires positive context_length
```

Credentials come only from `GOBOT_REDUCER_API_KEY` / `GOBOT_ROUTER_API_KEY`, mirroring Fusion, so a token can never be serialized into `models.json`. Partial blocks are an error rather than a silent fallback.

Verification after this change: `go build ./...` clean, `go test ./...` → `EXIT=0`, 10 packages `ok`, no `FAIL`. `go install ./cmd/gobot` installed to `/Users/sivashkevich/go/bin/darwin_amd64/gobot`; `-h` exits 0. `go env GOARCH` is `amd64` on this aarch64 host, so the installed binary is amd64.

`~/.gobot/models.json` was **not** modified — it currently has no `reducer`/`router` block, which means "use the main model", the intended default.

**Micro-model server capability** — applied from `tool.txt` to `server/` this session (verified: `py_compile` clean, `test_runtime.py` 20/20 incl. 6 new `SlotPrefixCache` cases; endpoint tests skip as FastAPI/Pydantic unavailable). `runtime.py` adds `SlotPrefixCache`; `dflash_server.py` registers Gemma 4 2B with **YaRN 256K** (`max_context_size` 262144, factor 4.0), adds per-slot persistent KV caches keyed by `X-Gobot-Slot`/`slot_id`, and threads `slot_id` through all three dialects. This is the server half of task 12; the GoBot half (roles, slot header, single-shot prompts) is still to build.

### Feature-task dependency graph

```
06 ──┬──> 08
     └──> 07 ── (also needs 01)
01 ─────────────> 07
01 ─────────────> 11   (gate before trigger)
10 ─────────────> 04   (per-tool IsDangerous)
12 ─────────────> 08   (micro reducer slot)
12 ─────────────> 11   (micro compactor slot)
12 ── 10 ───────> 13   (micro safety bouncer; advisory only)
```

## Global rules for every task

- Re-verify each cited line number against the working tree before editing.
- Keep each task independently compilable; run `go build ./cmd/gobot` after each.
- Run the narrowest relevant suite, then `go test ./pkg/agent ./pkg/tools ./cmd/gobot`.
- Never use `git restore` / `git reset` / `git clean` to recover — inspect the diff and repair only your own edits.
- Do not stage or revert files outside the task.

## Cross-cutting invariants that constrain all work

- `types.Message` is canonical history; assistant `tool_calls`, matching `tool_call_id` results and `reasoning_content` stay in their own fields.
- Only a complete, valid, explicit protocol block may become a tool call. Streaming deltas are display-only.
- Headless `gobot exec --output json|stream-json` must keep stdout machine-readable; diagnostics go to stderr.
- Prompt-cache / usage / timing fields are real provider metadata **only when supplied**; missing means unavailable, not zero.
- `/context` and attachment counts are heuristic estimates and must stay labelled as such.
- Before compaction, preserve the full prior history in the session archive.
- On the user's provider (`localhost:11434`) only one model is served, so escalation must go through `reasoning_effort`, never model switching.
- **Update (this session):** the engine on `localhost:11434` is `kapitsa`, not ollama, and it now serves **multiple** models — `qwen3.8-flash-next:64gb` (active), the Gemma 4 2B micro models, and several Nemotron models. The single-model caveat still governs the *main-tier* escalation path (keep using `reasoning_effort` there), but a **micro route may select a distinct model/host/port** via `AuxEndpointConfig`. Verified: OpenAI `/v1`, Anthropic `/v1/messages`, and Ollama `/api/tags` all respond on 11434; LM Studio native `/api/v1/models` is empty. `qwen3.8-flash-next:64gb` resolves to `Qwen38ModelProfile` → `QwenAdapter` (no code change needed).
