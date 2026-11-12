# Task 03 — One escalation path with timeout + nil guard

**Type:** correctness
**Priority:** first (with 02, 05) — small, self-contained

## Problem (verified this session)

Escalation is implemented **three times**, and the copies behave differently.

The canonical helper switches models but **never raises the HTTP timeout**:

```go
// pkg/agent/reasoning.go:209-221
func escalateTierOrThinking(lctx *LoopContext, reason string) bool {
    ...
        fmt.Printf("⚡ %s. Escalating to [%s].\n", reason, lctx.ModelsConfig.ComplexLocalModel)
        SwitchModel(lctx, lctx.ModelsConfig.ComplexLocalModel)
        return true
    ...
    return escalateThinking(lctx, reason)
}
```

The two inline copies **do** set a 1200s timeout — and one of them does it without a nil check:

```go
// pkg/agent/react_loop.go:336-338  — guarded
if lctx.HTTPClient != nil {
    lctx.HTTPClient.Timeout = 1200 * time.Second
}
```

```go
// pkg/agent/hierarchical_loop.go:71  — UNGUARDED
lctx.HTTPClient.Timeout = 1200 * time.Second
```

Consequences:
1. **Timeout divergence** — planner/replan escalations run the large model on the default timeout and can time out mid-generation.
2. **Nil-pointer crash** — `hierarchical_loop.go:71` dereferences `lctx.HTTPClient` unconditionally, while the ReAct copy nil-checks the same field. Crashes when the loop is driven by `LLMClient` only (tests, Fusion workers).
3. Three copies drift; a fix applied to one does not reach the others.

## What to do

1. Move the timeout into `escalateTierOrThinking` (`reasoning.go:209`), behind a nil check.
2. Delete the inline copies in `react_loop.go:333-345` and `hierarchical_loop.go:67-75`; route both through the helper.
3. Make the helper nil-safe on `lctx`, `lctx.ModelID`, `lctx.HTTPClient` — it already guards `lctx` and `lctx.ModelID`; extend the same discipline to `HTTPClient`.
4. Do not hardcode `1200 * time.Second` in three places — make it a named constant or a field on the context.

## Files/Areas

- `pkg/agent/reasoning.go` — `escalateTierOrThinking` (:209), `escalateThinking` (:226)
- `pkg/agent/react_loop.go` — `escalateAfterFailure` (:329-350)
- `pkg/agent/hierarchical_loop.go` — escalation block (:65-77)
- `pkg/agent/plan_execute_loop.go` — replan escalation sites
- Tests: `pkg/agent/reasoning_test.go`, `pkg/agent/fusion_test.go`

## Key points

- **On the user's provider this path must never switch models.** `localhost:11434` serves exactly one model (`Qwen3.8-Flash`, `reasoning_effort` low/medium/xhigh); `provider_models.go` collapses all tiers onto it, so escalation must go through `escalateThinking`. A regression here would request a model the endpoint does not have.
- Keep reasoning separate from user-visible content; the `fmt.Printf` notices must move to the emitter when `lctx.Emitter != nil` (coordinate with task 05).
- Do not widen the change to `ShouldEscalateTier` (`utils.go:1118`) beyond deleting it if it is confirmed dead — the audit reports it superseded by the hierarchical fast probe.

## Done When

Completed 2026-11-10; verified with `go test ./pkg/agent ./cmd/gobot` and `go test -race ./pkg/agent`.

- [x] Exactly one escalation implementation remains; no inline timeout assignment outside it.
- [x] A test drives the hierarchical loop with `HTTPClient == nil` and an `LLMClient` set, and asserts no panic.
- [x] A test asserts the escalated request uses the raised timeout on all three loops.
- [x] Single-model providers escalate via `reasoning_effort`, never model switching.
- [x] `go build ./cmd/gobot` clean; `go test ./pkg/agent` green.
