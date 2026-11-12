# Task 01 — Extract the shared model-call + tool-batch executor

**Type:** structural refactor (largest task)
**Depends on:** tasks **02, 03, 05 must land first** — this task moves the code they fix.

## Problem (audited, partially verified)

`react_loop.go` and `plan_execute_loop.go` carry two large near-identical blocks. This is the single biggest extraction win, and it is the code path where **cancel / NeedsInput / Blocked / persist semantics currently drift between loops**.

### Block 1 — build request → call model → parse protocol tool calls (~60 lines)

`react_loop.go:101-161` vs `plan_execute_loop.go:253-300`. Identical sequence: `GetToolAdapter`, `requestMessagesForLoop`, `InjectAdapterInstructions`, `CalculateDynamicMaxTokens`, `ChatRequest` literal, `streamDeltaCapture`, `PrepareLoopRequest`, `CallLLM`, partial-stream persist, no-choices guard, `EstimateMessageTokens`, `formatContextUsage`, `ParseToolCallsForRequest`, `CleanModelResponseContent`.

### Block 2 — tool-batch runner (~55 lines)

`react_loop.go:234-300` vs `plan_execute_loop.go:326-380`. Identical cancel handling, `[TOOL NOT EXECUTED]` fill-in for skipped calls (`react_loop.go:284-286`, `plan_execute_loop.go:366-368`), `NeedsInput`/`Blocked`/`HookErr` branches, persist, escalation. **Only `r.persist`/`p.persist` and the escalation call differ.**

### Other duplication in the same family

| Duplication | Where |
| --- | --- |
| Task lifecycle wrap (`beginLoopTask` + `defer finishLoopTask`) | `react_loop.go:48-50`, `plan_execute_loop.go:35-37`, `hierarchical_loop.go:38-40` |
| Last-user-message enrichment, verbatim | `react_loop.go:56-65` vs `plan_execute_loop.go:38-47` |
| `persist()` identical body | `react_loop.go:359-363` vs `plan_execute_loop.go:488-492` |
| Replan orchestration (counters, `maxReplansPerStep`/`PerRun` gates, `plan.Steps = append(append(...))`, `TaskState.SetPlan`) | `plan_execute_loop.go:130-158` vs `hierarchical_loop.go:120-146` |
| Plan JSON parsing (fence strip + brace slice + `planStepFromLine` fallback) | `plan_execute_loop.go:207-238` vs `:430-465` |
| Two competing tool-call signatures | canonicalizing `toolCallSignature` (`react_loop.go:35-45`) vs raw-arg `GetToolCallSignature` (`utils.go:824`, dead) |

## What to do

1. Extract `runToolBatch(lctx, assistantMsg, persist, escalate)` — the audit's recommendation and the highest-value change.
2. Extract the request-build + model-call block behind one function taking a small options struct.
3. Fold the three task-lifecycle wraps and the two `persist()` bodies into shared helpers.
4. Unify replan orchestration and plan JSON parsing into one implementation used by both plan loops.
5. Delete `GetToolCallSignature` (`utils.go:824`) in favour of `toolCallSignature`; also delete `ShouldEscalateTier` (`utils.go:1118`) and the string-only `ExecuteToolCall` shim (`executor.go:17-19`) if confirmed dead.

## Files/Areas

- `pkg/agent/{react_loop,plan_execute_loop,hierarchical_loop,loop,utils}.go`
- Tests: `pkg/agent/loop_outcomes_test.go`, `pkg/agent/question_loop_test.go`, `pkg/agent/plan_step_parsing_test.go`, `pkg/agent/utils_test.go`

## Key points

- **Behaviour-preserving only.** This task must not change semantics — semantics fixes belong to 02/03/05. Land those first so you are consolidating *correct* code, not propagating three copies of a bug.
- The active loop remains the **sole writer of canonical history**; interactive input queued during generation is consumed only at `AtSafePoint`, after the previous tool-call batch is fully paired and persisted.
- Preserve queued input on validation or persistence failure; propagate cancellation.
- Tool profile state is shared across loop copies and persisted per session — keep it synchronised; a profile change changes request schemas/prefix.
- Do not change the `failedCalls` keying here (task 05 owns that) — but do not re-introduce name-keyed failures while extracting.

## Done When

Completed 2026-11-10; verified with `go test ./pkg/agent ./cmd/gobot` and `go test -race ./pkg/agent`.

- [x] No duplicated model-call or tool-batch block remains between the two loops.
- [x] Replan orchestration and plan parsing exist in exactly one place.
- [x] Cancel / NeedsInput / Blocked / HookErr / persist behave identically across both loops (asserted by shared table-driven tests).
- [x] Dead helpers removed; `go build ./cmd/gobot` clean.
- [x] `go test ./pkg/agent ./cmd/gobot` green with **no test expectation changed** (behaviour-preserving).
