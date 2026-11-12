# Task 05 — Loop correctness and the headless output contract

**Type:** correctness
**Priority:** first (with 02, 03) — small, self-contained fixes

## Problems (audited; 3 verified this session)

### 1. Cancellation is swallowed (verified pattern)

`plan_execute_loop.go:214` formats the planner error with `%v` instead of `%w`, so `errors.Is(err, context.Canceled)` at `plan_execute_loop.go:110-114` cannot detect cancellation. A canceled turn is misreported as "planning phase failed" and triggers **escalation plus a second planner call**.

### 2. `failedCalls` keyed by tool NAME, not call ID

`react_loop.go:242-246`, `plan_execute_loop.go:328-332`: a later success of the same tool **deletes an earlier failure**, so the loop can report terminal success while a step actually failed.

### 3. Plan mode accepts an empty assistant message as step completion

`plan_execute_loop.go:313-324` returns `true, nil`, whereas ReAct explicitly rejects empty terminal responses (`react_loop.go:309-313`).

### 4. Unguarded history index

`generatePlan` indexes `(*lctx.Messages)[len-1]` with no length guard (`plan_execute_loop.go:180`) → **panic on empty history**. ReAct guards with `len(...) > 0` (`react_loop.go:56`).

### 5. `ask_user` detection drops questions (verified)

`executor.go:92-101` requires `err == nil` **and** an exact JSON shape; a `needs_input` result returned **with an error** is silently dropped, so the loop never surfaces the question.

### 6. `firstFailedTool` is nondeterministic (verified)

```go
// pkg/agent/react_loop.go:352-357
func firstFailedTool(failed map[string]string) string {
    for signature := range failed { return signature }
    return "unknown tool"
}
```
Go map iteration order, so error text and tests are nondeterministic.

### 7. Unconditional ANSI to stdout breaks the headless contract

`fmt.Printf` progress writes: **14 in `plan_execute_loop.go`, 6 in `react_loop.go`, 15 in `dangerous.go`, 3 in `hierarchical_loop.go`**, plus `executor.go:30`, `:46`, `:122` (all verified). Repo contract: `gobot exec --output json|stream-json` must keep **stdout machine-readable**, diagnostics to **stderr**.

## What to do

1. `%w` the planner error so cancellation propagates; assert `errors.Is` works.
2. Key `failedCalls` by **call ID**, not tool name.
3. Reject empty terminal responses in `executeStep`, matching ReAct.
4. Guard `generatePlan` against empty history.
5. Surface `needs_input` even when the tool also returned an error.
6. Make `firstFailedTool` deterministic (sort keys, or track insertion order).
7. Route all loop UI output through `lctx.Emitter` when it is non-nil, and send diagnostics to stderr in headless mode.

## Files/Areas

- `pkg/agent/{react_loop,plan_execute_loop,hierarchical_loop,executor}.go`
- `pkg/agent/loop.go` — `Emitter` wiring (`loop.go:19-20`)
- Tests: `pkg/agent/loop_outcomes_test.go`, `pkg/agent/question_loop_test.go`, `pkg/agent/executor_context_test.go`, `cmd/gobot/exec_test.go`

## Key points

- Streaming deltas are display-only; execute tools only from the completed canonical response after protocol validation and registry/security checks.
- Interactive input queued during generation is consumed only at `AtSafePoint`, after the previous batch is fully paired and persisted.
- Ctrl+C during an interactive turn cancels the turn **while preserving session history**.
- Headless `--output json|stream-json`: stdout machine-readable, diagnostics to stderr, **exit nonzero** for failed / blocked / needs-input / canceled outcomes.
- Durable task state is the source of truth for outcomes; only the loop may mark a task completed after terminal success, no unresolved tool failures, and a passing completion hook.
- Do not run broad tag or regex cleanup over code, tool arguments, or examples when fixing output.

## Done When

Completed 2026-11-10; verified with `go test ./pkg/agent ./cmd/gobot` and `go test -race ./pkg/agent`.

- [x] A canceled planning phase propagates `context.Canceled`; a test asserts no escalation and no second planner call.
- [x] A test asserts a tool that fails then succeeds in a later round still leaves the step marked failed.
- [x] Empty assistant responses do not complete a plan step.
- [x] `generatePlan` on empty history returns an error instead of panicking.
- [x] A `needs_input` result carrying an error still surfaces the question.
- [x] `firstFailedTool` output is deterministic across runs.
- [x] `gobot exec --output json` stdout parses as strict JSON end-to-end.
- [x] `go build ./cmd/gobot` clean; `go test ./pkg/agent ./cmd/gobot` green.
