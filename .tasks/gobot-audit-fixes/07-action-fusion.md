# Task 07 — Action Fusion

**Type:** new feature
**Verdict:** **absent** — no code path executes a second tool as a consequence of the first without a model in between.
**Depends on:** task 01 (shared loop executor) and task 06 (separate artifacts per sub-action).

## Target behaviour

Predictable multi-step sequences — edit/write a file immediately followed by a test or build command — are fused into a single tool execution returning both outcomes, eliminating one model round trip.

## What exists today (audited)

- **Model-emitted batches already avoid the round trip.** `react_loop.go:248-300` and `plan_execute_loop.go:340-381` execute several calls sequentially in emission order, so a batched edit+test already sees the edit's filesystem effect. The extra round trip only costs when the model emits the edit **alone**. Nothing injects the second call.
- If the edit fails, hook-blocks, or cancels, the remaining calls get `[TOOL NOT EXECUTED]` (`react_loop.go:284-286`, `plan_execute_loop.go:366-368`) and the test never runs.
- **A post-edit step already runs synchronously inside the same executor call**: `executor.go:112` → `hooks.go:135` → `hooks.go:155`. But its output goes only to `hook_runs.jsonl` (`hooks.go:222`) and **never reaches the model**; failure surfaces as `outcome.HookErr` which blocks the batch.
- Precedents for multi-action-in-one-tool: `apply_patch` preflight/commit (`apply_patch.go:119`, `:314`), `batch_write_files` (`dev_tools.go:198`, `:227`).
- Verification is prompt-advised only (`pkg/prompts/loader.go:54`, `:63`, `:77`). No sequence detector exists — `isPotentialFileEdit` (`executor.go:151`) has exactly one caller (`:112`) and only triggers the hook.
- **Naming hazard:** `pkg/agent/fusion.go`, `cmd/gobot/fusion_{command,session,acp_loop}.go` are **multi-model** orchestration. Do not reuse that name or conflate the concepts.

## Exact seams

| Concern | Location |
| --- | --- |
| One call = one tool = one outcome | `ExecuteToolCallWithOutcome` `executor.go:22` — needs a composite outcome or a second internal registry call |
| Injection point | `executor.go:112` (`isPotentialFileEdit` branch); fused output must merge **before** truncation at `executor.go:137-152` |
| New tool definition / danger flag | `registry.go:19`/`:38`/`:76`; must be added to `LoopContext.ToolDefinitions` (`tool_profiles.go:22`) and the profile allowlist (`profiles.go:30`) or the model never sees the schema |
| History pairing | synthetic assistant `tool_calls` must exist **before** execution (`react_loop.go:211`, `plan_execute_loop.go:323`); matching `tool_call_id` results (`react_loop.go:283-289`, `plan_execute_loop.go:345`); persist (`react_loop.go:359`, `plan_execute_loop.go:491`); IDs from the existing generator (`protocol_parser.go:84`) |
| Repeat breaker | `react_loop.go:26-40`, `:229-247` must **ignore** injected calls |
| Headless events | keyed to `toolCall.ID` (`executor.go:62-65`, `:80-83`) — each sub-action needs its own event or `stream-json` breaks |
| Checkpoints | `executor.go:58-72` → `checkpoint.go:46`, `:113`, `:162` |

## Risks a correct implementation must respect

- **Every injected call needs a matching tool result.** Unpaired history breaks protocol parsing and compaction.
- **Checkpoint capture is tighter than patch limits** (`checkpoint.go:18-20`: 32 files / 1 MiB per file / 4 MiB total) than `apply_patch` limits, so a fused edit+test may have **no restorable checkpoint**. A failing test must not auto-restore (`checkpoint.go:157-162` is file-edit-only), and never blanket `git restore`/`reset`/`clean`.
- **Hook precedence is ambiguous**: `after_edit` already blocks the batch; a fused test risks double verification. Decide explicitly whether fusion replaces the hook or runs after it.
- **Authorization**: `run_terminal_command` is `IsDangerous` (`terminal_tools.go:16`). An auto-injected command must pass `AuthorizeExecutionContext` (`executor.go:42`) and **fail closed in headless mode**. Do not bypass the guard to make fusion work.
- **Truncation collision**: one shared 6000-byte preview (`executor.go:14`) — edit diff plus test log will collide. Sub-actions need separate artifacts (task 06).
- **Nested timeouts**: 60s/300s command timeouts (`terminal_tools.go:44-47`) nested inside one tool call; cancellation must stop the rest of the batch (`react_loop.go:255-276`).
- **A fused "tests passed" string is not completion evidence** — only the loop may mark a task completed.

## What to do

1. Add a fused tool (avoid the `fusion` name collision) that takes an edit payload plus a verification command and returns both outcomes.
2. Reuse `apply_patch` preflight for the edit half, then run the command half through the normal registry + security guard.
3. Register the schema so the model can call it, and keep it opt-in via the tool profile.
4. Emit one event per sub-action; give each sub-action its own artifact.
5. Keep canonical pairing intact: synthesize assistant `tool_calls` before execution, append matching results.
6. Decide and document hook precedence.

## Done When

- [ ] An edit + verification command completes in one model round trip, returning both outcomes.
- [ ] Canonical history stays fully paired; a test asserts every injected call has a matching result.
- [ ] The injected command is authorized through the normal guard and fails closed headless.
- [ ] Cancellation mid-fusion leaves no unpaired history.
- [ ] Repeat-breaker ignores injected calls.
- [ ] `go build ./cmd/gobot` clean; `go test ./pkg/agent ./pkg/tools ./cmd/gobot` green.
