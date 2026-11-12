# Task 09b — `cmd/gobot` session / exec / commands layer

**Type:** duplication + correctness
**Audit coverage:** 13 files read. **Not read:** `sandbox.go`, `skill_invocation.go`, `commands.go:1-152` and `:296-471`, `inspect_commands.go:1-123` and `:315-419`, `session_branch.go:335-396`. Re-audit those ranges before acting.

## Duplicated code

| Duplication | Where |
| --- | --- |
| Headless session bootstrap (registry, sandbox, prompts, system-content assembly, memory-tail injection) re-implemented wholesale instead of reusing the interactive path | `exec.go:294` |
| Headless setup also duplicates `cliSessionRuntime` (context state, shell jobs, metrics, `ConfigureSessionRuntime`) yet **omits its `TaskStateStore`/`ToolProfileState` wiring** | `session_runtime.go:37` |
| Five near-identical inline `agent.LoopContext` literals in the interactive loop | `main.go:521`, `:575`, `:654`, `:718`, `:772` |
| System-context recompute (`LoadSessionPrompt` + project/rules/nested/skills + memory) repeated per handler — and **memory goes into system content there vs user content on the main turn** | `main.go:517`, `:555`, `:630`, `:714` |
| Two near-identical bounded git-output buffers (`limitedBuffer` vs `boundedGitBuffer`) | `inspect_commands.go:199` vs `worktree.go:234` |
| Two separate bounded git-invocation helpers with different env/timeout policies (`gitInspect` vs `executeGit`) | `inspect_commands.go:176`, `worktree.go:205` |

## Functional flaws

- **Headless exit code is not gated on real outcome**: success path hardcodes `Status:"success"` and returns 0 without consulting durable task state, and headless **never creates a `TaskStateStore`** — so a needs-input/blocked outcome that returns a nil error exits 0. `exec.go:226`, `exec.go:294`. This violates the contract that headless must exit nonzero for failed / blocked / needs-input / canceled.
- **Denial detected by exact error string**; any wrapping downgrades exit 2→1 (still nonzero, but the wrong code) — `exec.go:214`
- **`_ = execFlags.Parse` silently drops positional args**, so `gobot exec "prompt"` fails with a confusing flag error — `exec.go:41`
- **`/model routing` updates `modelID`/timeout but not `reasoningState`**, leaving a stale thinking ladder from the previous tier (the `default`/`complex` cases do update it) — `main.go:433`
- **`DoSelection` builds a second `bufio.Reader` over `os.Stdin`**, stealing bytes already buffered by main's `stdinReader` — pastes and queued input can be eaten — `model_selector.go:93`
- **Manual `/model` selection leaves `providerModels`/tiers/`client.Timeout` stale**, so `main.go` recomputes `ReasoningStateForModel` against stale metadata and long generations can hit the startup timeout — `model_selector.go:77`
- **Fork switches runtime in-place but never deregisters the parent's now-closed `ShellJobTools`/`ApplyPatchTool`** from the shared registry — `session_runtime.go:127`
- **Fork context budget semantics differ from initial creation** (`AttachmentBudget` or hardcoded 8192 vs `maxContextLength`) — `session_runtime.go:113`
- **`/init` writes `AGENTS.md` to relative CWD via `os.WriteFile`**, bypassing the security guard and `after_edit` hooks, and walks the whole tree unbounded — `commands.go:219`
- **ACP delegation result and error discarded (`_, _ =`)** — failures are silent — `commands.go:169`
- **`/status` embeds `SessionMetricsSnapshot` verbatim** — verify that cache/usage zero-values mean "unavailable", not "0" — `inspect_commands.go:288`, `pkg/agent/llm_observer.go:91`
- **Naming collision**: `fusion*` in `cmd/gobot` denotes multi-model orchestration (`fusionCommand`/`fusionSession`), which collides with the "Action Fusion" terminology introduced in task 07 — `inspect_commands.go:39`

**Checked clean:** worktree uses `git -C` argv arrays, detached default, no `--force` removal, no cwd change (`worktree.go:43`, `:205`, `:272`); fork validates history, adapts task state, copies no jobs/KV/checkpoint and closes parent jobs (`session_branch.go:50`, `:170`, `:258`; `session_runtime.go:121`); `exec.go:56` redirect keeps json/stream-json stdout machine-readable; no hook shell-string parsing found in `cmd/gobot`.

## Top 5 fixes by impact

1. Gate headless exit 0 on durable task state and give headless a `TaskStateStore` — `exec.go:226`, `exec.go:294`
2. Deregister/replace parent tool registrations on fork — `session_runtime.go:127`
3. Single shared stdin reader for model selection — `model_selector.go:93`
4. Recompute `reasoningState` on every tier switch including routing — `main.go:433`
5. Collapse the five `LoopContext` literals and the `exec.go` bootstrap into one builder — `main.go:521`

## Key points

- Durable task state is the source of truth for outcomes; **only the loop may mark a task completed**. `ask_user` records an explicit structured question and does not synthesize input.
- Keep `/context` and attachment counts labelled as estimates; missing cache/usage fields mean **unavailable**, never zero.
- A session fork must keep parent state untouched and never copy process-local jobs, KV cache or checkpoint pointers; close the old session runtime so its shell jobs stop.
- Git worktree ops must never change the process cwd; no force removal during failure cleanup.
- Hook command fields are argv arrays, never shell strings; headless must fail closed if a hook cannot be authorized.

## Done When

- [ ] Headless exits nonzero for failed / blocked / needs-input / canceled, asserted by tests over durable task state.
- [ ] Denial detection uses typed errors, not error strings.
- [ ] `gobot exec "prompt"` works; flag-parse failures surface a clear error instead of being ignored.
- [ ] One session bootstrap and one `LoopContext` builder exist.
- [ ] Fork deregisters the parent's closed tools and matches initial context-budget semantics.
- [ ] One shared stdin reader; `/model` refreshes provider metadata, tiers, timeout and `reasoningState`.
- [ ] `/init` goes through the security guard and `after_edit` hooks, with bounded tree walking.
- [ ] `go build ./cmd/gobot` clean; `go test ./cmd/gobot` green.
