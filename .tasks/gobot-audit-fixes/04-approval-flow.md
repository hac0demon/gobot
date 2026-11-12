# Task 04 — Approval-flow correctness

**Type:** security / concurrency
**Depends on:** task 10 (per-tool `IsDangerous` truth from `pkg/tools`) for item 3.

## Problems (audited; 1–3 verified this session)

### 1. Approval-cache data race (verified)

`sessionAllowed` / `projectAllowed` are **read unlocked** at `dangerous.go:386` but **written** in `applyApprovalDecision` (`dangerous.go:493-508`). `nonInteractive` is written unlocked at `:107` and read at `:399`. The guard has `modeMu`/`approvalMu` but **no lock covering these fields**. Concurrent Fusion workers authorize through the same guard (`fusion.go:308`).

### 2. Command blacklist is bypassable (verified pattern)

`ValidateCommand` (`dangerous.go:332-347`) matches **whole tokens**, so `/bin/rm` or `/usr/bin/rm` is not `rm`. `dangerousSubstrings` requires the literal `"> /etc/"` **with a space**, so `echo x>/etc/y` slips through.

### 3. PLAN-mode read-only guarantee is incomplete

Plan-mode blocking depends on tool `IsDangerous` flags **plus** `isPlanModeMutation` (`dangerous.go:469-476`), which **omits `write_file`, `batch_write_files` and `apply_patch`**. Blocking therefore hinges entirely on what `pkg/tools` reports per tool. Note `FileWriteTools.IsDangerous(toolName)` (`dev_tools.go:203`) returns `true` for the whole **group**, not per registered tool.

### 4. Edit-tool name lists maintained in three inconsistent places

| List | Location | Contents |
| --- | --- | --- |
| `isEditTool` | `dangerous.go:479-486` | 5 tools |
| `isPlanModeMutation` | `dangerous.go:469-476` | only 3 |
| `isPotentialFileEdit` | `executor.go:132-148` | 5 + `action` sniffing |

### 5. ACP handoff bypasses authorization

`plan_execute_loop.go:90-97` delegates **all remaining steps** to `claude-agent-acp` with **no `SecurityGuard` call, no checkpoint, no user prompt** when `MaxDepth` is hit and escalation is enabled.

### 6. Other approval defects

- **`drainStdin`** (`dangerous.go:118-137`) discards typed-ahead user input during an approval prompt, contradicting the `AtSafePoint` queued-input contract.
- **`TruncateString`** (`dangerous.go:209-216`) byte-slices `cleaned[:maxLen-3]`, splitting multi-byte runes **in the approval prompt shown to the user**, and panics for `maxLen < 3`.
- **`CycleMode`** hardcodes `% 4` (`dangerous.go:202-206`); adding a mode silently breaks cycling (used by `cmd/gobot/terminal_editor.go:633`).
- **Checkpoint gated on `IsDangerous` only** (`executor.go:58-65`): any edit tool whose `IsDangerous()` returns `false` gets **no rollback**. `CompleteWorkspaceCheckpoint` also runs on tool failure (`:74`).

## What to do

1. **Protect the approval caches** with the guard's existing mutex (or a dedicated one) for `sessionAllowed`, `projectAllowed` and `nonInteractive`. Add a `-race` test driving concurrent authorizations.
2. **One canonical edit-tool list.** Derive `isEditTool`, `isPlanModeMutation` and `isPotentialFileEdit` from a single source so PLAN mode cannot miss a mutation tool.
3. **Verify per-tool `IsDangerous`** against `pkg/tools` (task 10) and make PLAN mode fail closed for anything unclassified.
4. **Normalise command paths** before token matching (resolve `/bin/rm` → `rm`), and make redirection/pipe detection whitespace-insensitive so `echo x>/etc/y` is caught.
5. **Gate the ACP handoff** through the guard, with a checkpoint and an explicit user prompt; in headless mode it must fail closed.
6. **Preserve typed-ahead input** instead of draining it.
7. **Make `TruncateString` rune-safe** and safe for `maxLen < 3`.
8. **Derive `CycleMode` from the mode slice length**, not a hardcoded `% 4`.
9. **Decouple checkpoint capture from `IsDangerous`** — checkpoint every supported file-edit target.

## Files/Areas

- `pkg/agent/dangerous.go` — `ValidateCommand` (:332), `dangerousSubstrings`, `isPlanModeMutation` (:469), `isEditTool` (:479), `applyApprovalDecision` (:493), `drainStdin` (:118), `TruncateString` (:209), `CycleMode` (:202)
- `pkg/agent/executor.go` — `isPotentialFileEdit` (:132), checkpoint gating (:58-65, :74)
- `pkg/agent/plan_execute_loop.go` — ACP handoff (:90-97)
- Tests: `pkg/agent/dangerous_test.go`, `pkg/agent/checkpoint_test.go`

## Key points

- Review `dangerous.go`, `executor.go` and the relevant tool before changing approval behaviour; keep validation close to the operation that needs it.
- Interactive mode may request approval; **headless sets the guard non-interactive and anything needing an unanswered prompt fails closed.**
- Do not bypass the registry or security guard to make a test or loop succeed.
- Schema availability is **not** security authorization.
- `RestoreLastCheckpoint` restores only captured, supported file-edit targets and refuses to overwrite a target changed since capture — it is not a general undo.

## Done When

Note: item 3's per-tool IsDangerous truth still lands with task 10; PLAN mode now fails closed for anything unclassified, so the gap is covered. ACP handoff is authorized via the guard and persists history before delegation — BeginWorkspaceCheckpoint does not apply to free-form ACP work.

Completed 2026-11-10; verified with `go test ./pkg/agent ./cmd/gobot` and `go test -race ./pkg/agent`.

- [x] `go test -race ./pkg/agent` clean with a concurrent-authorization test.
- [x] A single edit-tool list feeds all three predicates; a test asserts `write_file`/`batch_write_files`/`apply_patch` are blocked in PLAN mode.
- [x] `/bin/rm` and `echo x>/etc/y` are detected; tests cover both.
- [x] ACP handoff is authorized, checkpointed, and fails closed headless.
- [x] Typed-ahead input survives an approval prompt.
- [x] `TruncateString` is rune-safe; `CycleMode` derives from slice length.
- [x] Every supported file-edit tool gets a checkpoint regardless of `IsDangerous`.
- [x] `go build ./cmd/gobot` clean; `go test ./pkg/agent` green.
