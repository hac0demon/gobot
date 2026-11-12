# Task 13 — Micro-model safety bouncer (auto-confirm evaluations)

**Type:** new feature (extends task 04 approval-flow)
**Depends on:** task 12 (micro-model route + `safety` slot + single-shot prompt); task 10 (per-tool `IsDangerous` truth); task 04 (approval flow, locks, PLAN fail-closed allowlist).

## Why

Task 04 made the approval flow correct but still blocks on the user for every dangerous `code_editor` / `run_terminal_command`. A micro model can act as a **fast security bouncer**: given the user's task and the pending tool call, answer whether it is destructive or deviates from the task. A confident **NO** auto-executes; a **YES** (or any uncertainty) pauses for the human. Goal: cut most manual `[1-4]` terminal approvals **without weakening safety**.

## What exists today (task 04, landed)

- Approval decisions live in `pkg/agent/dangerous.go` / `pkg/agent/executor.go`; interactive mode prompts, headless sets the guard non-interactive and **fails closed** on any unanswered prompt.
- PLAN mode already fails closed pending task 10's per-tool `IsDangerous` truth.
- The security guard is the sole authorization authority; nothing may bypass it to make a loop succeed.

## What to add

1. **Bouncer call site** — in the approval path, *after* the guard classifies a call as dangerous and *before* the interactive prompt. Call `ResolveAuxRoute(cfg, config.AuxSafety, ...)` (task 12) with the `safety` slot and the single-shot YES/NO prompt; pass the user's goal + the tool name + args (bounded).
2. **Decision policy** — auto-approve only on an unambiguous `NO`. Treat `YES`, empty, a tool call, malformed output, timeout, or an unconfigured/absent route as **"ask the human"** (fail toward prompting, never toward auto-executing).
3. **Never weaken the guard** — the bouncer is advisory. It may *skip the prompt* on a confident NO; it may **never** approve a call the guard blocked, downgrade a dangerous classification, or run in place of `IsDangerous`. The canonical edit list, `ValidateCommand`, and PLAN allowlist from task 04 stay authoritative.
4. **Headless stays fail-closed** — no interactive answer exists, so the bouncer must not auto-execute in headless mode; dangerous calls still fail closed. (Optional: allow it only for a pre-approved non-destructive subset, off by default.)
5. **Audit trail** — record the bouncer verdict (model id, slot, YES/NO, latency) as session telemetry so an auto-executed dangerous call is attributable.

## Constraints
- Micro verdicts are advisory, not authorization; the guard remains the sole authority.
- Fail closed on any doubt; an uncertain or missing answer always prompts.
- Do not route destructive classification through the micro model to *re*-decide danger — only to decide whether to *interrupt the human*.
- Propagate cancellation; a bouncer timeout must not hang the turn.

## Done When
- [ ] A confident micro `NO` skips the interactive prompt; `YES`/uncertain/timeout/absent-route prompts the human.
- [ ] Headless mode never auto-executes on a bouncer NO (still fails closed).
- [ ] The guard's dangerous classification is unchanged by the bouncer.
- [ ] Verdict is recorded as attributable session telemetry.
- [ ] Tests: NO→auto, YES→prompt, timeout→prompt, unconfigured→prompt, headless NO→still blocked.
- [ ] `go build ./cmd/gobot` clean; `go test ./pkg/agent` (incl. `-race`) green.
