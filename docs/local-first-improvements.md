# Local-first improvement roadmap

Evidence comes from Gobot's current call path and three sibling projects. Each
item states the gap, the sibling evidence, and the acceptance check.

## Implemented in this series

1. **Explicit model dialect.** `pkg/config/api_dialect.go` resolves
   flag > env > config > `openai`; `pkg/agent/anthropic_client.go` speaks
   `/v1/messages` for DeepSeek with thinking and `tool_use` blocks, two
   `cache_control` breakpoints, and cache-write/read accounting. Verified live
   against `127.0.0.1:8080/v1/messages`.
2. **Orchestrator mode as a first-class surface.** `--orchestrator`,
   `GOBOT_ORCHESTRATOR=1`, `exec --orchestrator`, and `/orchestrator` alias
   select Fusion; failure is explicit when providers are unconfigured.
3. **Delegated agents sandboxed by default.** ACP handoff, `/claude`,
   `/claude-plan`, the plan-loop fallback, and the Fusion ACP orchestrator run
   under ai-jail (`--exec --network --`) unless `GOBOT_AGENT_SANDBOX=0` or a
   custom command/args override says otherwise.
4. **Prefix-cache telemetry.** `FingerprintSessionPrefix` digests model, system
   prompt, and tool schema; `SessionMetrics` counts prefix resets and
   `/cache` explains reuse with actual counters.

## P1 — Prefix relation instead of a bare digest

**Gap.** Gobot knows the prefix digest changed, not whether the request is
`APPEND_ONLY` (warm cache reusable), `DIVERGED` (prefix rewritten), or
`EPOCH_START` (model/provider/dialect changed).

**Evidence.** `minimax-code/packages/local-runtime-v2/src/service/llm-context-inspector/prefix-comparator.ts`
classifies exactly these relations and opens a new epoch on provider, model,
API, capture, or cache-policy change. Its request fingerprint
(`.../compaction/segment/request-fingerprint.ts`) digests system, tools,
thinking, and each message separately and excludes `cache_control`.

**Step.** Keep the previous successful request's message digests in
`SessionMetrics`; classify the next request as identical/append-only/diverged
with the first differing section; record epoch reasons for model or dialect
switches. Exclude cache breakpoints from the digest.

**Acceptance.** A test appends one turn (append-only, no reset), edits the
system prompt (diverged at `system`), and switches model (epoch start).

## P1 — Compaction ladder that preserves the tail

**Gap.** Gobot has one compaction mode (model summary) and no cheap
non-summarizing reductions; it also cannot supersede a re-read file or drop an
empty tool result.

**Evidence.** `oh-my-pi/site/src/routes/docs/pages/context.mdx` runs
`remote -> snapcompact -> handoff -> shake -> soft`, trims superseded reads and
useless results, keeps recent turns verbatim (`keepRecentTokens`), and can
prepare summaries speculatively before the threshold.

**Step.** Add pre-compaction normalization: drop a stale copy when the same path
was read again, elide empty/timed-out results, and replace oversized tool output
with an artifact spill reference. Only then summarize. Keep a verbatim recent
tail and record the method used in metrics.

**Acceptance.** A fixture with a duplicate file read and an empty search shrinks
without a model request; the recent tail is byte-identical.

## P2 — Wire-accurate local token accounting

**Gap.** Gobot estimates tokens at ~3.5 chars/token for budgeting. Local models
have their own tokenizer.

**Evidence.** `minimax-code/packages/local-runtime/src/context/`
`messages-count-tokens-{wire,payload,body}.ts` counts on the wire form.

**Step.** Prefer provider `usage` metadata (now including Anthropic cache
counters), then a tokenizer endpoint when available, and label the heuristic
estimate explicitly everywhere it remains.

**Acceptance.** `/context` distinguishes measured, wire-counted, and estimated
values without mixing them.

## P2 — Subagent visibility and revival

**Gap.** Fusion workers are serial and invisible beyond task snapshots; there is
no hub, no steering, and no parked worker.

**Evidence.** `oh-my-pi/site/src/routes/docs/pages/subagents.mdx` gives each
subagent its own context/model/transcript, a pinned list, an Agent Hub, steering,
and revival of parked agents.

**Step.** Surface Fusion tasks in a hub with status/model/tokens; allow a
follow-up to an idle worker; persist worker transcripts for revival. Keep serial
execution while the MLX worker is serialized.

**Acceptance.** A completed worker can be revived with its transcript and answer
a follow-up without losing its history.

## P3 — Local usage ledger and provider router

**Gap.** Gobot reports session metrics in memory only; no append-only local
ledger and no router across local/remote endpoints.

**Evidence.** `alli-bot/README.md` records local request/token totals for
routed providers and calls them activity records, not invoices. Its inference
router selects Cursor, Claude Code, Codex, or OpenRouter per turn.

**Step.** Append one JSONL usage record per completed request under the session
directory with actual provider fields; never synthesize a cost. Route by an
explicit policy, not by guessing a provider from text.

**Acceptance.** `/usage` totals equal the sum of the ledger rows and missing
fields stay absent.

## Cache-preservation rules to keep

- Keep the system prompt and tool schema byte-stable; a tool-profile switch is a
  cache epoch.
- Append turns; never rewrite the prefix unless compaction economics pays for it.
- Mark the system end and the last user turn with cache breakpoints.
- Report cache reuse only from provider metadata; missing fields are unavailable.
- Run delegated agents under ai-jail so their own project writes stay inside the
  workspace blast radius.
