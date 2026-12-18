<!-- CODEGRAPH_START -->
## CodeGraph
In repositories indexed by CodeGraph (a `.codegraph/` directory exists at the repo root), reach for it BEFORE grep/find or reading files when you need to understand or locate code:

- **MCP tool** (when available): `codegraph_explore` answers most code questions in one call — the relevant symbols' verbatim source plus the call paths between them, including dynamic-dispatch hops grep can't follow. Name a file or symbol in the query to read its current line-numbered source. If it's listed but deferred, load it by name via tool search.
- **Shell** (always works): `codegraph explore "<symbol names or question>"` prints the same output.

If there is no `.codegraph/` directory, skip CodeGraph entirely — indexing is the user's decision.
<!-- CODEGRAPH_END -->

# Gobot agent guide

Use this file as the canonical repository guidance. `AGENT.md` is only a compatibility pointer to this file.

## Project layout

Gobot is a local developer agent with a Go CLI and an optional Python MLX model server.

| Area | Responsibility |
| --- | --- |
| `cmd/gobot/` | Interactive CLI, `gobot exec` headless mode, routing, sessions, prompts, and command setup. |
| `pkg/agent/` | ReAct and plan/execute loops, model adapters, tool execution, security decisions, context requests, artifacts, and workspace checkpoints. |
| `pkg/types/` | Canonical chat messages, tool calls, request/response metadata, and token-budget helpers. |
| `pkg/config/` | Model settings and explicit protocol/thinking/sampling profiles. |
| `pkg/context/` | Context estimation, history archives, paired tool-history compaction, and model-backed summaries. |
| `pkg/prompts/` | Embedded default prompt text and loading/migration for project and session prompts. |
| `pkg/tools/` | Tool interfaces, registry, file, search, terminal, Git, and artifact paging tools. |
| `pkg/skills/`, `pkg/experience/`, `pkg/mcp/`, `pkg/rules/` | Skills, persistent experience, MCP connectors, and scoped file rules. |
| `server/` | Versioned FastAPI server, shared protocol parsing, MLX worker/cache policies, and Python tests. |
| `testdata/` | Shared model protocol fixtures and local evaluation tasks. |

Read the call path before editing: `cmd/gobot` builds a `LoopContext`, an agent loop sends canonical `types.Message` history through a model adapter, and tool execution appends linked tool results to that history.

## Prompts and project instructions

- Project prompt files live under `.gobot/prompts/`, not a root `/prompts` directory. `pkg/prompts/loader.go` embeds defaults and creates missing files under `.gobot/prompts/` when loaded.
- Interactive and headless startup compose the session prompt with project instructions, Claude rules, nested prompts, and discovered skills. Session prompt copies live under `.gobot/sessions/<session-id>/system_prompt.md`.
- `AGENTS.md` is loaded first for project instructions. `AGENT.md` is a legacy fallback; the loader selects one file and does not append both.
- Legacy prompt compatibility is applied in memory to exact known obsolete lines. Preserve user-authored prompt text and custom directives when changing prompt behavior.
- After editing a prompt, check both the saved `.gobot/prompts` file and the prompt composition path. Do not assume embedded defaults override an existing local file.

## Model protocol and history invariants

- `types.Message` is the canonical history format. Keep assistant `tool_calls`, matching `tool_call_id` tool results, and `reasoning_content` in their separate fields. Do not convert tool results into user messages or discard assistant calls during request preparation.
- Model protocols are chosen by explicit profiles in `pkg/config/model_profiles.go`. Gemma uses its native `<|tool_call>…<tool_call|>` syntax, Mellum uses Hermes-style `<tool_call>JSON</tool_call>`, and supported Qwen versions use their native XML-like tool-call format. API tool arguments remain JSON strings; the server converts them at its template boundary.
- The wire protocol is selected explicitly by `--dialect`, `GOBOT_MODEL_DIALECT`, or models.json `dialect` (flag > env > file > `openai`). `pkg/agent/anthropic_client.go` speaks `/v1/messages` for DeepSeek with thinking and `tool_use` blocks, two `cache_control` breakpoints, and cache-write/read accounting; the `deepseek` profile keeps reasoning. Never infer a dialect from response text.
- Only a complete, valid, explicit protocol block may become a tool call. Bare JSON, shell examples, markdown fences, reasoning examples, and malformed/truncated blocks are inert. Structured API `tool_calls` remain authoritative.
- Keep reasoning separate from user-visible content. Do not run broad tag or regex cleanup over code, tool arguments, or examples.
- Streaming deltas are display-only. Keep content and reasoning separate, and execute tools only from the completed canonical response after protocol validation and registry/security checks. A callback or partial protocol block is never authoritative tool input.
- `testdata/model_protocol.json` and `testdata/qwen_protocol.json` are shared fixtures. Update both Go and Python behavior/tests when changing the cross-language protocol contract. See `docs/model-protocols.md` for the verified Qwen profile notes; Qwen 3.7 is a compatibility alias, not a separately verified template.

## Context, tool results, and recovery

- Context estimates include message content, reasoning, tool calls/arguments, and tool schemas. Keep tool-call/result groups together, preserve system/developer instructions and the latest user goal, and pass the caller's context for cancellation.
- `FingerprintSessionPrefix` digests the stable model/system/tool prefix, and `SessionMetrics` counts prefix resets; `/cache` reports actual reuse and attributes a cold turn to a prefix change. Cache breakpoints are markers, not prefix content, and missing provider counters stay unavailable rather than zero.
- `/context` and attachment token counts are heuristic estimates; keep them labeled as estimates. Response usage, timing, and prompt-cache fields are actual provider metadata only when supplied; missing fields mean unavailable, not a measured zero or cache miss. Pinned context is session-scoped and must stay inside the workspace, preserve quoted-path/line-range parsing, and pass readability and budget checks before persistence.
- Tool profile state is shared across loop copies and persisted per session. A profile or enabled-tool change changes the request schemas/prefix; keep that state synchronized and do not interpret schema availability as security authorization.
- Interactive input queued during generation is consumed only at the loop's `AtSafePoint`, after the previous tool-call batch is fully paired and persisted. The active loop remains the sole writer of canonical history; preserve queued input on validation or persistence failure and propagate cancellation.
- Ctrl+C during an interactive turn cancels that turn while preserving session history; queued input not consumed before cancellation returns to the prompt. Headless `gobot exec --output json|stream-json` must keep stdout machine-readable, send diagnostics to stderr, and exit nonzero for failed, blocked, needs-input, or canceled outcomes.
- Before compaction, preserve the full prior history in the session archive. Do not silently shorten system instructions or the latest user goal to fit a model window. If a safe compacted history cannot fit, return an error and keep the original history.
- Large tool outputs are stored as immutable session artifacts under `.gobot/sessions/<session-id>/artifacts/`. The conversation may carry a bounded preview and artifact reference; use `read_tool_artifact` or `search_tool_artifact` for further pages. Do not replace old results with destructive blanket truncation.
- `RestoreLastCheckpoint` restores only captured, supported file-edit targets and refuses to overwrite a target changed since capture. It is not a general undo for arbitrary shell or external side effects.
- A valid `apply_patch` batch preflights every normalized target before commit and applies exact, unique `old_text` matches. Keep its 32-file, 4 MiB per-file, 16 MiB original-plus-replacement, and 4 MiB JSON-input limits aligned with validation. Rollback is best effort and must refuse externally modified targets; the batch is not crash-atomic. Checkpoint capture is tighter (1 MiB per file, 4 MiB total, 32 files), so a valid patch may not have a restorable checkpoint.
- A session fork preserves complete canonical history and stable artifact IDs, and copies only explicitly supported durable files. It must reject unresolved/out-of-order tool results, keep parent state untouched, adapt child session IDs/running task state, and never copy process-local jobs, KV cache, or checkpoint pointers. Close the old session runtime on a fork so its shell jobs stop.
- Git worktree operations use argument-array Git commands, validate literal local branch names, and never change the process cwd or copy/stash/reset dirty parent files. Detached worktrees are the default; branch creation is explicit. Do not use force removal during failure cleanup where a concurrent writer may have added files.
- Never use blanket `git restore`, `git reset`, or `git clean` to recover from a failed edit or test. Inspect the exact diff and repair only affected work while preserving unrelated user changes.

## Security and execution modes

- Review `pkg/agent/dangerous.go`, `pkg/agent/executor.go`, and the relevant tool before changing approval behavior. Keep validation close to the operation that needs it.
- Delegated external agents (ACP handoff, `/claude`, `/claude-plan`, the plan-loop fallback, and the Fusion ACP orchestrator) run under ai-jail by default through models.json `agent_sandbox` (`--exec --` plus derived harness, filtered API hosts, maps, PATH, and `--no-mise`); `GOBOT_AGENT_SANDBOX=0` opts out and `GOBOT_AGENT_ADAPTER` selects the adapter. Gobot's own tools keep their own shell sandbox.
- Fusion orchestration is explicit: `/fusion on`, `--orchestrator`, or `GOBOT_ORCHESTRATOR=1`; headless uses `exec --fusion|--orchestrator`. Enabling without configured providers fails closed, and workers cannot delegate further. Headless Fusion approves only its internal `fusion_delegate` dispatch; every other dangerous operation still fails closed.
- Interactive mode can request approval for dangerous operations. Headless mode sets the security guard to non-interactive; operations that require an unanswered prompt fail closed.
- Do not bypass the registry or security guard to make a test or loop succeed. Check that tool results remain linked to their originating call and that cancellation reaches the active operation.
- Project hooks are explicit opt-in configuration in `.gobot/hooks.json`; commands run as argv arrays, never through a shell (the Claude/Codex nested form accepts a `command` string, but it is parsed into argv and shell metacharacters are rejected). `after_edit`, `before_complete`, and `user_prompt_submit` are supported. Authorize hooks through the same security guard; headless mode must fail closed if a hook cannot be authorized. Hook failures block loop progress or the completion gate; an `after_edit` failure does not undo an edit already made. `after_edit` is limited to supported file-edit tools; do not claim shell changes trigger it. `user_prompt_submit` fires before the model sees a submitted prompt: it reads stdin JSON, may inject stdout `additionalContext`/`systemMessage`, and exit code 2 or `"continue": false` blocks the prompt.
- Durable task state in each session is the source of truth for pending/running/completed/needs-input/blocked/failed/canceled outcomes. `ask_user` records an explicit structured question; it does not synthesize user input. The blocked-status tool cannot report completion. Only the loop may mark a task completed after terminal success, no unresolved tool failures, and a passing completion hook. A task queue item stays unfinished unless its matching durable goal is completed.
- Shell jobs are process-local, use pipes rather than a PTY, and have bounded logs and reads. Background jobs survive turn cancellation but stop when the session manager closes; session forks close old job managers and do not clone jobs. Stdin write cancellation or timeout cannot undo bytes already delivered to a child.
- Fusion is opt-in. Its orchestrator and workers use separate provider clients, model IDs, contexts, and session histories; local workers run serially. Enforce role restrictions at dispatch, preserve complete user goals and paired tool results, and use the normal security guard. Worker approvals fail closed when no answer is available. ACP agents have their own tool permissions and sandbox; the private MCP bridge authorizes only Gobot delegation.

## Local MLX server

- `server/dflash_server.py` serves OpenAI-compatible and Anthropic-compatible routes. `server/runtime.py` owns the single serialized native MLX worker: cancelling an HTTP waiter does not stop a native call or release the worker before that call returns.
- Model loading is lazy. Cache reuse is bounded and opt-in per model. Reuse requires an exact matching session prefix, model/tokenizer/template identity, and cache offsets. Unsupported or mismatched cache layouts start cold; prewarming a model does not prove a cached prefix exists.
- Full ordinary `KVCache` prefixes and explicitly supported MLX-LM state snapshots have different eligibility rules. The current Mellum route opts into exact state snapshots; Gemma hybrid/VLM or speculative routes may not use the same cache path. Read `server/README.md` and the model configuration before claiming a route is cached.
- Mellum stable-prefill snapshots can exceed the default per-store cache budget on long prompts; a benchmarked 2560-token snapshot needed about 103 MB. See `server/README.md` for the bounded 768 MiB total-budget example and its limits.
- Prefill is chunked (512 tokens by default, adjustable with `MLX_PREFILL_STEP_SIZE`) and prompt plus requested output must fit the configured context limit. `MLX_PREFIX_CACHE_BYTES` controls the bounded prefix-cache budget.
- The Jina code embedder is capped at the effective model/tokenizer limit (currently 8192 tokens). Preserve attention-mask-aware pooling and the model's normalized `text_embeds`; old vectors from the unmasked, unnormalized path must be regenerated before mixing. Embedding and generation share the serialized native worker, so embedding may delay chat. Cleanup switches retain eager cleanup as source defaults; see `server/README.md` and `benchmarks/2026-10-22-m1-max/README.md` for measured ablations and the selected workstation settings.
- The repository tests do not prove that a running workstation service uses this checkout. A separately launched server may still run another script; verify the active process/launcher before treating a source change as deployed. Do not stop or replace a live model worker as part of an ordinary code edit.

## Commands and tests

Run from the repository root. Do not run dependency installation or network operations unless the task requires them.

```sh
# Build the CLI
go build ./cmd/gobot

# All Go package tests
go test ./...

# Focused Go suites
go test ./pkg/agent ./pkg/types ./pkg/context ./pkg/config ./pkg/prompts

# Python stubbed endpoint and shared-protocol tests (model-free)
python3 -m unittest discover -s server/tests -p 'test_*.py'

# Optional real MLX cache snapshot smoke test (requires GOBOT_TEST_MLX=1,
# installed MLX/MLX-LM, and a working Apple Metal runtime)
GOBOT_TEST_MLX=1 python3 -m unittest discover -s server/tests -p 'test_mlx_cache_snapshot_smoke.py'

# Opt-in live Anthropic Messages check (no model load unless the endpoint serves one)
GOBOT_TEST_ANTHROPIC_ENDPOINT=http://127.0.0.1:8080/v1 \
  go test ./pkg/agent -run TestLiveAnthropicEndpoint -v

# Local evaluation harness tests
python3 -m unittest scripts.test_eval_local
```

The endpoint and protocol tests stub MLX imports and skip when FastAPI/Pydantic are unavailable; they do not load models or verify inference. The separate cache snapshot smoke test is opt-in through `GOBOT_TEST_MLX=1`, requires installed MLX/MLX-LM and a working Apple Metal runtime, and does not load model weights. It checks only the exercised cache snapshot primitives, not route-level cache eligibility or model performance. The real MLX server also needs configured model weights; this repository has no Python dependency lockfile, so check the serving environment rather than assuming package versions.

## Interactive terminal input

- Interactive prompt editing, history navigation, paste handling, and prompt commands are documented in `docs/terminal.md`. Keep that reference aligned with actual key and command behavior.
- Persistent prompt history is user input only and lives at the project root in `.gobot/input_history.json`; it is separate from model/session conversation history. Preserve exact submitted text and never add assistant output or tool results.
- Keep history bounded, atomic, and private. A corrupt or unreadable history file must remain untouched; `GOBOT_HISTORY=0` disables disk persistence while keeping current-process navigation.

## Change workflow

1. Inspect the existing diff and relevant call paths before editing. Shared worktrees may contain other agents' or the user's changes.
2. Keep each functional change narrow and independently reviewable; avoid staging or reverting files outside the task scope.
3. Add focused tests for behavior changes, then run the relevant package suite and broader tests when available.
4. Report changed files, commands run, results, and any limitation such as unverified model weights or a server process that was not restarted.
