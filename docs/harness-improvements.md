# Gobot harness reference

This guide describes the current interactive CLI and local execution behavior. For prompt editing, key bindings, and terminal history, see [terminal.md](terminal.md).

## Inspect a session and its workspace

| Command | What it shows or changes |
| --- | --- |
| `/diff` | Bounded staged and unstaged Git hunks, untracked status, and the last workspace checkpoint summary. It does not modify files. |
| `/context` | A breakdown of estimated prompt tokens, current tool schemas, and the most recently selected file attachments. |
| `/status` | Session and model, durable task state, per-session request/usage/cache metrics, active shell jobs, and tool profile. |
| `/pin @path[:Lstart-Lend]` | Validate and persist a workspace file or line range as context for later prompts. |
| `/unpin @path[:Lstart-Lend]` | Remove a persisted context pin. |
| `/pins` | List the current session's persisted pins. |
| `/tools list` | List registered tools and the active schema profile. |
| `/tools full` or `/tools compact` | Select a persisted tool schema profile. |
| `/tools enable NAME` | Enable a registered tool while using compact mode. |

Context references accept line ranges such as `@pkg/agent/loop.go:L20-L45`. Quote a path with spaces as `@"notes/design draft.md":L2-L8`. Pins are session-scoped. Pinning checks that the requested file/range can be read and fits the configured attachment budget before saving it. The normal prompt context selection also applies its safety and budget checks.

`/context` token counts are estimates using Gobot's character-based heuristic, including schemas, reasoning, calls, and message content. The attachment count is a subset of message tokens, not an extra amount to add to the total. `/status` reports usage, timing, and prompt-cache values supplied by the model response; `usage_request_count` indicates how many responses included usage data, and `prompt_cache_status_available` distinguishes unavailable cache metadata from a reported miss. Missing provider fields are not inferred from estimates.

The shared tool profile defaults to `full`. Compact mode changes the tool schemas sent on the next request. Enabling a tool adds its schema; it does not grant permission to execute it. Authorization still runs through the security guard. Changing the profile or enabled tools changes the request prefix, so prefix-cache reuse may no longer match. A local schema fixture counted 33 full-profile tools and about 3,702 estimated schema tokens, versus 19 compact-profile tools and about 2,005 estimated tokens (about 45.8% fewer estimated schema tokens). This is a fixture estimate, not a measured change in inference time, cache hits, or answer quality.

## Durable task status and questions

Task progress is stored per session in `task_state.json`, including the goal, state, plan steps, evidence, and any structured question. States include `pending`, `running`, `completed`, `needs_input`, `blocked`, `failed`, and `canceled`.

The `ask_user` tool records a structured question for the UI to present; it does not fabricate a user message from assistant text. `report_task_status` can report only `blocked`; it cannot declare success. The loop records `completed` only after a terminal response with no unresolved tool failure and a successful `before_complete` hook, if configured. In headless `gobot exec`, unanswered input or a blocked task is a nonzero result.

Queued task specifications are renamed from `.gobot/.tasks/task_*.md` (or legacy `.tasks/task_*.md`) to `.done.md` only after durable state says `completed` and its goal matches the specification. Failed, blocked, canceled, or needs-input tasks stay in the queue. A task or step that was running when a session is forked is reset to pending in the child with a reason; completed steps and the goal are retained.

## Project hooks

Hooks are opt-in project configuration in `.gobot/hooks.json`. They run sequentially as argv arrays, without a shell. `after_edit` runs after successful supported file-edit tools (`write_file`, `batch_write_files`, `modify_file_regex`, `apply_patch`, and the write/replace actions of `code_editor`). `before_complete` gates task completion. A nonzero exit, timeout, invalid configuration, or authorization failure blocks loop progress after the edit or prevents task completion. An `after_edit` failure does not roll back the file mutation. The same security guard authorizes hooks; headless mode fails closed when authorization would require an interactive answer.

`user_prompt_submit` fires when the user submits a prompt (not a slash command), before routing or the model. The hook receives a JSON object on stdin (`session_id`, `cwd`, `hook_event_name`, `prompt`) and may print a JSON envelope on stdout (`additionalContext`, `systemMessage`, `continue`, `stopReason`) or plain text. Plain stdout or `additionalContext` is injected into the prompt context; `systemMessage` is shown to the user. Exit code 2 or `"continue": false` blocks the prompt, with the reason taken from stderr, `systemMessage`, or `stopReason`. This follows the Claude Code / Codex hook contract so shared scripts work unchanged. In headless `gobot exec` a hook that needs approval fails closed (nonzero exit).

For example:

```json
{
  "hooks": [
    {
      "event": "after_edit",
      "command": ["python3", "scripts/format_changed.py"],
      "cwd": ".",
      "timeout_seconds": 30
    },
    {
      "event": "before_complete",
      "command": ["go", "test", "./pkg/agent"],
      "timeout_seconds": 300
    }
  ]
}
```

Gobot also accepts the Claude Code / Codex nested form, keyed by event name, where each `command` is a string parsed into an argv array (shell metacharacters such as `;`, `|`, `&`, `>`, `<` are rejected, and a leading `~` is expanded):

```json
{
  "hooks": {
    "UserPromptSubmit": [
      { "hooks": [ { "type": "command", "command": "codegraph prompt-hook", "timeout": 300 } ] }
    ]
  }
}
```

The supported events are `after_edit`, `before_complete`, and `user_prompt_submit`. `cwd` defaults to the project root; relative values resolve from there. A timeout of zero uses the 300-second maximum. Configuration is limited to 64 KiB, captured output to 8 KiB per run, and the session hook log to 512 KiB. Hook commands are external programs, so configure only commands you intend Gobot to run.

## Shell jobs

The `shell_job_*` tools start, poll, read, write to, stop, or list subprocesses. Commands run with pipes, not a pseudo-terminal. A background job survives request/turn cancellation; a foreground job follows request cancellation. Jobs are process-local: they stop when their session manager closes, including on CLI exit or session fork. Forks do not copy jobs.

Each job's captured log is capped at 16 MiB; reads return at most 64 KiB. Stdin writes accept at most 64 KiB, have a five-second timeout, and can be canceled. Failed or canceled writes are reported as errors with their written byte count; bytes already delivered to the child cannot be rolled back. A capped log reports that output was truncated.

## File patches and checkpoints

`apply_patch` accepts a JSON batch of create, update, and delete operations. Updates use exact `old_text`/`new_text` edits; each nonempty `old_text` must match exactly once. `expected_hash`, when supplied, is the SHA-256 of the current file. The tool rejects duplicate normalized paths and preflights the whole batch before committing.

Limits are 32 files, 4 MiB per input or result file, 16 MiB total original plus replacement content, and 4 MiB of JSON input. Each replacement is staged and renamed atomically, but the multi-file batch is not crash-atomic. If a commit fails, rollback is best effort: Gobot restores only targets still matching the state it wrote and refuses to overwrite a target changed by someone else.

Workspace checkpoints have tighter capture limits: 1 MiB per file, 4 MiB total, and 32 files. A patch can therefore be valid while exceeding what the checkpoint can capture. `/undo` restores only captured supported file-edit targets and refuses to overwrite a target changed since capture. It is not a general undo for shell commands, Git operations, or other external effects.

## Fork a session

Use `/fork [label]` to create and switch to a separate session based on the current conversation. The fork preserves the complete conversation, including reasoning, assistant tool calls, their matching results, and artifact references. It rejects incomplete or out-of-order call/result groups rather than dropping part of the history.

The child gets a new ID and private directory. It copies the session prompt, pins, tool profile, durable task state, and bounded regular artifact files. Artifact IDs stay stable so copied history can still read or search them. The parent's transcript and state are not changed. Labels accept letters, digits, spaces, underscores, and hyphens; path separators and traversal labels are rejected.

The fork does not copy process-local shell jobs, model KV cache, workspace checkpoint pointers, hook run logs, or terminal input history. Switching to the fork closes the old session's job manager, which stops its jobs; the child starts with fresh runtime metrics and an empty job manager. Artifact and state copies are bounded (16 MiB per copied state file, 32 MiB per artifact, 128 MiB total artifacts) and reject symlinks. Running task and step states are reset to pending in the child. Fork creation is staged in a temporary directory; a failed operation removes that temporary directory.

## Create a Git worktree

Use `/worktree <path>` for a detached worktree at the current `HEAD`, `/worktree <path> <branch>` for an existing local branch, or `/worktree <path> --new <branch>` to create a branch from the current `HEAD`. Branch creation is explicit. Quote paths containing spaces, for example `/worktree "../my worktree"`. Relative paths resolve from the repository root.

The target path must not exist, must have an existing parent directory, and must be outside the current worktree. A branch already checked out in another worktree is rejected. The operation uses local Git state only; it does not fetch, merge, or copy the parent's dirty tracked or untracked changes. Gobot prints the new location and a `cd` command and does not change the current process directory or switch the active session. Interrupted cleanup uses ordinary Git worktree removal and reports any path or branch it cannot safely remove.

## Steering and canceling an active turn

In an interactive terminal, type and submit prompts while generation is running to queue them for the next safe point. The queue is FIFO, bounded to 16 inputs and 1 MiB total, and consumed only between complete tool-call/result batches after those messages are persisted. Inspection commands (`/diff`, `/context`, `/status`, `/pins`, and `/tools`) and context pin commands run at those safe points too. If the turn ends or is canceled before input reaches a safe point, the remaining submitted inputs are returned to the prompt to start or issue after the active turn. An unsubmitted draft stays in the editor.

Ctrl+C during generation cancels the active turn and preserves session history. Ctrl+C at an idle prompt follows the two-press exit behavior in [terminal.md](terminal.md). Approval prompts pause terminal editing and use the same input reader. Cancellation does not undo tool side effects that already occurred.

## Headless `gobot exec`

Headless Fusion orchestration is explicitly enabled with `gobot exec --fusion`.
It uses the configured Fusion orchestrator and worker providers; without the
flag, the ordinary local model path remains active. See [terminal.md](terminal.md#fusion-mode)
for the required endpoint, model, context-length, and optional API-key variables.

`gobot exec --output json` writes one JSON result to stdout. `--output stream-json` writes newline-delimited JSON (JSONL) events, including LLM chunk events and a final turn-complete or error event; this is the default. Diagnostic and tool output is redirected to stderr in these machine-readable formats so stdout remains parseable. `--output text` streams visible model content to stdout and writes errors to stderr.

Successful execution exits zero. Failed, blocked, needs-input, and canceled outcomes exit nonzero. JSON results and stream error events carry the durable status; needs-input outcomes include the structured question. The direct legacy permission-denial error exits 2; other execution failures, including denied tools reported as failed tasks, exit 1. Headless mode cannot answer `ask_user`, and approvals requiring an interactive response fail closed.

For deterministic model-free checks of the CLI output contract and headless outcomes, run `go test ./cmd/gobot`. The shared task-state and loop outcome tests are in `go test ./pkg/agent`. `go test ./...` runs all Go package tests. These tests do not measure live model behavior or performance.

## Model output streaming

When the Go client is given a delta callback, it requests streaming and delivers display-safe content and reasoning fragments separately. Reasoning remains separate from user-visible content. Some external providers return native protocol text that the Go client buffers until it can safely parse it, so those fragments may not appear incrementally. A partial stream is for display only: tool calls are taken from the completed canonical response, then validated by the normal protocol parser and tool registry before execution. Do not execute a tool from a streamed fragment or infer a tool call from bare JSON, examples, or an incomplete protocol block.

The server filters protocol-bearing output while generation is in progress. Ordinary text can stream before generation ends; tool-shaped output and unclosed reasoning may remain buffered until final parsing. Once streaming has begun, a transport failure is returned rather than retried as a second generation. The transport requires a complete stream terminator. Streaming tests exercise the stubbed protocol path; they do not establish live MLX model behavior or performance.

 ## Micro-model auxiliary endpoints
 
 Four high-frequency auxiliary jobs — routing, safety screening, log reduction, and context compaction — can run on a cheap micro model (for example Gemma-4-2B) instead of the main model. `~/.gobot/models.json` configures them. A shared `micro` block backs all four slots; a per-role block (`reducer`, `router`, `safety`, `compactor`) overrides it when one role needs its own endpoint. A role with no dedicated block falls back to `micro`; with neither configured, the role uses the main model.
 
 ```jsonc
 {
   "micro": {
     "endpoint": "http://localhost:11434/v1",
     "model": "broadcom/gemma-4-e2b",
     "context_length": 262144
   }
 }
 ```
 
 The micro endpoint may be a different host and port than the main model — that is the point. Credentials are never stored in the file; they come from `GOBOT_MICRO_API_KEY`, `GOBOT_ROUTER_API_KEY`, `GOBOT_SAFETY_API_KEY`, `GOBOT_REDUCER_API_KEY`, or `GOBOT_COMPACTOR_API_KEY` (a per-role key overrides the micro key). An endpoint block requires a positive `context_length`; a partial block is an error, not a silent fallback.
 
 Each auxiliary request is single-shot and sends no tool schemas, because small models collapse under the large tool-schema session prompt. Requests carry an `X-Gobot-Slot` header (the role name) so the server keeps one persistent KV cache per slot; a slot miss is a normal cold prefill, not an error. Micro output is advisory: the safety YES/NO and router label gate but never authorize, and the security guard stays authoritative.
 
## Review map

Each feature was implemented in a Luna High session and checked by the main model. Functional commits include:

| Feature | Initial commits |
| --- | --- |
| Managed shell jobs | `ba2e6cf` |
| Transactional multi-file patches and checkpoints | `c0138be`, `73be94e` |
| Durable outcomes and structured questions | `e055681`, `dcccdb6` |
| Context pins, Gemma/Mellum compact profiles, telemetry | `85cd2ab` |
| Session inspection commands | `8616abc` |
| Lifecycle hooks | `d4efb83` |
| Conversation forks and Git worktrees | `e7e6c1e`, `b9d29c1` |
| Go/server streaming | `4dc97de`, `cf01983` |
| Active-turn steering and cancellation | `d69789e` |
| Headless outcomes and output | `109e281` |

Subsequent narrow commits cover review findings, protocol fixtures, cancellation, and streaming completion latency. See [verification and live measurements](harness-verification-2026-10-22.md) for the checked routes and limits.
