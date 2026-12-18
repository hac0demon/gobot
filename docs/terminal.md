# Terminal input

Gobot's interactive terminal uses an editable prompt. The input editor supports
Unicode text, cursor movement, bracketed paste, and multiline drafts.

## Editing and submission

| Key | Action |
| --- | --- |
| Enter | Submit the current draft. |
| Ctrl+J | Insert a newline into the draft. |
| Left / Right, Home / End | Move the cursor. |
| Ctrl+A / Ctrl+E | Move to the beginning / end of the draft. |
| Backspace / Delete | Remove text next to the cursor. |
| Ctrl+W | Delete the word before the cursor. |
| Ctrl+U / Ctrl+K | Delete from the cursor to the beginning / end of the draft. |
| Up / Down | Recall the previous or next submitted prompt. |
| Ctrl+R | Search submitted prompts in reverse order. Press Ctrl+R again to find an older match. Enter accepts the match into the editor; it does not submit it. Escape restores the draft that was present when search began. |
| Ctrl+G | In an interactive terminal, edit the current draft in $VISUAL, falling back to $EDITOR. The edited text returns to the prompt and still needs Enter to submit. |
| Shift+Tab | Cycle the security mode. |
| Ctrl+D | On an empty draft, exit the interactive prompt; on a non-empty draft it forward-deletes the character under the cursor (no-op at end of line) without exiting, so the draft is never lost. |
| Ctrl+C during a turn | Cancel the active turn; session history is preserved. |
| Ctrl+C at an idle prompt | First press displays an exit hint; press again within two seconds to exit. |

Bracketed paste preserves spaces and tabs, and normalizes pasted CRLF line
endings to LF. The prompt shortens the on-screen display of large or multiline
pasted sections while editing. Enter submits the draft; pasted line breaks do
not submit it.

## Prompt commands

| Command | Action |
| --- | --- |
| /edit [text] | In an interactive terminal, open text as a draft in $VISUAL or $EDITOR (empty when omitted). Return to the prompt with the result; press Enter to submit. |
| /copy | Copy the latest assistant visible content. |
| /copy code | Copy the last fenced code block in the latest assistant visible content. |
| /last | Page through the full latest tool result. When the result is stored as an artifact, /last streams its full contents into the configured pager. |
| /diff | Show bounded staged and unstaged unified diffs, untracked paths, and the latest captured checkpoint status. |
| /context | Show estimated context token parts, selected tool schema cost, and the last selected attachments. |
| /status | Show durable task state, actual model usage/cache metrics, shell job counts, and shell sandbox policy. |
| /cache | Report actual prompt-cache reuse and whether the request prefix stayed stable. |
| /fusion on\|off\|status | Explicitly enable or disable Fusion mode for this session, or inspect provider and delegated-task status. |
| /orchestrator on\|off\|status | Alias for `/fusion`; enables, disables, or reports orchestrator mode. |
| /pin @path[:Lstart-Lend] | Persist a workspace file or line range as context. Paths with spaces can be quoted, for example `@"src/my file.go":L4-L20`. |
| /unpin @path[:Lstart-Lend] | Remove a pinned context file or range. |
| /pins | List persistent context pins. |
| /tools [full\|compact\|enable NAME\|list] | Select the tool schema profile or inspect registered tools. New sessions begin in full mode. |
| /thinking [level\|list] | Show or set the model thinking level offered by the connected provider. |
| /fork [label] | Create and switch to a child session with copied history and supported durable session state. The old session's shell jobs stop; the child starts with fresh runtime metrics and jobs. |
| /worktree <path> [branch] | Create a linked worktree at a detached HEAD or existing local branch. `/worktree <path> --new <branch>` creates a new branch. Quote paths containing spaces. The command prints a `cd` instruction and leaves the current session workspace unchanged. |

While a model turn is running, the terminal remains the only owner of stdin.
Submitted prompts are queued and consumed between complete tool-call/result
batches, after the batch is persisted. The queue is FIFO and bounded to 16
items and 1 MiB total. `/diff`, `/context`, `/status`, `/pins`, `/tools`,
`/pin`, `/unpin`, `/fusion`, `/orchestrator`, and `/cache` can run at those same safe points. If a turn ends before
queued input reaches a safe point, that input is returned to the interactive
prompt for the next turn.
An unsubmitted draft remains in the editor when the turn finishes or Ctrl+C
cancels it. Ctrl+C during a turn cancels that turn and preserves session
history; at an idle prompt it uses the two-press exit behavior above. Approval
prompts pause the editor and use that same reader.

The `ask_user` tool presents its explicit question and options in the terminal.
The answer is recorded as a user message and the same durable task resumes.
Headless `gobot exec` cannot answer questions, so it exits nonzero with the
`needs_input` status and structured question in its output.

## Model tiers and thinking levels

`~/.gobot/models.json` configures routing, default and escalation models. At
startup Gobot asks the connected provider which models it can actually serve,
and any configured tier the provider does not offer is disabled. A provider that
serves a single model uses that model for every tier, so no request is ever made
for a model it does not have.

When a tier is unavailable, Gobot deepens the thinking of the current model
instead of switching models. `/thinking list` shows the levels the provider
reports; `GOBOT_REASONING_EFFORT=low` pins the starting level. If the provider
reports no named levels, thinking-capable models are switched from off to on.

## Skills

Gobot discovers project skills under `.gobot/skills/` and global skills under
`~/.gobot/skills/`. A directory skill uses `SKILL.md`. Invoke a discovered
skill with `/name` followed by the task, or use a leading `/name` in the
prompt passed to `gobot exec --prompt`. The complete skill instructions are
included in the user turn; the available-skills catalog only lists descriptions.

For example, after installing upstream `ub-mode` as
`~/.gobot/skills/ub-mode/SKILL.md`, use `/ub-mode <task>`. Its Crapper, Dryer,
and Mutator companions are shell commands and must be installed separately.
They write quality reports and can run tests; the shell sandbox may prevent
access to tools installed outside its allowed paths. The upstream skill asks
for commits and pushes: those operations remain subject to the user's request
and Gobot's security guard. Headless execution fails closed if an operation
needs an approval it cannot request.

## Fusion mode

Fusion mode is opt-in. In an interactive session use `/fusion on` (or the
`/orchestrator on` alias) to route orchestration to the configured HTTP provider
or explicitly configured ACP adapter and expose the Fusion delegate tool;
`/fusion off` restores the ordinary local model path. `/fusion status` reports
whether the mode is active, the configured orchestrator and worker
model/endpoints, the delegated-agent sandbox, and delegated task state. API keys
are never shown. `--orchestrator` at startup and `GOBOT_ORCHESTRATOR=1` select
the same mode without a slash command; `gobot exec --fusion|--orchestrator`
does so for one headless run. See `docs/orchestrator-mode.md`.
The mode can be changed while a turn is running; queued `/fusion` commands are
recorded at the next safe point and take effect on the next turn. Any following
queued prompt remains at the prompt until that next turn starts.

Configure both OpenAI-compatible providers with these environment variables:

| Provider | Required | Optional |
| --- | --- | --- |
| HTTP orchestrator | `GOBOT_FUSION_ORCHESTRATOR_ENDPOINT`, `GOBOT_FUSION_ORCHESTRATOR_MODEL`, `GOBOT_FUSION_ORCHESTRATOR_CONTEXT_LENGTH` | `GOBOT_FUSION_ORCHESTRATOR_API_KEY` |
| ACP orchestrator | `GOBOT_FUSION_ORCHESTRATOR_ACP_COMMAND` | `GOBOT_FUSION_ORCHESTRATOR_ACP_ARGS` as a JSON string array |
| Worker | `GOBOT_FUSION_WORKER_ENDPOINT`, `GOBOT_FUSION_WORKER_MODEL`, `GOBOT_FUSION_WORKER_CONTEXT_LENGTH` | `GOBOT_FUSION_WORKER_API_KEY` |

Each Fusion role also accepts `_DIALECT` (`openai` default or `anthropic`).
ACP orchestrators and every delegated agent Gobot launches (ACP handoff,
`/claude`, `/claude-plan`, plan fallback) run under ai-jail unless
`GOBOT_AGENT_SANDBOX=0`; Gobot declares the adapter's harness, maps the hidden
adapter/interpreter/toolchain dirs, and grants that harness's filtered API hosts.
`GOBOT_AGENT_ADAPTER` selects the adapter when several are installed. See
`docs/orchestrator-mode.md` for the default argv and overrides.

The HTTP endpoint is an HTTP(S) OpenAI-compatible base URL, optionally ending
in `/v1`; context length must be a positive integer. Configure either the HTTP
or ACP orchestrator, not both. ACP commands use an executable path plus a JSON
argument array, never a shell string. Gobot does not install an ACP adapter.
ACP built-in file and shell tools run under the adapter's own permissions and
sandbox; Gobot's approval guard applies to `fusion_delegate` calls, not to
those built-in ACP tools. Configure the adapter's access independently.

Workers run serially, matching the local MLX server’s single inference worker.
Each has separate history and cannot prompt for approval. The security
mode selected when enabling Fusion applies to workers; operations needing an unanswered approval fail closed.
An original user goal over 8 KiB is rejected before delegation rather than
shortened. Worker session artifacts live under the parent session directory.

For example, install the [Codex ACP adapter](https://github.com/agentclientprotocol/codex-acp)
and configure the local Mellum route before starting the CLI:

```sh
npm install -g @agentclientprotocol/codex-acp
export GOBOT_FUSION_WORKER_ENDPOINT=http://127.0.0.1:11434/v1
export GOBOT_FUSION_WORKER_MODEL=broadcom/mellum-2.1
export GOBOT_FUSION_WORKER_CONTEXT_LENGTH=32768
export GOBOT_FUSION_ORCHESTRATOR_ACP_COMMAND=codex-acp
gobot
```

Then enter `/fusion on`. The command name must resolve to an ACP adapter on
`PATH`. This integration requires an ACP adapter; configure its arguments with
the JSON array variable above when needed.

`gobot exec --fusion` enables Fusion explicitly for one headless run. Without
that flag, CLI execution keeps using the configured default local model.
Headless mode fails closed when delegation requires an approval it cannot ask.
An interactive project approval can authorize the same delegation call in
later runs; worker operations remain independently subject to their own guard.

## Headless execution output

`gobot exec --output json` writes one JSON result to stdout.
`--output stream-json` writes newline-delimited JSON events (JSONL), including
LLM chunks and a final turn or error event. In both formats, diagnostic and
tool output is redirected to stderr so stdout remains machine-readable. The
default output format is `stream-json`; `--output text` writes visible model
content as it arrives and sends errors to stderr.

Successful execution exits zero. Failed, blocked, needs-input, and canceled
tasks exit nonzero; JSON results and stream error events include the durable
task status, and a needs-input result includes its structured question. A
direct legacy permission-denial error exits with code 2; other execution
failures, including denied tools reported as failed tasks, use code 1. Headless mode cannot answer an `ask_user` question, and security
approvals that require an interactive answer fail closed.

## Shell subprocess sandbox

Shell subprocess containment is opt-in. Start the interactive CLI with
`gobot --sandbox`, or use `gobot exec --sandbox`; set `GOBOT_SANDBOX=1` to
enable it for either mode. `--sandbox-no-network` or
`GOBOT_SANDBOX_NO_NETWORK=1` blocks network access and enables the sandbox
automatically. Network access is allowed by default when the sandbox is
enabled. These switches do not change `~/.gobot/models.json`.

The sandbox applies to Gobot's shell command tools, shell jobs, and interactive
auto-detected direct shell commands such as `git status` or `go test`.
Fusion workers inherit the same setting. Gobot reports the active sandbox
policy at startup and in interactive `/status`; headless JSON output includes
the policy too. If the sandbox runtime is unavailable or its configuration is
invalid, startup fails instead of running those subprocesses without
containment.

On macOS the implementation uses `/usr/bin/sandbox-exec` with a custom profile;
Apple considers this interface deprecated and unsupported. On Linux it uses a
root-owned `bwrap` at `/usr/bin/bwrap` or `/bin/bwrap` and requires usable user,
PID, IPC, and UTS namespaces. The network-disabled option also requires a
network namespace. Linux amd64 is supported; missing or unusable prerequisites
cause an error.

Shell processes can read the workspace and selected system/toolchain paths and
write within the workspace. Each command receives a private temporary directory
and Go caches there. The child environment is filtered, but should not be
considered a guarantee that all credentials are hidden. Go dependencies may be
downloaded again because the temporary cache is removed after each command.
Existing workspace
`.git` and `.gobot` metadata is inaccessible by default, so shell commands such
as `git status` may fail; Gobot's native Git tools run outside this boundary.
On Linux, if either metadata path does not already exist, the sandbox does not
create a placeholder and a subprocess can create that name in the workspace.

This boundary covers launched shell processes. Gobot's native file, Git,
network, MCP, and hook operations, along with ACP adapter built-in tools, are
separate execution paths and do not inherit this shell sandbox. ACP adapters
must be configured with their own permissions.

## Persistent prompt history

Submitted prompt text is stored per project in
.gobot/input_history.json. History stores only user input, never assistant
output or tool results. It preserves the submitted text's spaces, tabs, line
breaks, and Unicode; pasted CRLF line endings have already been normalized to
LF by the input editor. Blank input and an exact repeat of the immediately
previous entry are skipped.

History keeps at most 500 entries and the encoded file is capped at 512 KiB.
Entries larger than 64 KiB are omitted from history without changing the text
sent to Gobot. When JSON escaping makes the file exceed its byte budget, Gobot
drops the oldest entries until the file fits.

The history file is written atomically with mode 0600; Gobot creates the
.gobot directory with mode 0700 when needed. A per-project file lock merges
updates from concurrent Gobot processes. If the file is unreadable or corrupt,
Gobot reports the problem and leaves it untouched so it cannot silently replace
the original data.

Set GOBOT_HISTORY=0 to disable disk persistence. In that mode history
navigation remains available during the current process, and the history
subsystem does not read or create history data or lock files.

## Build and verification

From the repository root:

```sh
go build ./cmd/gobot
go run ./cmd/gobot
go test ./...
go test -race ./cmd/gobot
```

The terminal changes were manually checked in 15 PTY cases. In one check, a
200,000-character paste caused two prompt redraws. These are results from that
verification run, not a performance guarantee.
