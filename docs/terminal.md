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
| Ctrl+D | Exit the interactive prompt. |
| Ctrl+C twice within two seconds | Exit. The first press displays an exit hint. |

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
