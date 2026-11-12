# Task 09a — `cmd/gobot` terminal / interactive layer

**Type:** duplication + correctness
**Audit coverage:** 8 of 9 files. `terminal_editor.go` lines 48–240, the `streamDecoder` key table, and `docs/terminal.md` were **not reached** — re-audit those before acting on anything in the editor's first 240 lines.

## Duplicated code

| Duplication | Where |
| --- | --- |
| Identical LF/CR line-strip fallback in both non-tty paths | `terminal_editor.go:494` |
| Raw-mode re-entry block (`MakeRaw` + `enableTerminalOutputProcessing` + `enableBracketedPaste` + prompt) copy-pasted 3× | `terminal_editor.go:613` |
| Ctrl+C double-press 2 s window implemented twice over one shared global | `terminal_editor.go:390` |
| Approval prompt exists twice: live printf layout vs hand-rebuilt line list for clearing | `terminal_editor.go:597` |
| Search label `(reverse-i-search)\`…': ` constructed twice | `terminal_editor.go:799` |
| Width-accumulation loop duplicated 3× (viewport vs clip vs total) | `terminal_editor.go:846` |
| Line-clear sequences emitted independently by spinner and editor prompt | `terminal.go:120` |
| Private temp-file + 0600 + atomic-rename pattern duplicated | `terminal_history.go:215` |
| Same dir `MkdirAll(0700)` twice in one file | `terminal_history.go:252` |
| Key dispatch split across three layers (decoder kinds, outer pre-dispatch, `handle`/`handleSearch`) | `terminal_editor.go:620` |
| Dead `case "ctrl_g":` in `handle()` while the real handler sits in the outer loop | `terminal_editor.go:388` |
| Context-budget reserve math duplicated between queue path and question path | `interactive_run.go:212` |
| tty-interactive gate computed twice | `interactive_run.go:146` |
| `estimateContextTokens` re-implements `pkg/context` estimation with a different formula | `terminal.go:88` |

## Functional flaws

- **UTF-8 splitting**: `commandArgument` mixes byte offsets from `strings.Fields` with `leading`; a mismatched `commandView` splits UTF-8 and `DecodeRuneInString` returns `RuneError` — `terminal_actions.go:66`
- **ASCII-only fence parsing**: byte-indexes lines (`rune(line[spaces])`, `TrimLeft(...)[:1]`) — `terminal_clipboard.go:32`
- **Under-reported context**: `estimateContextTokens` counts only Role+Content bytes, ignoring tool calls, reasoning and tool schemas, so `/context` and the spinner under-report against the invariant — `terminal.go:91`
- **Wrong timeout message**: context timeout is 7 minutes but the user-facing text says 3 minutes — `terminal.go:84`
- **Global state**: Ctrl+C exit window is package-global, shared by every editor and both dispatch paths — `terminal.go:24`
- **Ctrl+D inside a bracketed paste exits the CLI** instead of ending the paste — `terminal_editor.go:318`
- **No redraw while `e.inPaste`**: large pastes show nothing until `paste_end`, and a missing `paste_end` wedges the prompt with no escape besides exit — `terminal_editor.go:703`
- **Ctrl+C mid-turn drops pasted-run markers**, so the restored draft re-renders collapsed paste as literal newlines — `interactive_run.go:57`
- **Ctrl+D/EOF discards the draft** (returns `""`), unlike the cancel path — `terminal_editor.go:690`
- **`/last` reads a whole artifact into a string with no size cap** — `terminal_last.go:47`
- **`SetDraft` is unbounded** while `QueueInput` caps at 1 MiB — `turn_controller.go:61`
- **Sole-writer violation**: `AtSafePoint` executes slash commands against the loop's `lctx` from inside the safe point, letting command handlers write canonical history beside the loop — `turn_controller.go:118`
- **Pointer comparison defeats a guard**: `fusionTransitionLoop` compares `LoopContext` pointers; a per-turn loop copy defeats it and can drop a queued `/fusion` — `turn_controller.go:93`
- **Mutex held across disk I/O**: `remember()` holds the mutex across flock plus disk I/O on the submit path — `terminal_history.go:95`
- **`writeEntries` silently drops oldest entries** to fit the byte budget, so in-memory navigation can exceed on-disk content — `terminal_history.go:203`
- **Caret drift**: viewport cursor ignores the chosen start column, and `runeWidth` treats every rune ≥U+1F300 as width 2 — `terminal_editor.go:803`
- **Stale lines on screen**: `clearApprovalPrompt` row math depends on a hand-copied prompt layout — `terminal_editor.go:752`
- **Output interleaving**: `OnDelta` writes stdout while the editor prompt redraws the same line — `interactive_run.go:31`

**Checked clean:** history is never written after a read/parse failure (`terminal_history.go:107`), bounds are enforced, `GOBOT_HISTORY=0` keeps in-memory navigation. No `CycleMode` consumer beyond `terminal_editor.go:633`, though mode *display* is coupled at `terminal_editor.go:541`.

## Top 5 fixes by impact

1. Move queued slash-command execution out of `AtSafePoint` so only the loop writes canonical history — `turn_controller.go:118`
2. Unify Ctrl+C / Ctrl+D / paste-end semantics and make the exit window per-editor state — `terminal_editor.go:318`
3. Fix `commandArgument` to decode at rune boundaries and validate the separator — `terminal_actions.go:66`
4. Single source of truth for the approval prompt text and one width/clip helper — `terminal_editor.go:744`
5. Cap `/last` artifact reads and bound `SetDraft` to the queue's 1 MiB — `terminal_last.go:47`

## Key points

- Persistent prompt history is **user input only**; a corrupt or unreadable history file must remain **untouched**; keep it bounded, atomic and private.
- Keep `docs/terminal.md` aligned with actual key and command behaviour — it was not read during this audit, so verify before editing keys.
- Preserve exact submitted text; never add assistant output or tool results to history.
- Ctrl+C cancels the turn while preserving session history; unconsumed queued input returns to the prompt.

## Done When

- [ ] Only the loop writes canonical history; a test asserts a queued slash command cannot write history from inside `AtSafePoint`.
- [ ] No byte-offset UTF-8 splitting remains in the terminal layer; tests use multi-byte and wide input.
- [ ] Ctrl+C / Ctrl+D / paste-end have one coherent policy and per-editor state.
- [ ] `/last` reads are bounded; `SetDraft` is capped at 1 MiB.
- [ ] `docs/terminal.md` matches implemented behaviour.
- [ ] `go build ./cmd/gobot` clean; `go test ./cmd/gobot` green.
