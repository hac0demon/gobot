# Task 10 — `pkg/tools`: collapse the duplicated edit/parse stack and fix failure-as-success

**Type:** duplication + correctness + security
**Depends on:** nothing, but **coordinate with task 06** — both touch the truncation/preview path.

## ⚠️ Line numbers drift

`pkg/tools/dev_tools.go` grew **431 → 505 lines during this session** while it was being audited. The numbers below are the **current working-tree** positions and were re-verified against `file_structure`; re-check again before editing.

## Confirmed duplication (verified this session)

1. **Two tools claim the same name `modify_file_regex`.** Both verified verbatim:
   - `dev_tools.go:132` — `func (t *RegexEditTool) Name() string { return "modify_file_regex" }`
   - `file_tools.go:155` — `func (t *ModifyFileRegexTool) Name() string { return "modify_file_regex" }`
2. **The registry silently overwrites.** `registerEntry` (`registry.go:54-63`) does `r.entries[name] = entry` and replaces the definition in place — last registration wins, no error. That is what masks the collision.
3. **`ModifyFileRegexTool` is never registered.** `default.go:37` registers `&RegexEditTool{}`. The `file_tools.go` copy is a dead edit path with an **incompatible contract**: it returns a nil error on no-match where `RegexEditTool` errors.
4. **`BatchWriteFilesTool` is dead.** Declared at `dev_tools.go:16` with `Name()`/`IsDangerous()` at `:198`/`:199` but **no `Execute`**, and not registered — `FileWriteTools` already provides `batch_write_files` via `RegisterMulti` (`default.go:19`).
5. **Two editing engines with different semantics.** `code_editor` `replace_chunk` (`dev_tools.go:116`) does first-match `strings.Replace(..., 1)` with CRLF→LF normalization (`:109`) and no uniqueness preflight, while `apply_patch.go:240` does unique-match editing **plus** containment/symlink preflight (`:258`).
6. **Argument repair re-implemented four times**: `SanitizeJSONRawArgs` (`dev_tools.go:252`), `extractSingleFilePayload` (`:343`), `ParseBatchWriteArgs` (`:412`), `ParseToolArgs` (`file_tools.go:46`). Path-alias mapping is also duplicated (`FilePayload.UnmarshalJSON` `:322` vs `extractPathFromMap` `file_tools.go:81`).
7. **Bounded paging helpers already exist** and are shared by the artifact and shell-job readers (`artifact_tools.go:188`), yet every file tool uses raw `os.ReadFile`.

## Confirmed functional flaws (verified this session)

| Flaw | Where |
| --- | --- |
| Sandbox confines **shell only** — `code_editor`/`write_file`/`curl` still write freely | `default.go:16,31` attach sandbox to `RunTerminalCommandTool`/`ShellExecTool` only |
| No workspace containment, no symlink refusal on any write path | `dev_tools.go:93` (`code_editor`), `:472` (`write_file`/`batch_write_files`), `web_tools.go:290` (`curl`) |
| Unbounded read, full-file dump when `start`/`end` omitted | `dev_tools.go:90` (`code_editor` read), `file_tools.go:105` (`read_local_file`) |
| Failures returned as **nil-error** text | `dev_tools.go:487` batch "Tool Execution Warning", `file_tools.go:105`/`:270`, `sys_tools.go:174`, `data_tools.go:56`, `web_tools.go:290` |
| `os.MkdirAll` error discarded (`_ =`) | `dev_tools.go:472` |
| `execute()` ignores `ctx` — cancellation cannot stop a batch write | `dev_tools.go:454` |
| Partial commit, no preflight/rollback | `dev_tools.go:454` |
| ANSI progress to **stdout** corrupts `--output json` | `dev_tools.go:96`, `:121` |
| Forced `0644` drops original file mode (`apply_patch` preserves it) | `dev_tools.go:130` |
| `search_grep` reports invalid regex / permission errors as "No matches found." | `search_tools.go:218` |
| `search_grep` fallback reads every file unbounded, no skip list | `search_tools.go:236` |
| `fuzzy_find` runs `find .` ignoring `args.Path`, swallows process errors | `search_tools.go:342` |
| Web tools: no scheme/host allowlist, default client follows redirects (SSRF), unbounded `io.ReadAll` | `web_tools.go:75`/`:134`/`:196` |
| `git_commit` runs in process cwd with `-a`, no workspace-root check | `git.go:146` |
| `discover_tools` action=list serializes every registered schema unbounded | `profiles.go:283` |

## What to do

1. **Containment first (security).** Reuse the `apply_patch` preflight (`apply_patch.go:258`) for `code_editor`, `write_file`, `batch_write_files` and `curl`: workspace containment + symlink refusal. Today the sandbox gives a false sense of confinement.
2. **Delete the dead stack.** Remove `ModifyFileRegexTool` and `BatchWriteFilesTool`. Make `registerEntry` **reject** duplicate names instead of overwriting, so this class of bug cannot return.
3. **One editing engine.** Route all edits through the `apply_patch` unique-match preflight; make `replace_chunk` either delegate to it or adopt its uniqueness + mode-preserving semantics.
4. **One argument parser.** Collapse the four repair implementations into a single normalizer; delete `extractSingleFilePayload`'s regex-slicing fabrication and the debug trace leakage into tool results.
5. **Failure must be an error.** Convert failure-as-success across the dev/file/sys/web/data tools so the agent can distinguish success from failure.
6. **Bound every read.** Use the existing paging helpers instead of raw `os.ReadFile`.
7. **Stop writing ANSI to stdout.** Route progress through the emitter/UI so headless JSON stays parseable.
8. **Honour `ctx`** in batch writes; preflight all targets before committing any.

## Files/Areas

`pkg/tools/{dev_tools,file_tools,apply_patch,search_tools,sys_tools,web_tools,data_tools,git,registry,default,profiles}.go`

## Key points

- Do not bypass the registry or security guard to make a test pass.
- Keep tool results linked to their originating call.
- Never blanket `git restore`/`reset`/`clean` to recover from a failed edit.
- `IsDangerous` must be correct **per registered tool**, not per tool group — `FileWriteTools.IsDangerous(toolName)` (`dev_tools.go:203`) returns `true` for everything, but task 04 depends on PLAN-mode seeing the real per-tool set.

## Done When

- [ ] No duplicate tool name can register silently; a test asserts the collision is rejected.
- [ ] `ModifyFileRegexTool` and `BatchWriteFilesTool` are gone; `go build ./cmd/gobot` clean.
- [ ] All write paths refuse targets outside the workspace and reject symlink escapes; tests cover both.
- [ ] All reads are bounded; large reads page via artifacts.
- [ ] No tool returns a failure as a nil-error success.
- [ ] `gobot exec --output json` output parses as JSON with no ANSI contamination.
- [ ] `go test ./pkg/tools ./cmd/gobot` green.
