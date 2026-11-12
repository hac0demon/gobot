# Task 06 — ObservationPack: pass-by-reference + excerpts

**Type:** feature completion
**Depends on:** nothing (independent of tasks 01–05)

## Target behaviour

Large tool outputs are sent in full for the first two model requests, then archived on disk. On later rounds the harness replaces the payload with a stable short handle plus a **first/last** excerpt, so the agent pages specific chunks back instead of re-sending the whole log.

## What exists today (verified this session)

| Sub-part | State | Evidence |
| --- | --- | --- |
| Archive full output to disk | **done** | `executor.go:135-141` → `ArtifactStore.Save(toolCall.ID, toolName, status, []byte(fullOutput))`; immutable per-session store `pkg/agent/artifacts.go:43` |
| Page chunks back | **done** | `pkg/tools/artifact_tools.go` → `read_tool_artifact`, `search_tool_artifact` |
| Machine-readable outcome | **done** | `outcome.Artifact` / `outcome.Truncated` (`executor.go:142-145`) |
| "Full for first two requests" | **missing** | truncation fires at `executor.go:126` on the *first* round via `maxToolOutputBytes` (`executor.go:14` = 6000) |
| First/last excerpt | **missing** | `formatArtifactPreview` (`executor.go:161`) uses `boundedUTF8Preview` = **head only**; the tail — where build/test failures live — is dropped |
| Stable short handle (`H-12`) | **missing** | handle is the raw tool-call ID, emitted as `artifact %q` (`executor.go:163`) |
| Scoped to build/test logs | **missing** | the 6000-byte cap applies to every tool indiscriminately |

## What to do

1. **Two-round grace.** Track, per session, how many model requests have already consumed each tool result. Emit the full output for the first two requests, then swap to handle + excerpt. This state must live with the other per-session tool state and must survive loop copies.
2. **Head + tail excerpt.** Replace `boundedUTF8Preview` with a head/tail splitter that keeps both ends of the output and a byte-count marker between them. It must be rune-safe (no split multi-byte characters) and must never emit a fragment smaller than the marker it adds.
3. **Stable short handle.** Mint a short session-scoped handle (e.g. `H-12`) at `ArtifactStore.Save` time, persist it in `ArtifactMetadata`, resolve it back to the artifact in `read_tool_artifact`/`search_tool_artifact`, and keep accepting the legacy full tool-call ID so existing sessions still page. Validate handles with the existing `validArtifactID`/`artifactPartRE` (`artifacts.go:15,135`) — never let a handle escape the session directory.
4. **Scope the cap.** Apply the large-output policy to genuinely bulky producers (terminal/build/test/search) instead of every tool, so small results like a successful `write_file` confirmation are never truncated.

## Files/Areas

- `pkg/agent/executor.go` — `maxToolOutputBytes` (:14), truncation branch (:126-145), `formatArtifactPreview` (:161)
- `pkg/agent/artifacts.go` — `ArtifactMetadata` (:18), `Save` (:43), `Open` (:95), `validArtifactID` (:135)
- `pkg/tools/artifact_tools.go` — handle resolution and paging
- `pkg/agent/utils.go` — `boundedUTF8Preview`
- Tests: `pkg/agent/artifacts_test.go`, `pkg/tools/artifact_tools_test.go`, `pkg/agent/executor_context_test.go`

## Key points

- The full output must remain recoverable; never trade old results for destructive blanket truncation.
- The handle must be stable across turns and across a session fork (forks preserve stable artifact IDs).
- Do not put ANSI/progress text into the previewed payload — headless JSON output must stay parseable.
- If artifact storage fails (`storeErr`), the current fallback path must keep working; a missing handle must degrade to inline truncation, not to a dangling reference.

## Done When

- [ ] A >6 KiB tool result is delivered in full on requests 1 and 2, then replaced by handle + head/tail excerpt from request 3.
- [ ] Excerpt contains verbatim first **and** last lines; a test asserts the tail of a synthetic build log survives.
- [ ] Handle is short, stable, session-scoped, path-traversal-safe; legacy tool-call IDs still resolve.
- [ ] `read_tool_artifact` pages any range of the archived original byte-for-byte.
- [ ] Small tool outputs are no longer truncated.
- [ ] `go build ./cmd/gobot` clean; `go test ./pkg/agent ./pkg/tools` green.
