# Task 02 — Make `RepairToolCallArguments` real or delete it

**Type:** correctness
**Priority:** first — lowest risk, no structural churn

## Problem (verified this session)

`RepairToolCallArguments` is a no-op, but it is called as though it repairs:

```go
// pkg/agent/utils.go:832
func RepairToolCallArguments(raw string) string { return raw }
```

```go
// pkg/agent/executor.go:27
rawArgs := RepairToolCallArguments(toolCall.Function.Arguments)
```

The real repair was moved ad hoc into the ReAct loop, where it destructively stitches payloads:

```go
// pkg/agent/react_loop.go:179-183
if err := json.Unmarshal([]byte(tc.Function.Arguments), &testObj); err != nil {
    tail := assistantMsg.Content
    tail = strings.ReplaceAll(tail, "<|channel>thought", "")
    tail = strings.ReplaceAll(tail, "<channel|>", "")
    tc.Function.Arguments += tail
```

Consequences:
- The assistant's **entire user-visible `Content`** is appended into the first broken call and then blanked — model output shown to the user is destroyed.
- Only the first broken call is touched; remaining calls are left unrepaired.
- The stitched JSON is **never re-validated**, so garbage becomes an executable tool call.
- This violates the repo invariant that *only a complete, valid, explicit protocol block may become a tool call*.

## What to do

1. Decide one policy and make it single-sourced:
   - **Preferred:** implement real repair in `RepairToolCallArguments` — balanced-brace/quote completion that returns `(repaired string, ok bool)`; callers must treat `!ok` as an inert call, never as executable input.
   - **Alternative:** delete the function entirely and validate strictly — any call whose arguments do not unmarshal is rejected with a tool error and the assistant `Content` is preserved verbatim.
2. Remove the destructive block in `react_loop.go` (~174-190) and route whatever remains through the single helper.
3. Preserve `assistantMsg.Content` in every path. Stripping protocol tags from content is `CleanModelResponseContent`'s job only — do not run broad tag/regex cleanup over code or tool arguments.
4. Re-validate after repair: a repaired argument string must unmarshal into the tool's declared schema before execution.

## Files/Areas

- `pkg/agent/utils.go` — `RepairToolCallArguments` (:832), `GetToolCallSignature` (:824, dead)
- `pkg/agent/executor.go` — call site (:27)
- `pkg/agent/react_loop.go` — stitch block (:174-190)
- Tests: new focused table test in `pkg/agent/` plus `pkg/agent/protocol_parser_test.go`

## Key points

- Truncated/malformed protocol blocks must stay **inert** — the audit's finding is that they currently become executable.
- Do not convert tool results into user messages or discard assistant calls.
- Keep `reasoning_content` separate from user-visible content.
- If you delete the function, also delete the dead `GetToolCallSignature` (:824) — it has no non-test callers and duplicates `toolCallSignature` (`react_loop.go:35`).

## Done When

- [ ] No path can execute tool arguments that failed validation.
- [ ] A test asserts assistant `Content` survives a malformed tool call.
- [ ] A test asserts a repaired argument string is re-validated before execution.
- [ ] No destructive `Content`-into-`Arguments` append remains.
- [ ] `go build ./cmd/gobot` clean; `go test ./pkg/agent` green.
