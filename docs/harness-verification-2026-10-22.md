# Harness verification — 22 October 2026

Implemented in Luna High sessions, reviewed and checked by the main model. Functional changes and subsequent corrections are separate local Git commits. The feature guide is [harness-improvements.md](harness-improvements.md).

## Environment and deployment

- M1 Max MacBook Pro, 64 GiB unified memory, macOS 27.0.1.
- Actual launcher: `/Users/sivashkevich/moe/dflash_server.py`, which runs this checkout's `server/dflash_server.py`.
- Server restarted after reviewing the changes; final listener at verification time: PID 47119, port 11434. Log: `/Users/sivashkevich/moe/dflash_server.harness-final-20261022.log`.
- Serving environment: MLX 0.32.4, MLX-LM 0.32.2, MLX-VLM 0.7.10, TurboQuant MLX Full 0.30.0, FastAPI 0.159.1, Pydantic 2.14.1.
- Preserved tuning: `MLX_PREFIX_CACHE_BYTES=805306368`, `MLX_PREFILL_STEP_SIZE=512`, `GOBOT_EMBEDDING_GC_COLLECT=0`, `GOBOT_EMBEDDING_CLEAR_METAL_CACHE=1`.
- Live model routes: `broadcom/mellum-2.1` and `broadcom/gemma-4-26b-a4b`. Gemma 31B, Qwen weights, and embedding throughput were not measured in this verification.

## Checks

| Check | Result |
| --- | --- |
| `go build ./cmd/gobot` with output in a temporary directory | Passed |
| `go test ./...` | Passed |
| `go test -race ./cmd/gobot ./pkg/agent ./pkg/tools ./pkg/context ./pkg/tasks ./pkg/types` | Passed |
| Full Go suites in an isolated committed checkout | Passed |
| Serving Python: `python -m unittest discover -s server/tests -p 'test_*.py'` | 109 tests, passed; one opt-in smoke test skipped |
| `GOBOT_TEST_MLX=1 python -m unittest discover -s server/tests -p 'test_mlx_cache_snapshot_smoke.py'` | One real MLX cache primitive smoke test passed |
| `python3 -m unittest scripts.test_eval_local scripts.test_benchmark_server scripts.test_benchmark_embeddings scripts.test_summarize_benchmarks` | 37 tests passed |
| Real PTY checks | 15 idle-editor cases, six active-turn cases, one question-continuation case passed |
| Full headless subprocesses against a mock SSE server | Seven cases passed: text/JSON/JSONL success, JSON/JSONL needs-input, blocked, SIGINT cancellation |
| Actual interactive CLI against a mock server | Fork and quoted worktree dispatch, inspection commands, and profile switching passed |
| Real model HTTP checks | Four streaming measurements and eight protocol/recovery cases passed |
| `git diff --check` | Passed |

PTY checks cover fragmented 22 KiB and 200 KiB pastes, Unicode editing, history/draft restoration, reverse search, control sequences, external editing, EOF, idle and active Ctrl+C behavior, queue ordering, and approval input. They compare terminal state before/after, masking Darwin's transient `PENDIN` flag. The question case verifies exactly one prompt and one actual user answer, a successful second turn, and restoration of an unfinished Unicode draft.

The Go/Python shared protocol fixtures also compare incremental output with final canonical parsing at chunk widths 1, 2, 3, 7, and whole-input. Nested backtick/tilde fences, inline examples, malformed calls, quoted arguments, and unclosed reasoning remain inert as tool input. The tests that stub MLX do not establish native inference behavior; the separate live cases below exercise actual weights.

## Streaming smoke measurements

Requests were serial and used the same short prompt:

> Count from one to twenty, separated by commas. Output only the list.

Request fields: `temperature=0`, `thinking=false`, `stream=true`, `max_tokens=96`, with a fresh session ID for every request. First output means the first nonempty **content** delta, excluding the initial role event. Completion requires a finish reason and `[DONE]`.

Two requests per route were collected before and after restart. The first includes model loading and compilation; the table uses only the second, warm request. Raw records retain both.

| Route | First visible output, before → after | Content events, before → after | Output tokens, before → after | Total completion time, before → after |
| --- | --- | --- | --- | --- |
| Mellum 2.1 | 927 ms → 131 ms | 1 → 50 | 70 → 70 | 927 ms → 923 ms |
| Gemma 4 26B A4B | 806 ms → 206 ms | 1 → 20 | 40 → 70 | 806 ms → 1,162 ms |

These measurements establish that text arrives during generation. They are one warm sample per route, not a throughput or quality study. Gemma alternated between word and numeric lists despite temperature zero, so its output lengths differ. Its longer final completion time cannot be compared directly with the shorter baseline response. Native warm decode metadata was about 88 tokens/s for Mellum in both runs, and 63 versus 69 tokens/s for Gemma on different outputs; this is insufficient to claim a decode speed gain. Host load, thermals, and model loading were not controlled as a laboratory benchmark.

The review also removed a fixed completion polling delay from the first streaming implementation. The final handoff wakes its async consumer on tokens and completion while preserving the bounded queue, FIFO tail, and native worker lease.

Raw records: [before](benchmarks/harness-2026-10-22/streaming-before.json), [after](benchmarks/harness-2026-10-22/streaming-after.json).

## Live protocol and recovery cases

1. Mellum emits a native `lookup_code` call with valid JSON arguments; replaying its linked tool result returns `HARNESS-731`.
2. Gemma passes the same native-call and linked-history round trip.
3. Gemma truncated explicit thinking stays in reasoning, with empty visible content and a `length` finish.
4. The buffered Gemma route passes the same truncated-thinking contract.
5. Gemma completes a thought and returns its visible answer separately.
6. Disconnecting during Mellum generation is followed immediately by a successful request on the serialized worker.
7. Gemma accepts tool-result history with thinking enabled and a token-limited finish.
8. The same thinking-enabled history completes and returns the fixture code. The model may close an empty thought; nonempty reasoning is not required for every request.

No shell command or file mutation from model output was executed in these live fixtures. The synthetic tool result was supplied by the checker. [Recorded outcomes and metadata](benchmarks/harness-2026-10-22/native-checks.json) omit generated reasoning text and retain its character count.

A real truncated-thinking case exposed visible reasoning leakage during review; the Go/Python canonical parsers and shared fixtures were corrected before the final server restart. This was checked in both response modes.

## Limits

Full tool schemas remain the default; compact Gemma/Mellum profiles are explicit opt-in through `/tools compact`. The documented schema reduction is a fixture estimate, not an inference speed or quality result. These short prompts did not establish cache hits: Mellum reported non-reusable prefixes and this Gemma speculative route reported unsupported prefix reuse. The opt-in MLX primitive smoke test does not establish route-level cache eligibility.

The external-provider Go transport can buffer raw native protocol text until it is safe to parse. Worktree creation prints a location and `cd` instruction; it leaves the active workspace in place. Session forks stop the old session's managed jobs and do not clone jobs, KV caches, or checkpoint pointers. Multi-file patch rollback is bounded and best effort, not crash-atomic.
