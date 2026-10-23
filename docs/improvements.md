# Implementation and review record

This records the implementation and review work committed since `9be64d1`. It describes code and test evidence, not measured performance.

| Area | Commits | Implementation and evidence |
|---|---|---|
| Tool artifacts, registry replacement, and typed outcomes | `3d31182`, `1e2a443`, `f9458dd`, `567f3fb` | Per-session bounded tool artifacts and retrieval; terminal failures preserve output; loops observe typed outcomes and bound recovery. Focused artifact, tool, and loop tests. |
| Agent protocol parsing and model profiles | `1bc2df6`, `773b5e5`, `f6bb4f6`, `3c8b3e2`, `e9c4de1`, `cfebcff`, `006843c` | Gemma and Mellum tool history, Qwen native tool-call parsing, schema-aware argument typing, request-specific Qwen controls, and reasoning-boundary handling at server endpoints. Go and Python protocol corpus tests. |
| Security, recovery, and file edits | `56bace4`, `b3aa559`, `f8116dc` | Read-only command checks and approval, scoped checkpoint restore, canonical JSON preservation, and surfaced regex-edit errors. Focused security, checkpoint, and tool tests. |
| History, request identity, and CLI behavior | `84f6c5e`, `9bba60e`, `52df6e9`, `1c602da`, `db0aaae`, `763e5a9` | Context archival and compaction, headless permissions, request identity routing, generated agent instructions, prompt migration, and updated repository agent guidance. Context, CLI, and protocol tests. |
| Versioned server, runtime ownership, and prefix snapshots | `c0b68aa`, `2626c7d`, `3bb8b1e`, `989113c`, `3101c42` | Versioned server entry, serialized native work, bounded cache ownership, disconnect cancellation, and detached Mellum prompt snapshots with exact consumed-token boundaries. Runtime, protocol, endpoint, and snapshot tests. |
| MTP request controls and native speculation statistics | `0e0e80a` | Validated MTP draft block-size requests and native per-request statistics using MLX-VLM's installed snapshot/diff helpers. Focused helper and endpoint tests; native stats API checked with fake counters without loading weights. |
| Local evaluation and guarded launcher | `8cb5c8e`, `f15bd0c` | Opt-in OpenAI-compatible evaluation and dry-run-first launcher installer. The evaluator has six passing mock HTTP tests; launcher tests use temporary targets. |
| Local benchmark capture and embedding semantics | `8a9b472`, `859924a`, `6dc09ff`, `e5e451f`, `fde72f1` | Reproducible generation core/cache workloads, guarded MTP block-size-1 behavior, embedding batch/invariance workloads, and updated embedding semantics. Six embedding JSONL files are gzip archived; the report summarizes vectors by logical `.jsonl` name. |

The final benchmark pass reran `go test ./...` successfully. The server Python suite ran 91 tests: 90 passed and one opt-in test was skipped. The benchmark runner/report subset passed 31 tests, including nine summarizer tests, and the local evaluator's six tests passed. Earlier implementation checks also passed `go test -race ./pkg/agent ./pkg/tools` and a separate native MLX snapshot smoke check without loading model weights. Current local measurements and their scope are in the [M1 Max benchmark report](../benchmarks/2026-10-22-m1-max/README.md), [generated summary](../benchmarks/2026-10-22-m1-max/summary.json), and [run provenance](../benchmarks/2026-10-22-m1-max/runs.json).

## M1 Max scope and limits

The work targets the existing MLX server and local model protocols on Apple Silicon, including M1 Max workflows. It covers server lifecycle, bounded cache ownership, request and history handling, agent protocol compatibility, evaluation tooling, and repeatable local benchmark capture. It adds no ANE or CUDA path and no new Metal kernels. No Qwen weights were added or downloaded.

## Current local measurements

The generation and embedding runs are opt-in local observations, not general performance claims. The report contains medians, actual prompt/completion token counts, functional output checks, and provenance caveats. Gemma 31B baseline and updated core cases use 3 repetitions each; cache trials were intentionally stopped for the baseline model configuration. The source fixture's reported prompt size changed from 5,913 to 2,805 tokens between baseline and updated paths, and the measured answer changed from six to two completion tokens, so long-case timings are not a like-for-like throughput comparison. Exact-output checks and output variation are shown in the report.

The embedding runs show a baseline median short-vector norm near 27.72 and updated variants near 1.0, while paired cosine similarity stays near one. This is a measured scale change; retrieval behavior was not evaluated. Updated cleanup ablations produced exact vector matches for 247 paired inputs. System available memory and RSS snapshots are reported separately and are not attributed to individual allocations or treated as Metal highwater. Final selected launch overrides use a 512-token prefill step, a 768 MiB total prefix-cache budget, embedding GC disabled, and Metal cache clearing enabled; source defaults remain unchanged. The Mellum cache result is conditional on its long stable prefix and this larger budget. A final interleaved seed/embedding/follow-up check passed with a 2560-token hit and identical fresh-control output; its records are separate from the repeated benchmark collection.

Qwen 3.6 and 3.8 template behavior was checked against the published [Qwen 3.6-35B-A3B template](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/chat_template.jinja) and [Qwen 3.8-27B template](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/chat_template.jinja). Qwen 3.7 is a compatibility alias; an official 3.7 template was not verified.

The VLM SSE response path remains buffered and is not token streaming. Prefix caching is disabled for Gemma 26B MTP and external TurboQuant models. Native MLX-VLM APC is opt-in and used only after its supported-layout self-check passes. The guarded launcher is installed at `/Users/sivashkevich/moe/dflash_server.py`; the prior file is retained in the adjacent `.backup`. The server was restarted for the authorized benchmark pass and left running through this launcher with the selected settings; the verified process snapshot is recorded in [current_server.json](../benchmarks/2026-10-22-m1-max/current_server.json).

The speculation helper validates requested draft block sizes and exposes nullable counters from MLX-VLM's native stats API. It does not replace MLX-VLM's native adaptive MTP block-size behavior. No speculative performance claim is made.

## References informing the work

These sources informed design questions and scope. They are not benchmark evidence for Gobot, and their reported results are not attributed to this implementation.

- [Sberbank Habr article 1097106](https://habr.com/ru/companies/sberbank/articles/1097106/) (reference supplied for this work).
- [JetBrains: How We Optimized the Qwen 3.6 Model for Our Junie Agent](https://blog.jetbrains.com/junie/2026/08/qwen-for-junie/).
- [paperniuk/splash](https://github.com/paperniuk/splash).
- [nace-ai/kapitsa](https://github.com/nace-ai/kapitsa).

## Project documentation

- [Agent operating instructions](../AGENTS.md)
- [Server README](../server/README.md)
- [Model protocol notes](model-protocols.md)
- [Local evaluation guide](evaluation.md)
- [M1 Max benchmark report](../benchmarks/2026-10-22-m1-max/README.md)
- [Generated benchmark summary](../benchmarks/2026-10-22-m1-max/summary.json)
- [Benchmark run provenance](../benchmarks/2026-10-22-m1-max/runs.json)
- [External server launcher guide](server-launcher.md)
