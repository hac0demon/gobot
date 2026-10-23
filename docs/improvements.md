# Implementation and review record

This records the implementation and review work committed since `9be64d1`. It describes code and test evidence, not measured performance.

| Area | Commits | Implementation and evidence |
|---|---|---|
| Tool artifacts, registry replacement, and typed outcomes | `3d31182`, `1e2a443`, `f9458dd`, `567f3fb` | Per-session bounded tool artifacts and retrieval; terminal failures preserve output; loops observe typed outcomes and bound recovery. Focused artifact, tool, and loop tests. |
| Agent protocol parsing and model profiles | `1bc2df6`, `773b5e5`, `f6bb4f6`, `3c8b3e2`, `e9c4de1`, `cfebcff`, `006843c` | Gemma and Mellum tool history, Qwen native tool-call parsing, schema-aware argument typing, request-specific Qwen controls, and reasoning-boundary handling at server endpoints. Go and Python protocol corpus tests. |
| Security, recovery, and file edits | `56bace4`, `b3aa559`, `f8116dc` | Read-only command checks and approval, scoped checkpoint restore, canonical JSON preservation, and surfaced regex-edit errors. Focused security, checkpoint, and tool tests. |
| History, request identity, and CLI behavior | `84f6c5e`, `9bba60e`, `52df6e9`, `1c602da`, `db0aaae`, `763e5a9` | Context archival and compaction, headless permissions, request identity routing, generated agent instructions, prompt migration, and updated repository agent guidance. Context, CLI, and protocol tests. |
| Versioned server, runtime ownership, and prefix snapshots | `c0b68aa`, `2626c7d`, `3bb8b1e`, `989113c` | Versioned server entry, serialized native work, bounded cache ownership, disconnect cancellation, and detached Mellum prompt snapshots with exact-prefix checks. Runtime, protocol, endpoint, and snapshot tests. |
| MTP request controls and native speculation statistics | `0e0e80a` | Validated MTP draft block-size requests and native per-request statistics using MLX-VLM's installed snapshot/diff helpers. Focused helper and endpoint tests; native stats API checked with fake counters without loading weights. |
| Local evaluation and guarded launcher | `8cb5c8e`, `f15bd0c` | Opt-in OpenAI-compatible evaluation and dry-run-first launcher installer. The evaluator has six passing mock HTTP tests; launcher tests use temporary targets. |

At review time, `go test ./...` and `go test -race ./pkg/agent ./pkg/tools` passed. The Python suite ran 81 tests: 80 passed and one opt-in test was skipped. A separate native MLX snapshot smoke check passed once without loading model weights. The installed native stats API was checked with fake counters and no weights loaded. The local evaluation helper's six tests passed. No model-speed benchmark was run.

## M1 Max scope and limits

The work targets the existing MLX server and local model protocols on Apple Silicon, including M1 Max workflows. It covers server lifecycle, bounded cache ownership, request and history handling, agent protocol compatibility, and evaluation tooling. It adds no ANE or CUDA path and no new Metal kernels. No Qwen weights were added or downloaded.

Qwen 3.6 and 3.8 template behavior was checked against the published [Qwen 3.6-35B-A3B template](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/chat_template.jinja) and [Qwen 3.8-27B template](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/chat_template.jinja). Qwen 3.7 is a compatibility alias; an official 3.7 template was not verified.

The VLM SSE response path remains buffered and is not token streaming. Prefix caching is disabled for Gemma 26B MTP and external TurboQuant models. Native MLX-VLM APC is opt-in and used only after its supported-layout self-check passes. The guarded launcher is installed at `/Users/sivashkevich/moe/dflash_server.py`; the prior file is retained in the adjacent `.backup`. The running server process has not been restarted, so the launcher takes effect on the next launch.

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
- [External server launcher guide](server-launcher.md)
