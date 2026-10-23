# M1 Max local server measurements

This directory stores request-level JSONL from the opt-in generation and embedding benchmark runners, environment/server metadata, and a generated `summary.json`. The planned benchmark runs are complete. The summary records collection completeness; final interleaved validation of the selected launch settings is separate and is not included in these measurements.

Regenerate the read-only summary after adding or completing runs:

```sh
python3 scripts/summarize_benchmarks.py \
  --input benchmarks/2026-10-22-m1-max \
  --output benchmarks/2026-10-22-m1-max/summary.json
```

The summarizer makes no HTTP requests and does not control the server. It reads plain `.jsonl` and gzip-compressed `.jsonl.gz` files, using the same logical `.jsonl` name for schema and provenance classification. If both forms of one logical file exist, it stops rather than double-counting. It distinguishes chat-completion rows from embedding rows, keeps warmups separate, and marks a file complete only when it has a summary row and no malformed lines. Baseline Gemma 31B is a documented exception: its warmup, short, long, and decode core cases completed (10 records), and cache trials were intentionally stopped because that route does not support cache reuse.

For chat scenarios it reports request counts, valid HTTP response counts, errors, wall time and token statistics, soft exact-output checks, tool-call observations, cache statuses, native timing fields, speculation counters, and available before/after memory samples. Embedding scenarios are summarized separately: output vector counts and dimensions, finite values, norm distributions, batch-vs-single cosine similarity and maximum absolute distance, and same-input vector comparisons across configuration files. Embedding rows are not treated as chat responses or tool calls. Failed HTTP, transport, invalid-response, and other stopped requests count as errors and are excluded from timing statistics. Exact-output mismatches remain separate from latency validity.

Memory snapshots are OS process RSS and system available/swap samples taken before and after requests. They are not peak memory measurements and are not MLX/Metal native highwater. `native_highwater_bytes` remains null unless a future data source actually records it. System available memory can change substantially with other loaded models and processes; the snapshots are not per-request allocation attribution. Raw request payloads and raw response bodies stay in the JSONL for inspection.

## Data provenance and embedding configurations

The embedding runner was added in commit `e5e451f`; the server embedding semantics change under study is `fde72f1`. `environment.json` records baseline source SHA-256 `86d9c3e…` and an initial updated-server commit `44f22b2…`. `runs.json` records that baseline runs came from the external backup and updated runs used the installed launcher; it also records the exact embedding environment overrides. Later JSONL rows do not capture the running server commit, so the initial updated commit is not assigned to every ablation. The report pairs vectors only when scenario, iteration, batch index, and input text match. Embedding JSONL is archived losslessly as `.jsonl.gz`; the summary keeps logical `.jsonl` names.

| File | Configuration | Use |
|---|---|---|
| [baseline-embeddings.jsonl.gz](baseline-embeddings.jsonl.gz) | Baseline server settings | Baseline comparison |
| [updated-embeddings.jsonl.gz](updated-embeddings.jsonl.gz) | Updated server defaults | Primary updated comparison |
| [updated-embeddings-no-cleanup.jsonl.gz](updated-embeddings-no-cleanup.jsonl.gz) | `GOBOT_EMBEDDING_GC_COLLECT=0` and `GOBOT_EMBEDDING_CLEAR_METAL_CACHE=0` | Configuration ablation |
| [updated-embeddings-no-gc-valid.jsonl.gz](updated-embeddings-no-gc-valid.jsonl.gz) | `GOBOT_EMBEDDING_GC_COLLECT=0`; cache clearing default `1` | Configuration ablation; correct memory PID |
| [updated-embeddings-no-clear.jsonl.gz](updated-embeddings-no-clear.jsonl.gz) | `GOBOT_EMBEDDING_CLEAR_METAL_CACHE=0`; GC default `1` | Configuration ablation |
| [updated-embeddings-no-gc.jsonl.gz](updated-embeddings-no-gc.jsonl.gz) | GC disabled; wrong memory PID | Diagnostic only; use the `no-gc-valid` file |

## Generation results

The table shows median wall time from 3 requests per scenario. Token counts are server-reported prompt and completion tokens. Decode requests asked for 128 output tokens and all returned 128. Warmups are excluded.

| Model/configuration | Short: ms (prompt → completion tokens) | Source: ms (prompt → completion tokens; exact checks) | Decode: ms (prompt → completion tokens) |
|---|---:|---:|---:|
| Gemma 26B baseline | 479.619 (161 → 9) | 9,331.274 (5,913 → 6; 0/3) | 3,000.156 (285 → 128) |
| Gemma 26B updated | 182.971 (20 → 4) | 4,762.169 (2,805 → 2; 3/3) | 2,576.313 (82 → 128) |
| Gemma 31B baseline | 2,410.495 (161 → 8) | 70,343.043 (5,913 → 6; 0/3) | 14,926.253 (285 → 128) |
| Gemma 31B updated | 808.110 (20 → 4) | 31,967.994 (2,805 → 2; 3/3) | 10,796.109 (82 → 128) |
| Mellum baseline | 238.294 (77 → 3) | 3,116.188 (2,863 → 1; 3/3) | 1,770.029 (141 → 128) |
| Mellum updated, stable-prefix code, 256 MiB cache | 143.219 (21 → 4) | 3,367.704 (2,807 → 2; 3/3) | 1,630.087 (85 → 128) |

The Gemma source-prompt comparison changes from 5,913 to 2,805 prompt tokens and from six to two completion tokens between baseline and updated request paths. Baseline source answers missed the exact `READY` check in all three repetitions; updated answers matched it in all three. These output and prompt differences mean the long-case timing is not a like-for-like throughput comparison. Do not attribute the wall-time change to one optimization from this table alone. Mellum's updated default cold-long case was about 8% slower than baseline, while decode was about 8% faster; these are observational runs under different process conditions.

The Gemma 26B prefill-2048 run has a 4,112.511 ms median for the same long scenario (n=3), versus 4,762.169 ms for the updated default run, about 14% lower in this sequential sample. This small sequential comparison is not a controlled throughput result. Gemma cache reuse is unsupported on these routes; Gemma 31B baseline cache trials were intentionally stopped, and its core run covers short, long, and decode only.

Draft-size-1 data is diagnostic: the initial run produced an invalid/truncated result, and commit `6dc09ff` now rejects block size 1. The fresh size-1 file is a short validation probe, not a decode sweep. Sizes 2, 4, and 8 returned 128 tokens in their repeated decode cases.

## Embedding results

These short-single medians use 3 identical-input requests per configuration. Norms summarize output scale; they are not a retrieval-quality measure.

| Configuration | Median short latency | Median norm | Paired output comparison |
|---|---:|---:|---|
| Baseline | 33.000 ms | 27.719 | Baseline-to-updated cosine median is nearly 1; scale differs |
| Updated defaults | 31.371 ms | 1.000 | Reference for updated ablations |
| GC disabled, cache clearing default | 11.425 ms | 1.000 | 247/247 vectors exactly match updated defaults |
| Cache clearing disabled, GC default | 34.019 ms | 1.000 | 247/247 vectors exactly match updated defaults |
| Both cleanup switches disabled | 7.381 ms | 1.000 | 247/247 vectors exactly match updated defaults |

Across the captured batch-vs-single checks, cosine similarity stays near one and no padding-related direction error was observed. Baseline and updated embeddings have different norms but near-identical paired directions; retrieval behavior was not tested, so this norm change is not labeled a retrieval defect. The ablation latencies are sequential observations with loaded-model and process-state effects, not a controlled ranking of cleanup policies.

In the no-cache-clear run, system available memory fell by roughly 1–1.5 GB while process RSS samples changed by only a few MB. This is an observed system-level difference, not evidence that memory use is negligible or attributable solely to one request. The final selected launch uses a 512-token prefill step, a 768 MiB total prefix-cache budget, embedding GC disabled (`GOBOT_EMBEDDING_GC_COLLECT=0`), and Metal cache clearing enabled (`GOBOT_EMBEDDING_CLEAR_METAL_CACHE=1`). These launch overrides do not change source defaults. Cleanup ablations were isolated comparisons, not recommendations derived from latency alone.

Example launch settings for the selected Mellum configuration:

```sh
MLX_PREFIX_CACHE_BYTES=805306368 MLX_PREFILL_STEP_SIZE=512 \
  GOBOT_EMBEDDING_GC_COLLECT=0 GOBOT_EMBEDDING_CLEAR_METAL_CACHE=1 \
  python3 server/dflash_server.py
```

For a Gemma run where prefix caching is not wanted, use `MLX_PREFIX_CACHE_BYTES=0`. The Gemma routes in these measurements report `unsupported_route` even with a nonzero shared budget.

## Mellum stable-prefix cache results

The consumed-token correction (`3101c42`) allowed snapshots to be stored, but their generation suffix did not match the next conversation render. The stable-prefill correction (`9cdc6fb`) moved the checkpoint before that mutable suffix. Its 102,737,920-byte entry exceeds the default 89,478,485-byte per-store allowance. The selected 768 MiB total budget gives each store 268,435,456 bytes. With the selected 512-token prefill step, all three appended requests reused 2,560 cached tokens; median append latency was 435.739 ms versus 3,452.449 ms for the same messages in fresh control sessions. All paired outputs matched. This is a conditional cache result for the tested prefix, model, and budget; this cache-only run has no separate short or decode measurements.

The separate prefill-2048 run with the same cache budget reused 2,048 tokens in all three appended requests (1,025.134 ms median versus 3,058.858 ms for fresh controls). The 512-token prefill run is the selected setting because it cached more of this prompt and had lower append latency in these runs. The standard 256 MiB run reported no reuse (`not_reusable`); increasing the total budget was necessary for this long prefix.

## Native memory highwater

These values are native MLX highwater snapshots from server logs, not OS RSS samples or per-request allocation measurements. Baseline Gemma 31B process highwater includes a discarded cache initial and is not a workload-matched process interval.

| Model | Baseline native MLX highwater | Updated native MLX highwater | Note |
|---|---:|---:|---|
| Gemma 26B | 29.948 GB | 22.109 GB | Process highwater observations |
| Gemma 31B | 33.605 GB | 24.520 GB | Baseline includes discarded cache initial; not matched |

## Current collection notes

- Baseline and updated Gemma 26B full runs and baseline Mellum full run have 19 request records each (one warmup plus three repetitions for short, long, decode, and cache cases).
- Updated Gemma 26B draft block sizes 2, 4, and 8 are decode sweeps. The initial block-size-1 run is marked diagnostic-only because it was reported invalid/truncated; the fresh block-size-1 file is only a short probe.
- The prefill-size-2048 Gemma 26B file contains long-prompt requests only, in addition to its warmup.
- `updated-mellum.jsonl` retains timing observations but is diagnostic-only because it sampled the wrong server PID. `updated-mellum-default.jsonl` showed no append cache reuse. Commit `3101c42` corrected the consumed-token snapshot boundary. The stable-prefix run with a 768 MiB cache budget hit 3/3 appends; the 256 MiB run could not retain the snapshot.
- Baseline Gemma 31B has 10 core request rows and an intentionally stopped full-suite status; updated Gemma 31B has 10 core request rows and completed. Neither includes cache measurements.
- Mellum cache-budget and prefill sensitivity files are `updated-mellum-stable-cache768.jsonl` and `updated-mellum-prefill2048.jsonl`; the latter used a 2,048-token prefill step. These include append and fresh-control pairs.
- Probe and invalid-model files are labeled diagnostic-only in the report rather than folded into repeated-run results. The invalid-model probe was an accidental short alias that returned HTTP 400, not an intentional negative test.

The planned collection is complete (349 request records across retained files); the baseline Gemma 31B full suite was intentionally stopped after its unsupported cache path was identified. Final interleaved validation also passed: a Mellum seed, an embedding batch, and a Mellum follow-up retained a 2,560-token cache hit (434.338 ms versus 3,473.877 ms fresh, identical output). Embeddings had 768 finite dimensions and unit norms; draft size 1 and over-limit embedding inputs returned HTTP 400. These checks and the selected running configuration are recorded separately in [final-validation.json](final-validation.json) and [current_server.json](current_server.json). Treat all values as small-sample local observations and compare outputs, token counts, cache metadata, and memory provenance alongside latency.
