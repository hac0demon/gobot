# Local model evaluation

Run the evaluator against an OpenAI-compatible local endpoint:

```sh
python3 scripts/eval_local.py \
  --endpoint http://127.0.0.1:11434/v1/chat/completions \
  --model served-model-name \
  --family qwen \
  --output /tmp/gobot-eval.jsonl
```

Select `gemma`, `mellum`, `qwen`, or `openai` with `--family`; endpoint and model are configurable. Tasks live in `testdata/eval_tasks.json`. The fixture's `record_label` tool is a harmless example. The runner records returned calls and never invokes them.

Each task runs a cold request, repeated requests with the same prefix, an appended conversation turn, and a different-prefix request. These requests share a session ID so a local server can compare its session cache behavior. “Cold” means the first request in that session; the evaluator does not unload or restart the model. The append turn carries forward the previous assistant message, reasoning, and tool calls, then inserts synthetic tool results without executing any tool.

The JSONL records include request and response IDs, session IDs, timestamps and elapsed time, HTTP status, raw responses, token usage, available cache/prefill metadata, parsed and malformed tool-call counts, context overflow, expectation results, and final outcome. Cache fields are copied from whatever the endpoint reports. The evaluator itself is a protocol and cache-observation tool; it makes no speed claim.

Separate opt-in benchmark runners measure local generation and embeddings:

```sh
python3 scripts/benchmark_server.py --endpoint http://127.0.0.1:11434/v1/chat/completions \
  --model served-model-name --label local --mode core --output /tmp/gobot-benchmark.jsonl
python3 scripts/benchmark_embeddings.py --model unclemusclez/jina-embeddings-v2-base-code \
  --label local --output /tmp/gobot-embeddings.jsonl
```

They save raw request/response data and usage metadata, and never execute generated tool calls or control the server process. Current M1 Max measurements and their limitations are in the [benchmark report](../benchmarks/2026-10-22-m1-max/README.md) and generated [summary](../benchmarks/2026-10-22-m1-max/summary.json). Results are observational: the runs use small repeat counts, and process state and model loading affect measurements. The selected Mellum configuration showed stable-prefix reuse in 3/3 appended requests at a 768 MiB cache budget; interleaved validation is tracked separately from this completed collection.
