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

The JSONL records include request and response IDs, session IDs, timestamps and elapsed time, HTTP status, raw responses, token usage, available cache/prefill metadata, parsed and malformed tool-call counts, context overflow, expectation results, and final outcome. Cache fields are copied from whatever the endpoint reports. These measurements are observational; this repository has not run model benchmarks and the evaluator makes no speed or cache-performance claims.
