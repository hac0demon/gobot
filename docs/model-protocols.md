# Model tool protocols

Qwen3.6 and Qwen3.8 use the native nested `<tool_call>`, `<function=...>`, and `<parameter=...>` format. The parser and history behavior follow the official [Qwen3.6-35B-A3B template](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/main/chat_template.jinja) and [Qwen3.8-27B template](https://huggingface.co/Qwen/Qwen3.8-27B/blob/main/chat_template.jinja). Scalar argument types are recovered from registered JSON Schemas when available; without a schema, ambiguous scalar values remain strings.

The 3.6 template defaults thinking on and retains reasoning for the latest assistant turn unless `preserve_thinking` is enabled. The 3.8 template defaults thinking and reasoning preservation on, with `reasoning_effort` values `low`, `medium`, or `xhigh` (default `xhigh`).

Qwen3.7 model IDs are accepted as a compatibility alias and use the Qwen3.6 profile defaults. No Qwen3.7 template was verified for this integration.
