# DeepSeek on the Anthropic Messages route

Gobot selects the model wire protocol explicitly. `openai` (default) uses
`/v1/chat/completions`; `anthropic` uses `/v1/messages` through
`pkg/agent/anthropic_client.go`. Nothing is inferred from response text.

## Selecting the dialect

Precedence is CLI flag > environment > `~/.gobot/models.json` > `openai`.

| Source | Value |
| --- | --- |
| CLI | `--dialect anthropic` (interactive and `gobot exec`) |
| Environment | `GOBOT_MODEL_DIALECT=anthropic` |
| Config | `"dialect": "anthropic"` in `models.json` |

The endpoint comes from `LM_STUDIO_URL` (default `http://localhost:1234/v1`).
The client accepts a base URL, a `/v1` URL, or a complete `/v1/messages` URL.
Optional auth is read from `GOBOT_LLM_API_KEY` and sent as `x-api-key`,
`Authorization: Bearer`, and `anthropic-version: 2023-06-01`.

The `deepseek` model profile enables thinking and preserves reasoning by
default. Tool calls remain structured: the OpenAI route receives
`tool_calls`; the Anthropic route receives `tool_use` blocks.

## History mapping

| Gobot history | Anthropic payload |
| --- | --- |
| `system` / `developer` | top-level `system` text block |
| `user` | `text` block; consecutive user turns merge |
| `assistant` content | `text` block |
| `assistant` reasoning | `thinking` block (unsigned, `signature: ""`) |
| `assistant` tool calls | `tool_use` blocks with JSON `input` |
| `tool` result | user `tool_result` block keyed by `tool_use_id` |

Tools are converted to the strict Anthropic shape (`name`, `description`,
`input_schema`). The live MLX server rejects OpenAI-shaped tools with
`tools[0] has no name`, so the conversion is part of the contract.

## Cache preservation

Two ephemeral `cache_control` breakpoints are attached: the end of the system
prompt and the last user turn. Appending a turn keeps both breakpoints in the
stable prefix, so a warm KV cache is reused instead of re-prefilled.

Usage is mapped without inventing values:

| Anthropic field | Gobot field |
| --- | --- |
| `input_tokens` | `Usage.PromptTokens` |
| `output_tokens` | `Usage.CompletionTokens` |
| `cache_read_input_tokens` | `Usage.PromptTokensDetails.CachedTokens`, `PromptCache.CachedTokens` |
| `cache_creation_input_tokens` | `Usage.PromptTokensDetails.CacheWriteTokens` |
| top-level `prompt_cache` | fallback cache reuse when usage counters are absent |

Missing cache fields stay unavailable; they are never reported as a zero-cost
reuse. `/cache` joins the latest counters to the stable prefix fingerprint.

## Streaming

The client consumes `message_start`, `content_block_start`,
`content_block_delta` (`text_delta`, `thinking_delta`,
`input_json_delta`), `content_block_stop`, `message_delta`,
`message_stop`, `ping`, and `error`. Text and thinking deltas are emitted
live; tool input is assembled and validated only after `message_stop`. A
missing `stop_reason`, duplicate `tool_use` id, or invalid JSON input fails
the response instead of executing a tool.

## Verification

The opt-in live test never runs by default:

```sh
GOBOT_TEST_ANTHROPIC_ENDPOINT=http://127.0.0.1:8080/v1 \
GOBOT_TEST_ANTHROPIC_MODEL=deepseek-v4.1-flash \
go test ./pkg/agent -run TestLiveAnthropicEndpoint -v
```

The recorded run against the local server returned `finish=stop`, content
`pong`, a live streamed prefix that matched the canonical message, and a real
`tool_use` call (`read_local_file`, `{"filepath":"AGENTS.md"}`).

## Known limits

- The local server emits unsigned thinking blocks. Gateways that require signed
  extended-thinking blocks may reject replayed thinking; omit
  `preserve_thinking` there or use the OpenAI route.
- Some servers report `input_tokens: 0` in `message_start`; streaming usage is
  then incomplete, and Gobot records what the provider actually sent.
- Gobot does not expose `tool_choice`; the model chooses tools on its own.
