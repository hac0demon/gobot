# Local MLX server

`dflash_server.py` is the versioned FastAPI service in this repository. It
provides OpenAI-compatible and Anthropic-compatible endpoints and routes model
work through one serialized native MLX worker. Cancelling an HTTP request stops
the caller from waiting, but native inference may continue until MLX returns;
the worker stays occupied during that time.

Models are loaded lazily from the configured local paths. The registry selects
the backend and capabilities for each model. Cache support is bounded and
model-specific:

- Exact-prefix reuse for ordinary full MLX `KVCache` layers requires an exact
  session prefix, matching model/tokenizer/template identity, matching cache
  offsets, and an append-only longer prompt.
- The Mellum route opts into detached MLX-LM state snapshots for its supported
  `KVCache` and `RotatingKVCache` layers. Snapshotting is allowlisted and tested
  against the runtime cache classes; unsupported layouts start cold.
- Prefix caching is disabled for the configured Gemma 4 26B MTP route and
  Gemma 4 31B Polar TurboQuant route. The native VLM APC self-check does not
  validate the external TurboQuant cache layout, so those profiles run cold.
- Other Gemma VLM, hybrid, TurboQuant, and speculative routes do not inherit
  Mellum's snapshot eligibility. Their route configuration and runtime cache
  type must be checked before claiming prefix reuse.
- Mellum snapshots use the longest verified prefill chunk within the token
  prefix rendered without a generation prompt. The tokenizer output must be a
  strict prefix of the actual prompt, and every cache layer offset must match
  before a detached snapshot is stored. If no safe prefill boundary is
  available, the server saves only a first-yield prefix that still fits that
  stable token prefix. Snapshot copying adds request latency; its placement
  during prefill or between yielded tokens can affect native throughput timing.
- The configured `MLX_PREFIX_CACHE_BYTES` budget is divided between cache
  stores (one third each for exact prefixes, Mellum snapshots, and VLM APC).
  In the 2026-10-22 Mellum benchmark, a reusable 2560-token stable prefill
  snapshot occupied 102,737,920 bytes; the default 256 MiB total budget gives
  each store 89,478,485 bytes and cannot retain that snapshot. For workloads
  with similarly long Mellum prefixes, `MLX_PREFIX_CACHE_BYTES=805306368`
  provides 256 MiB per store. This is a measured example, not a guarantee for
  every prompt or cache layout; the configured byte budget remains the bound.
  A model warmup loads model weights; it does not by itself establish a
  reusable prompt prefix.

## Embeddings

## Live chat streaming

OpenAI-compatible `/v1/chat/completions`, Anthropic-compatible `/v1/messages`,
and Ollama `/api/chat` streams schedule native generation and forward text as
the MLX-LM, MLX-VLM, or DFlash token iterator yields it. They do not wait for the
completed response and split it into artificial chunks. Non-streaming requests keep their existing response
path. The Go HTTP client requests this mode only when its `ChatRequest.OnDelta`
callback is set.

Generation still owns the single serialized MLX worker until the native
iterator returns. The response handoff queue is bounded and wakes its async
consumer on tokens and completion without a polling delay; a disconnected client
cancels the waiter and marks its generation canceled, while the native worker
remains leased until it observes cancellation between yielded tokens and exits.
This does not interrupt a native MLX call that is currently inside a token step.

The stream filter releases ordinary visible text as soon as it can distinguish
it from protocol syntax. Known Gemma and Qwen reasoning is sent on the separate
reasoning channel after its close marker. An unclosed explicit thought remains
reasoning at the token limit and reports a length finish; it never becomes
visible answer text. Tool-shaped regions stay buffered until final parsing
validates the complete call and its arguments. Markdown
examples are protected. An incomplete/ambiguous region may therefore appear
only after generation finishes; an internal disagreement with the canonical
final parser ends the stream as an error rather than reporting a successful
completion. Usage, timing, and prompt-cache metadata are sent on the final
OpenAI event; tool calls are emitted only after complete generation.

The registered Jina code embedder has an 8192-token model/tokenizer limit.
Requests above the effective model limit are rejected; the server does not
silently truncate them. OpenAI and Ollama embedding endpoints share the same
batch path, pass the tokenizer attention mask, and use the model's normalized
`text_embeds` output when available. Generic token-level outputs use
attention-mask-aware mean pooling.

Stored vectors produced by older server code may have been pooled without the
attention mask and left unnormalized. Regenerate stored embeddings consistently
before mixing them with vectors from this path. Single, unpadded inputs may
differ mostly by vector normalization, but padded batches could also change the
pooled contents because padding participated in the older path.

Embedding requests use the same serialized native MLX worker as generation, so
an active embedding call can delay chat inference. For isolated cleanup
experiments, `GOBOT_EMBEDDING_GC_COLLECT` and
`GOBOT_EMBEDDING_CLEAR_METAL_CACHE` each default to `1`, preserving the current
eager cleanup behavior; setting either to `0` disables only that cleanup step.
These switches are benchmark controls, not performance recommendations. The
effect on steady-state embedding latency and memory pressure has not been
established.

Prefill is chunked, with a default step of 512 tokens controlled by
`MLX_PREFILL_STEP_SIZE` (clamped by the runtime). The prompt plus requested
output must fit the model context limit. Anthropic-compatible `thinking` blocks
can contain local model reasoning, but they are unsigned: the server does not
produce Anthropic provider signatures, so clients that require signed extended
thinking may reject them.

## Qwen profiles

The server includes Qwen 3.6–3.8 XML tool-call parsing and template controls,
but the current registry does not contain Qwen model paths. To use a local
installation, add a registry entry for that installed model with its actual
path, `backend: "mlx_lm"`, a Qwen `family` such as `qwen3.6` or `qwen3.8`,
and `tool_call_parser` set to the matching family. The server does not invent
or download model paths.

OpenAI, Anthropic-compatible, and Ollama chat requests accept
`thinking`, `preserve_thinking`, `reasoning_effort`, and
`chat_template_kwargs`. Qwen 3.8 accepts `low`, `medium`, or `xhigh` for
`reasoning_effort`; Qwen 3.6 does not use that option. The server controls
template tokenization, generation-prompt creation, and tool definitions;
`chat_template_kwargs` cannot replace those values.

Configured native MTP routes accept an optional strict integer
`draft_block_size` from 2 through 8; the profile default is 4. Size 1 is
rejected with HTTP 400 because the installed native MTP loop emits its initial
bonus token but skips drafting and verification at that size. Unsupported
routes reject this field. For example, an OpenAI-compatible request can include
`"draft_block_size": 4`. The legacy `dflash_block_size` field is also accepted
as an MTP alias when `draft_block_size` is absent, with the same 2 through 8
range; sending both fields, or sending either field to an unsupported route,
returns HTTP 400. The server
passes the resolved size to MLX-VLM and exposes the installed drafter's
per-request `rounds`, `accepted`, `drafted`, and `acceptance_rate` counters in
`prompt_cache.speculation` when those native counters are available. Unavailable
counters are `null`, not zero. Block-size adaptation remains MLX-VLM's
implementation; the server does not claim a speedup from configuration alone.

## Tests and environment

The server tests use Python `unittest` and stub MLX imports for endpoint and
protocol coverage:

```sh
python3 -m unittest discover -s server/tests -p 'test_*.py'
python3 -m unittest scripts.test_eval_local
```

Real inference requires a compatible Apple Silicon MLX environment, installed
MLX/MLX-LM/MLX-VLM packages, and model weights at the configured paths. The
repository does not include a Python dependency lockfile. The optional
TurboQuant backend also requires its separate package. Verify the actual
serving environment before interpreting a passing stub test as a model-load or
performance check.

The workstation serving runtime inspected for this version used MLX 0.32.4,
MLX-LM 0.32.2, MLX-VLM 0.7.10, TurboQuant-MLX-Full 0.30.0, FastAPI 0.159.1,
and Pydantic 2.14.1. With a compatible environment active, launch from the
repository root with:

```sh
python -m server.dflash_server
```

This starts Uvicorn on `127.0.0.1:11434`. A no-model cache smoke check against
the installed MLX cache classes is opt-in:

```sh
GOBOT_TEST_MLX=1 python -m unittest server.tests.test_mlx_cache_snapshot_smoke
```

Tests and source changes in this checkout do not update or restart an already
running workstation service. Confirm the active launcher and process before
treating a repository change as deployed; do not stop or replace a live model
worker as part of an ordinary code edit.
