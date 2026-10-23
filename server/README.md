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
- Gemma VLM, hybrid, TurboQuant, and speculative routes do not inherit Mellum's
  snapshot eligibility. Their route configuration and runtime cache type must
  be checked before claiming prefix reuse.
- The configured `MLX_PREFIX_CACHE_BYTES` budget is divided between cache
  stores. A model warmup loads model weights; it does not by itself establish a
  reusable prompt prefix.

Prefill is chunked, with a default step of 512 tokens controlled by
`MLX_PREFILL_STEP_SIZE` (clamped by the runtime). The prompt plus requested
output must fit the model context limit. Anthropic-compatible `thinking` blocks
can contain local model reasoning, but they are unsigned: the server does not
produce Anthropic provider signatures, so clients that require signed extended
thinking may reject them.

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

Tests and source changes in this checkout do not update or restart an already
running workstation service. Confirm the active launcher and process before
treating a repository change as deployed; do not stop or replace a live model
worker as part of an ordinary code edit.
