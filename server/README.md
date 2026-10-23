# Local server compatibility notes

Anthropic responses preserve local model reasoning in `thinking` content blocks.
These blocks are unsigned: the server does not generate Anthropic provider
signatures, and clients that require signed extended-thinking blocks may reject
them. The server does not fabricate a signature to imply provider validation.

Exact prefix KV reuse is advertised only for models explicitly configured for
it and whose runtime cache consists entirely of ordinary full `KVCache` layers.
The installed MLX-LM Gemma 4 cache mixes full and rotating window layers, and
the Mellum model uses rotating sliding-window layers, so reuse is disabled for
both. Those routes start each request with a fresh cache until the rotating and
hybrid cache snapshot boundary is implemented and tested. The server also uses
bounded prefill chunks (512 tokens by default, configurable with
`MLX_PREFILL_STEP_SIZE`) and rejects prompts whose requested output exceeds the
configured context limit.
