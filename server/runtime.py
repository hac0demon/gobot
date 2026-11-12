"""Pure lifecycle and cache policies shared by the MLX server and its tests."""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Hashable, Optional, Sequence


class NativeWorker:
    """One serialized executor whose worker keeps running through caller cancellation."""

    def __init__(self, thread_name_prefix: str = "mlx-native"):
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=thread_name_prefix)

    async def run(self, function, *args, on_cancel=None, **kwargs):
        loop = asyncio.get_running_loop()
        future = loop.run_in_executor(self.executor, lambda: function(*args, **kwargs))
        try:
            return await asyncio.shield(future)
        except asyncio.CancelledError:
            if on_cancel is not None:
                on_cancel()
            raise

    def shutdown(self, wait: bool = True):
        self.executor.shutdown(wait=wait)


def configured_prefill_step(config: dict[str, Any], default: Optional[int] = None) -> int:
    """Return a finite chunk size; 512 is the conservative default for Apple Silicon."""
    if default is None:
        try:
            default = int(os.environ.get("MLX_PREFILL_STEP_SIZE", "512"))
        except ValueError:
            default = 512
    raw = config.get("prefill_step_size", default)
    try:
        value = int(raw)
    except (TypeError, ValueError):
        value = default
    return max(1, min(value, 8192))


def effective_token_budget(context_limit: int, prompt_tokens: int, requested_tokens: int) -> int:
    """Validate input plus output against the route's effective context limit."""
    if context_limit < 1 or prompt_tokens < 1 or requested_tokens < 1:
        raise ValueError("Prompt and output token limits must be positive.")
    remaining = context_limit - prompt_tokens
    if remaining <= 0:
        raise ValueError(
            f"Prompt uses {prompt_tokens} tokens, leaving no room in the {context_limit}-token context."
        )
    if requested_tokens > remaining:
        raise ValueError(
            f"Requested {requested_tokens} output tokens exceeds the {remaining} tokens remaining "
            f"in the {context_limit}-token context."
        )
    return requested_tokens


def encode_prompt(tokenizer: Any, prompt: str) -> tuple[int, ...]:
    """Encode once with MLX-LM's stream_generate special-token convention."""
    bos_token = getattr(tokenizer, "bos_token", None)
    add_special_tokens = bos_token is None or not prompt.startswith(bos_token)
    try:
        tokens = tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
    except TypeError:
        tokens = tokenizer.encode(prompt)
    if hasattr(tokens, "tolist"):
        tokens = tokens.tolist()
    return tuple(int(token) for token in tokens)


def _cache_layers(cache: Any) -> list[Any]:
    if cache is None:
        return []
    if isinstance(cache, (list, tuple)):
        return [layer for item in cache for layer in _cache_layers(item)]
    nested = getattr(cache, "caches", None)
    if nested is not None:
        return _cache_layers(nested)
    return [cache]


def supports_exact_prefix_cache(cache: Any) -> bool:
    """Only ordinary full KVCache layers are safe to truncate/replay exactly.

    Rotating, quantized, hybrid, TurboQuant, and unknown cache implementations
    are deliberately excluded until their offset/truncation semantics are proven.
    """
    layers = _cache_layers(cache)
    return bool(layers) and all(
        type(layer).__name__ == "KVCache"
        and isinstance(getattr(layer, "offset", None), int)
        and callable(getattr(layer, "trim", None))
        and callable(getattr(layer, "is_trimmable", None))
        and not hasattr(layer, "max_size")
        and layer.is_trimmable()
        for layer in layers
    )


def cache_offsets(cache: Any) -> Optional[tuple[int, ...]]:
    layers = _cache_layers(cache)
    if not layers or any(not isinstance(getattr(layer, "offset", None), int) for layer in layers):
        return None
    return tuple(layer.offset for layer in layers)


def truncate_exact_cache(cache: Any, target_offset: int) -> bool:
    """Truncate every supported full layer to the same exact token boundary."""
    if target_offset < 0 or not supports_exact_prefix_cache(cache):
        return False
    offsets = cache_offsets(cache)
    if offsets is None or not offsets or len(set(offsets)) != 1 or target_offset > offsets[0]:
        return False
    trim_count = offsets[0] - target_offset
    if trim_count:
        for layer in _cache_layers(cache):
            if layer.trim(trim_count) != trim_count:
                return False
    after = cache_offsets(cache)
    return after is not None and bool(after) and all(offset == target_offset for offset in after)


def cache_bytes(cache: Any) -> int:
    """Best-effort resident byte count; unknown cache sizes are not cacheable."""
    total = 0
    seen: set[int] = set()
    for layer in _cache_layers(cache):
        for value in (getattr(layer, "keys", None), getattr(layer, "values", None)):
            if value is None or id(value) in seen:
                continue
            seen.add(id(value))
            size = getattr(value, "nbytes", None)
            if callable(size):
                size = size()
            if not isinstance(size, int) or size < 0:
                return 0
            total += size
    return total


def _copy_cache_state(value: Any, array_copy):
    if isinstance(value, tuple):
        return tuple(_copy_cache_state(item, array_copy) for item in value)
    if isinstance(value, list):
        return [_copy_cache_state(item, array_copy) for item in value]
    if isinstance(value, dict):
        return {key: _copy_cache_state(item, array_copy) for key, item in value.items()}
    if value is None or isinstance(value, (bool, int, float, str, bytes)):
        return value
    if hasattr(value, "shape") and hasattr(value, "nbytes"):
        return array_copy(value)
    raise TypeError(f"unsupported prompt-cache state value: {type(value).__name__}")


def supports_state_snapshot_cache(cache: Any, module_prefixes=("mlx_lm.models.cache",)) -> bool:
    """Allow only installed mlx-lm full and rotating KV cache state snapshots."""
    if hasattr(cache, "caches"):
        return False
    if isinstance(cache, (list, tuple)):
        layers = list(cache)
        if any(isinstance(layer, (list, tuple)) or hasattr(layer, "caches") for layer in layers):
            return False
    else:
        layers = [cache]
    return bool(layers) and all(
        type(layer).__name__ in ("KVCache", "RotatingKVCache")
        and any(type(layer).__module__.startswith(prefix) for prefix in module_prefixes)
        and isinstance(getattr(layer, "offset", None), int)
        and hasattr(type(layer), "state")
        and callable(getattr(type(layer), "from_state", None))
        for layer in layers
    )


def clone_state_snapshot_cache(cache: Any, array_copy, module_prefixes=("mlx_lm.models.cache",)):
    """Copy cache layer metadata and MLX tensor state without trimming any layer."""
    if not supports_state_snapshot_cache(cache, module_prefixes):
        return None
    copied = []
    for layer in _cache_layers(cache):
        try:
            state = _copy_cache_state(layer.state, array_copy)
            copied.append(type(layer).from_state(state))
        except (AttributeError, TypeError, ValueError):
            return None
    return copied


@dataclass
class PrefixCacheEntry:
    tokens: tuple[int, ...]
    cache: Any
    nbytes: int


@dataclass
class PrefixCachePlan:
    cache: Any
    prompt_suffix: tuple[int, ...]
    identity: Hashable
    session_id: str
    hit_tokens: int = 0
    status: str = "miss"


class ExactPrefixCache:
    """Session-scoped, byte-bounded LRU of exact consumed-token KV prefixes."""

    def __init__(self, byte_budget: int = 256 * 1024 * 1024):
        self.byte_budget = max(0, int(byte_budget))
        self.entries: OrderedDict[tuple[Hashable, str], PrefixCacheEntry] = OrderedDict()
        self.resident_bytes = 0

    def clear(self) -> None:
        self.entries.clear()
        self.resident_bytes = 0

    def invalidate(self, identity: Hashable, session_id: str) -> None:
        entry = self.entries.pop((identity, session_id), None)
        if entry:
            self.resident_bytes -= entry.nbytes

    def take(self, identity: Hashable, session_id: Optional[str], prompt_tokens: Sequence[int]) -> Optional[PrefixCachePlan]:
        if not session_id:
            return None
        key = (identity, session_id)
        entry = self.entries.pop(key, None)
        if entry is None:
            return None
        self.resident_bytes -= entry.nbytes
        offsets = cache_offsets(entry.cache)
        # A cache is reusable only if all cached tokens form a strict prefix.
        # Exact equality would replay the final token in MLX generate_step.
        if (not entry.tokens or len(entry.tokens) >= len(prompt_tokens)
                or tuple(prompt_tokens[:len(entry.tokens)]) != entry.tokens
                or not supports_exact_prefix_cache(entry.cache)
                or offsets is None or not offsets
                or any(offset != len(entry.tokens) for offset in offsets)):
            return None
        return PrefixCachePlan(
            cache=entry.cache,
            prompt_suffix=tuple(prompt_tokens[len(entry.tokens):]),
            identity=identity,
            session_id=session_id,
            hit_tokens=len(entry.tokens),
            status="hit",
        )

    def put(self, identity: Hashable, session_id: Optional[str], tokens: Sequence[int], cache: Any) -> bool:
        if not session_id or not tokens or self.byte_budget <= 0 or not supports_exact_prefix_cache(cache):
            return False
        offsets = cache_offsets(cache)
        if offsets is None or len(set(offsets)) != 1 or offsets[0] != len(tokens):
            return False
        weight_bytes = cache_bytes(cache)
        size = weight_bytes + len(tokens) * 8
        if weight_bytes <= 0 or size > self.byte_budget:
            return False
        key = (identity, session_id)
        self.invalidate(identity, session_id)
        self.entries[key] = PrefixCacheEntry(tuple(int(token) for token in tokens), cache, size)
        self.resident_bytes += size
        while self.resident_bytes > self.byte_budget and self.entries:
            _, evicted = self.entries.popitem(last=False)
            self.resident_bytes -= evicted.nbytes
        return key in self.entries


class StateSnapshotPrefixCache(ExactPrefixCache):
    """Exact append-only cache for detached full/rotating mlx-lm snapshots."""

    def __init__(self, byte_budget: int = 256 * 1024 * 1024,
                 array_copy=None, module_prefixes=("mlx_lm.models.cache",)):
        super().__init__(byte_budget)
        self.array_copy = array_copy
        self.module_prefixes = module_prefixes

    def take(self, identity: Hashable, session_id: Optional[str], prompt_tokens: Sequence[int]) -> Optional[PrefixCachePlan]:
        if not session_id:
            return None
        key = (identity, session_id)
        entry = self.entries.pop(key, None)
        if entry is None:
            return None
        self.resident_bytes -= entry.nbytes
        offsets = cache_offsets(entry.cache)
        if (not entry.tokens or len(entry.tokens) >= len(prompt_tokens)
                or tuple(prompt_tokens[:len(entry.tokens)]) != entry.tokens
                or not supports_state_snapshot_cache(entry.cache, self.module_prefixes)
                or offsets is None or not offsets
                or any(offset != len(entry.tokens) for offset in offsets)):
            return None
        return PrefixCachePlan(
            # The entry was removed from the LRU above, so its detached state
            # is now exclusively owned by this request and can be mutated.
            cache=entry.cache,
            prompt_suffix=tuple(prompt_tokens[len(entry.tokens):]),
            identity=identity,
            session_id=session_id,
            hit_tokens=len(entry.tokens),
            status="hit",
        )

    def put(self, identity: Hashable, session_id: Optional[str], tokens: Sequence[int], cache: Any) -> bool:
        if (not session_id or not tokens or self.byte_budget <= 0 or self.array_copy is None
                or not supports_state_snapshot_cache(cache, self.module_prefixes)):
            return False
        offsets = cache_offsets(cache)
        if offsets is None or len(set(offsets)) != 1 or offsets[0] != len(tokens):
            return False
        weight_bytes = cache_bytes(cache)
        size = weight_bytes + len(tokens) * 8
        if weight_bytes <= 0 or size > self.byte_budget:
            return False
        snapshot = clone_state_snapshot_cache(cache, self.array_copy, self.module_prefixes)
        if snapshot is None:
            return False
        key = (identity, session_id)
        self.invalidate(identity, session_id)
        self.entries[key] = PrefixCacheEntry(tuple(int(token) for token in tokens), snapshot, size)
        self.resident_bytes += size
        while self.resident_bytes > self.byte_budget and self.entries:
            _, evicted = self.entries.popitem(last=False)
            self.resident_bytes -= evicted.nbytes
        return key in self.entries


@dataclass
class SlotCacheEntry:
    tokens: tuple[int, ...]
    cache: Any
    nbytes: int
    slot_id: str


class SlotPrefixCache:
    """Slot-scoped persistent KV cache for specialized agent roles (router, safety, reducer, compactor)."""

    def __init__(self, byte_budget: int = 512 * 1024 * 1024):
        self.byte_budget = max(0, int(byte_budget))
        self.entries: dict[tuple[Hashable, str], SlotCacheEntry] = {}
        self.resident_bytes = 0

    def clear(self, slot_id: Optional[str] = None) -> None:
        if slot_id:
            keys_to_del = [k for k in self.entries if k[1] == slot_id]
            for k in keys_to_del:
                self.resident_bytes -= self.entries[k].nbytes
                del self.entries[k]
        else:
            self.entries.clear()
            self.resident_bytes = 0

    def invalidate(self, identity: Hashable, slot_id: str) -> None:
        entry = self.entries.pop((identity, slot_id), None)
        if entry:
            self.resident_bytes -= entry.nbytes

    def get(self, identity: Hashable, slot_id: str, prompt_tokens: Sequence[int]) -> Optional[PrefixCachePlan]:
        if not slot_id or not prompt_tokens:
            return None
        key = (identity, slot_id)
        entry = self.entries.get(key)
        if entry is None:
            return None

        cached_tokens = entry.tokens
        prompt_tuple = tuple(int(t) for t in prompt_tokens)

        # Compute common prefix length
        common_len = 0
        for t1, t2 in zip(cached_tokens, prompt_tuple):
            if t1 == t2:
                common_len += 1
            else:
                break

        # Generate step requires at least 1 prompt token left over
        if common_len >= len(prompt_tuple):
            common_len = len(prompt_tuple) - 1

        if common_len <= 0 or not supports_exact_prefix_cache(entry.cache):
            return None

        offsets = cache_offsets(entry.cache)
        if offsets is None or not offsets or len(set(offsets)) != 1:
            return None

        current_offset = offsets[0]
        # Truncate cache if current offset is beyond the shared common prefix
        if current_offset > common_len:
            if not truncate_exact_cache(entry.cache, common_len):
                return None
        elif current_offset < common_len:
            return None

        return PrefixCachePlan(
            cache=entry.cache,
            prompt_suffix=prompt_tuple[common_len:],
            identity=identity,
            session_id=f"slot:{slot_id}",
            hit_tokens=common_len,
            status="hit",
        )

    def put(self, identity: Hashable, slot_id: str, tokens: Sequence[int], cache: Any) -> bool:
        if not slot_id or not tokens or not supports_exact_prefix_cache(cache):
            return False
        offsets = cache_offsets(cache)
        if offsets is None or len(set(offsets)) != 1 or offsets[0] != len(tokens):
            return False
        weight_bytes = cache_bytes(cache)
        size = weight_bytes + len(tokens) * 8
        if weight_bytes <= 0:
            return False
        key = (identity, slot_id)
        existing = self.entries.get(key)
        if existing:
            self.resident_bytes -= existing.nbytes
        self.entries[key] = SlotCacheEntry(tuple(int(t) for t in tokens), cache, size, slot_id)
        self.resident_bytes += size
        return True

