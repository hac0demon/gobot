import os
import asyncio
import threading
import gc
import hashlib
import inspect
import re
import uuid
import time
import json
import psutil
import logging
import statistics
import traceback
from contextlib import asynccontextmanager
from typing import List, Optional, Union, Dict, Any
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field, StrictInt
import uvicorn
try:
    from .protocol import model_capabilities, normalize_messages, parse_model_output, resolve_chat_template_options, template_messages
    from .runtime import ExactPrefixCache, NativeWorker, SlotPrefixCache, StateSnapshotPrefixCache, cache_offsets, configured_prefill_step, effective_token_budget, encode_prompt, supports_exact_prefix_cache, supports_state_snapshot_cache
    from .speculation import resolve_draft_block_size, snapshot_speculation_stats, speculation_stats_since
    from .streaming import BoundedTokenChannel, ChannelClosed, IncrementalProtocolFilter
except ImportError:
    from protocol import model_capabilities, normalize_messages, parse_model_output, resolve_chat_template_options, template_messages
    from runtime import ExactPrefixCache, NativeWorker, SlotPrefixCache, StateSnapshotPrefixCache, cache_offsets, configured_prefill_step, effective_token_budget, encode_prompt, supports_exact_prefix_cache, supports_state_snapshot_cache
    from speculation import resolve_draft_block_size, snapshot_speculation_stats, speculation_stats_since
    from streaming import BoundedTokenChannel, ChannelClosed, IncrementalProtocolFilter

import mlx.core as mx
from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

try:
    from mlx_vlm.models.cache import make_prompt_cache
except ImportError:
    from mlx_lm.models.cache import make_prompt_cache

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("mlx_server")
# --- TURBOQUANT INTEGRATION ---
try:
    import mlx_lm.utils
    # 1. Save the brand-new, original MLX loader function
    orig_load_tokenizer = mlx_lm.utils._load_tokenizer
    
    # 2. Import TQ (this will trigger the broken internal monkey-patch)
    from turboquant_mlx.generate import load_turboquant
    HAS_TQ = True
    
    # 3. Immediately revert the broken patch back to the correct MLX function
    mlx_lm.utils._load_tokenizer = orig_load_tokenizer
    
    logger.info("✅ TurboQuant MLX specialized loader available (and MLX tokenizer patch cleanly restored).")
except ImportError:
    HAS_TQ = False
except AttributeError:
    # Fallback in case internal mlx_lm structures change again
    try:
        from turboquant_mlx.generate import load_turboquant
        HAS_TQ = True
    except ImportError:
        HAS_TQ = False
# ------------------------------

# --- DFLASH2 INTEGRATION ---
try:
    from dflash_mlx import stream_dflash_generate
    HAS_DFLASH = True
except ImportError:
    HAS_DFLASH = False
    stream_dflash_generate = None
# ---------------------------

# Dictionary to track last request timestamp per model
model_last_accessed = {}
IDLE_TIMEOUT_SECONDS = 600  # 10 minutes


def _iter_cache_layers(cache):
    if cache is None:
        return
    if isinstance(cache, (list, tuple)):
        for item in cache:
            yield from _iter_cache_layers(item)
        return
    nested = getattr(cache, "caches", None)
    if nested is not None:
        yield from _iter_cache_layers(nested)
        return
    yield cache


def _supports_keyword(function, name):
    try:
        return name in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


def _consumed_snapshot_tokens(prompt_tokens, generated_tokens, prompt_cache):
    """Return the token prefix represented by every cache layer's exact offset."""
    offsets = cache_offsets(prompt_cache)
    if not offsets or len(set(offsets)) != 1:
        return None
    consumed = offsets[0]
    prompt = tuple(prompt_tokens)
    generated = tuple(generated_tokens)
    if consumed == len(prompt) + len(generated):
        return prompt + generated
    # Some mlx-lm versions may invoke the progress callback before consuming
    # the first yielded token. Trust the cache offset, never the callback count.
    if consumed == len(prompt):
        return prompt
    return None


def _mellum_stable_prefix_length(processor, conversation, tools, template_options,
                                final_prompt, prompt_tokens, tokenizer):
    """Return the no-generation-prompt token prefix only when exact and strict."""
    try:
        stable_prompt = processor.apply_chat_template(
            conversation,
            tokenize=False,
            add_generation_prompt=False,
            tools=tools,
            **template_options,
        )
    except Exception:
        return None
    if not isinstance(stable_prompt, str) or not final_prompt.startswith(stable_prompt):
        return None
    try:
        stable_tokens = encode_prompt(tokenizer, stable_prompt)
    except (TypeError, ValueError, OverflowError):
        return None
    if (not stable_tokens or len(stable_tokens) >= len(prompt_tokens)
            or tuple(prompt_tokens[:len(stable_tokens)]) != stable_tokens):
        return None
    return len(stable_tokens)


def _last_prefill_snapshot_boundary(base_offset, total_suffix_tokens, step_size,
                                    stable_prefix_tokens):
    """Choose the last generate_step prefill callback boundary within a stable prefix."""
    if (not isinstance(base_offset, int) or base_offset < 0
            or not isinstance(total_suffix_tokens, int) or total_suffix_tokens < 0
            or not isinstance(step_size, int) or step_size < 1
            or not isinstance(stable_prefix_tokens, int) or stable_prefix_tokens < 1):
        return None
    processed_points = [0]
    processed = 0
    while total_suffix_tokens - processed > 1:
        processed += min(step_size, total_suffix_tokens - processed - 1)
        processed_points.append(processed)
    candidates = [
        (base_offset + processed, processed)
        for processed in processed_points
        if 0 < base_offset + processed <= stable_prefix_tokens
    ]
    return max(candidates, default=None)


def _supports_prompt_progress_callback(stream_generate):
    """Check the actual generate_step API, since stream_generate takes **kwargs."""
    step = getattr(stream_generate, "__globals__", {}).get("generate_step")
    return step is not None and _supports_keyword(step, "prompt_progress_callback")



# --- REGISTRY UPDATED WITH DFLASH PARAMS ---
MODEL_REGISTRY = {
    "broadcom/gemma-4-e2b": {
        "family": "gemma4",
        "backend": "mlx_lm",
        "tool_call_parser": "gemma",
        "prompt_cache": True,
        "model": os.path.expanduser("~/moe/mlx-community/gemma-4-e2b-it-qat-OptiQ-4bit"),
        "prompt_lookup_size": 0,
        "ngram_n": 0,
        # YaRN RoPE extension lifts the native 64K window to 256K so auxiliary
        # slot roles (router/safety/reducer/compactor) can ingest long transcripts.
        "max_context_size": 262144,
        "rope_scaling": {
            "rope_type": "yarn",
            "type": "yarn",
            "factor": 4.0,  # 262144 / 65536
            "original_max_position_embeddings": 65536,
        },
        "chat_template": None
    },
    "broadcom/gemma-4-2b": {
        "family": "gemma4",
        "backend": "mlx_lm",
        "tool_call_parser": "gemma",
        "prompt_cache": True,
        "model": os.path.expanduser("~/moe/mlx-community/gemma-4-e2b-it-qat-OptiQ-4bit"),
        "max_context_size": 262144,
        "rope_scaling": {
            "rope_type": "yarn",
            "type": "yarn",
            "factor": 4.0,
            "original_max_position_embeddings": 65536,
        },
        "chat_template": None
    },
    "broadcom/gemma-4-26b-a4b": {
        "family": "gemma4",
        "backend": "mlx_vlm",
        "vision": True,
        "tool_call_parser": "gemma",
        "speculation": "mtp",
        # This route uses an MTP draft model; prefix reuse is disabled until
        # the installed VLM speculative path exposes verified APC checkpoints.
        "prompt_cache": False,
        "model": os.path.expanduser("~/moe/mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit"),
        "draft_model": os.path.expanduser("~/moe/mlx-community/gemma-4-26B-A4B-it-qat-assistant-8bit"),
        "draft_kind": "mtp",
        "draft_block_size": 4,
        "max_context_size": 96608,
        # Use the canonical template bundled with the model processor.
        "chat_template": None
    },
    "broadcom/gemma-4-31b": {
        "family": "gemma4",
        "backend": "mlx_vlm",
        "vision": True,
        # The configured Polar TurboQuant cache has not passed the native APC
        # layout check, so this profile uses a fresh cache per request.
        "prompt_cache": False,
        "apc_cache": False,
        "tool_call_parser": "gemma",
        "model": os.path.expanduser("~/moe/mlx-community/gemma-4-31B-it-qat-OptiQ-4bit"),
        "max_context_size": 96608,
        # --- TurboQuant Hybrid KV Settings ---
        "kv_k_bits": 8,         # Standard keys for stability 
        "kv_v_bits": 3,         # High compression values
        "kv_min_tokens": 128,    # Leave the first 128 tokens as FP16
        # Use the canonical template bundled with the model processor.
        "chat_template": None
    },
    "broadcom/gpt-oss-20b": {
        "family": "gpt_oss",
        "backend": "mlx_vlm",
        "tool_call_parser": "hermes",
        "speculation": "dflash",
        "model": os.path.expanduser("~/moe/mlx-community/gpt-oss-20b-OptiQ-4bit"),
        "draft_model": os.path.expanduser("~/moe/mlx-community/gpt-oss-20b-DFlash"),
        "dflash_block_size": 5,
        "dflash_reasoning_effort": "high",
        "max_context_size": 131072,
        "chat_template": os.path.expanduser("~/moe/mlx-community/gpt-oss-20b-OptiQ-4bit/chat_template.jinja")
    },
    "broadcom/gpt-oss-120b": {
        "family": "gpt_oss",
        "backend": "mlx_vlm",
        "tool_call_parser": "hermes",
        "model": os.path.expanduser("~/moe/mlx-community/gpt-oss-120b-tq3a-tq2e-g32"),
        "max_context_size": 96072,
        # --- NEW: TurboQuant KV Parameters ---
        "kv_k_bits": 8,         # 8-bit Keys for attention stability
        "kv_v_bits": 3,         # 3-bit Values for massive memory savings
        "kv_min_tokens": 128,    # Keep first 128 tokens in FP16 (Sink protection)
        "chat_template": os.path.expanduser("~/moe/mlx-community/gpt-oss-120b-tq3a-tq2e-g32/chat_template.jinja")
    },
    "broadcom/mellum-2.1": {
        "family": "mellum",
        "backend": "mlx_lm",
        "tool_call_parser": "hermes",
        "default_reasoning": "high",
        "prompt_cache": True,
        "state_snapshot_cache": True,
        "model": os.path.expanduser("~/moe/mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit"),
        "max_context_size": 131072,
        "chat_template": os.path.expanduser("~/moe/mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit/chat_template.jinja")
    },
    "unclemusclez/jina-embeddings-v2-base-code": {
        "family": "embedding",
        "backend": "mlx_vlm",
        "model": os.path.expanduser("~/moe/mlx-community/jina_embeddings_v2_base_code"),
        "max_context_size": 8192,
        "chat_template": None
    }
}

class DynamicMLXModelManager:
    def __init__(self, registry):
        self.registry = registry
        self.loaded_models = {}
        self.lock = threading.RLock()
        self.worker_lock = threading.RLock()
        try:
            cache_budget = int(os.environ.get("MLX_PREFIX_CACHE_BYTES", str(256 * 1024 * 1024)))
        except ValueError:
            cache_budget = 256 * 1024 * 1024
        # Three route stores may coexist (full-prefix, detached hybrid-state,
        # and VLM APC). Give each at most one third of the configured total so
        # their combined resident KV state stays within MLX_PREFIX_CACHE_BYTES.
        per_store_budget = max(0, cache_budget) // 3
        self.prefix_cache = ExactPrefixCache(per_store_budget)
        self.state_snapshot_cache = StateSnapshotPrefixCache(
            per_store_budget, array_copy=self._copy_mlx_array
        )
        # Slot-scoped caches back the auxiliary micro-model roles. They keep a
        # separate budget from the session stores so persistent role prefixes are
        # not evicted by ordinary session traffic (and vice versa).
        self.slot_cache = SlotPrefixCache()
        self._request_events = {}
        self._request_cache_keys = {}
        self.apc_manager = None

    @staticmethod
    def _copy_mlx_array(value):
        copied = value + mx.zeros_like(value)
        mx.eval(copied)
        return copied

    def _dir_size(self, path):
        total_size = 0
        if not os.path.isdir(path):
            return 4 * 1024 * 1024 * 1024
        for dirpath, _, filenames in os.walk(path):
            for f in filenames:
                if f.endswith(('.safetensors', '.bin', '.pt', '.mxfp4')):
                    total_size += os.path.getsize(os.path.join(dirpath, f))
        return total_size

    def _get_bundle_disk_size(self, config):
        total_size = self._dir_size(os.path.expanduser(config["model"]))
        if "draft_model" in config:
            total_size += self._dir_size(os.path.expanduser(config["draft_model"]))
        return total_size

    def _weights_identity(self, config):
        """Fingerprint configured weight file paths and stat identities."""
        digest = hashlib.sha256()
        for root in (config.get("model"), config.get("draft_model")):
            if not root:
                continue
            root = os.path.expanduser(root)
            if not os.path.isdir(root):
                try:
                    stat = os.stat(root)
                    digest.update(f"{root}:{stat.st_size}:{stat.st_mtime_ns}".encode())
                except OSError:
                    digest.update(root.encode())
                continue
            for dirpath, _, filenames in os.walk(root):
                for filename in sorted(filenames):
                    if not filename.endswith((".safetensors", ".bin", ".pt", ".mxfp4")):
                        continue
                    path = os.path.join(dirpath, filename)
                    try:
                        stat = os.stat(path)
                    except OSError:
                        continue
                    digest.update(f"{os.path.relpath(path, root)}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return digest.hexdigest()

    def _evict_largest_bundle(self):
        # Assumes self.lock is already held by the caller
        if not self.loaded_models: 
            return False
        largest_key = max(self.loaded_models, key=lambda k: self.loaded_models[k]["size_bytes"])
        logger.warning(f"♻️ Evicting largest model stack to protect RAM: '{largest_key}'")
        
        # Cache entries are identity-keyed, not name-prefixed. Clearing all is
        # safer when an entire model stack is evicted.
        self.prefix_cache.clear()
        self.state_snapshot_cache.clear()
        self.slot_cache.clear()
        self.apc_manager = None

        del self.loaded_models[largest_key]
        gc.collect()
        mx.clear_cache()
        return True

    def get_or_create_cache(self, friendly_name: str, session_id: Optional[str] = None):
        """Create a request-local cache; session reuse uses prepare_prefix_cache."""
        with self.lock:
            if friendly_name not in self.loaded_models:
                return None
                
            model = self.loaded_models[friendly_name]["model"]
            target_lm = getattr(model, "language_model", model)
            
            registry_limit = self.registry[friendly_name].get("max_context_size", 8192)
            safe_kv_size = registry_limit
            
            return make_prompt_cache(target_lm, max_kv_size=safe_kv_size)

    def cache_identity(self, friendly_name, processor, config_obj, cache):
        config = self.registry[friendly_name]
        tokenizer = getattr(processor, "tokenizer", processor)
        template_path = config.get("chat_template")
        template_sig = None
        if template_path:
            try:
                stat = os.stat(os.path.expanduser(template_path))
                template_sig = (os.path.realpath(os.path.expanduser(template_path)), stat.st_size, stat.st_mtime_ns)
            except OSError:
                template_sig = os.path.realpath(os.path.expanduser(template_path))
        tokenizer_sig = (
            type(tokenizer).__module__, type(tokenizer).__qualname__,
            getattr(tokenizer, "name_or_path", None),
            hashlib.sha256(str(getattr(tokenizer, "chat_template", "")).encode()).hexdigest(),
        )
        kv_sig = tuple(
            (type(layer).__module__, type(layer).__qualname__,
             getattr(layer, "max_size", None), getattr(layer, "keep", None),
             getattr(layer, "bits", None), getattr(layer, "group_size", None))
            for layer in _iter_cache_layers(cache)
        )
        bundle = self.loaded_models.get(friendly_name, {})
        weights_identity = bundle.get("weights_identity")
        if weights_identity is None:
            weights_identity = self._weights_identity(config)
        return (
            friendly_name,
            tuple(os.path.realpath(os.path.expanduser(path)) for path in
                  (config.get("model"), config.get("draft_model")) if path),
            weights_identity,
            tokenizer_sig, template_sig, model_capabilities(config)["backend"],
            hashlib.sha256(repr(config_obj).encode()).hexdigest(), kv_sig,
        )

    def prepare_prefix_cache(self, friendly_name, session_id, prompt_tokens, processor, config_obj,
                             *, has_image=False, cache_allowed=True, slot_id=None):
        """Return a cache and only the uncached token suffix when safe."""
        config = self.registry[friendly_name]
        backend = model_capabilities(config)["backend"]
        base = {"cache_hit_tokens": 0, "cache_status": "disabled", "identity": None,
                "session_id": session_id, "slot_id": slot_id, "cache_store": self.prefix_cache}
        if friendly_name not in self.loaded_models:
            raise RuntimeError("Model must be loaded before preparing a prompt cache.")
        model = self.loaded_models[friendly_name]["model"]
        target_lm = getattr(model, "language_model", model)
        context_limit = config.get("max_context_size", 8192)
        safe_kv_size = context_limit

        # Persistent slot caches back the auxiliary micro-model roles. They are
        # isolated from session caches and reuse only the shared common prefix.
        if slot_id and cache_allowed and not has_image and backend == "mlx_lm":
            probe_cache = make_prompt_cache(target_lm, max_kv_size=safe_kv_size)
            if supports_exact_prefix_cache(probe_cache):
                identity = self.cache_identity(friendly_name, processor, config_obj, probe_cache)
                plan = self.slot_cache.get(identity, slot_id, prompt_tokens)
                if plan is not None:
                    base.update(
                        cache=plan.cache,
                        prompt_suffix=plan.prompt_suffix,
                        cache_hit_tokens=plan.hit_tokens,
                        cache_status="hit",
                        identity=identity,
                        cache_store=self.slot_cache,
                        session_id=f"slot:{slot_id}",
                        slot_id=slot_id,
                    )
                    return base
                base.update(
                    cache=probe_cache,
                    prompt_suffix=tuple(prompt_tokens),
                    cache_status="miss",
                    identity=identity,
                    cache_store=self.slot_cache,
                    session_id=f"slot:{slot_id}",
                    slot_id=slot_id,
                )
                return base
        if not cache_allowed or not session_id or has_image or backend != "mlx_lm":
            base["cache_status"] = "unsupported_route" if session_id else "no_session"
            base["cache"] = make_prompt_cache(target_lm, max_kv_size=safe_kv_size)
            base["prompt_suffix"] = tuple(prompt_tokens)
            return base

        # Remove and validate the prior record before mutating its cache. A
        # mismatch drops the entry and starts cold; it can never append a full
        # prompt to a warmed cache.
        probe_cache = make_prompt_cache(target_lm)
        if not supports_exact_prefix_cache(probe_cache):
            if (config.get("state_snapshot_cache") and backend == "mlx_lm"
                    and supports_state_snapshot_cache(probe_cache)):
                identity = self.cache_identity(friendly_name, processor, config_obj, probe_cache)
                plan = self.state_snapshot_cache.take(identity, session_id, prompt_tokens)
                if plan is not None:
                    base.update(cache=plan.cache, prompt_suffix=plan.prompt_suffix,
                                cache_hit_tokens=plan.hit_tokens, cache_status="hit",
                                identity=identity, cache_store=self.state_snapshot_cache)
                    return base
                base.update(cache=probe_cache, prompt_suffix=tuple(prompt_tokens),
                            cache_status="miss", identity=identity,
                            cache_store=self.state_snapshot_cache)
                return base
            base["cache_status"] = "unsupported_kv_layout"
            base["cache"] = make_prompt_cache(target_lm, max_kv_size=safe_kv_size)
            base["prompt_suffix"] = tuple(prompt_tokens)
            return base
        identity = self.cache_identity(friendly_name, processor, config_obj, probe_cache)
        plan = self.prefix_cache.take(identity, session_id, prompt_tokens)
        if plan is not None:
            base.update(cache=plan.cache, prompt_suffix=plan.prompt_suffix,
                        cache_hit_tokens=plan.hit_tokens, cache_status="hit", identity=identity)
            return base
        base.update(cache=probe_cache, prompt_suffix=tuple(prompt_tokens),
                    cache_status="miss", identity=identity)
        return base

    def save_prefix_cache(self, plan, consumed_tokens, request_id=None):
        if plan.get("identity") is None or plan.get("cache_status") == "disabled":
            return False
        with self.lock:
            event = self._request_events.get(request_id)
            store = plan.get("cache_store", self.prefix_cache)
            if event is not None and event.is_set():
                if store is self.slot_cache:
                    store.invalidate(plan["identity"], plan.get("slot_id"))
                else:
                    store.invalidate(plan["identity"], plan.get("session_id"))
                return False
            if store is self.slot_cache:
                stored = store.put(plan["identity"], plan.get("slot_id"), consumed_tokens, plan["cache"])
            else:
                stored = store.put(plan["identity"], plan.get("session_id"), consumed_tokens, plan["cache"])
        if not stored:
            plan["cache_status"] = "not_reusable"
        plan["cache_stored"] = stored
        return stored

    def get_apc_route(self, friendly_name, model, processor, config_obj, session_id):
        """Return MLX-VLM's checked, bounded in-memory APC route when enabled."""
        config = self.registry[friendly_name]
        if not config.get("apc_cache") or not session_id:
            return None, None, ("no_session" if not session_id else "disabled")
        if config.get("kv_v_bits"):
            return None, None, "unsupported_kv_layout"
        if self.prefix_cache.byte_budget <= 0:
            return None, None, "disabled"
        bundle = self.loaded_models.get(friendly_name, {})
        check = bundle.get("apc_check")
        if check is None:
            try:
                from mlx_vlm.apc import self_check_model_apc
                check = self_check_model_apc(model, kv_bits=config.get("kv_v_bits"), log=True)
                bundle["apc_check"] = check
            except Exception as exc:
                logger.warning("APC self-check unavailable for %s: %s", friendly_name, exc)
                bundle["apc_check"] = False
                return None, None, "unsupported_kv_layout"
        if check is False or not getattr(check, "ok", False):
            return None, None, "unsupported_kv_layout"
        if self.apc_manager is None:
            try:
                from mlx_vlm.apc import from_env
                budget_gb = min(8.0, self.prefix_cache.byte_budget / float(1 << 30))
                self.apc_manager = from_env(
                    model_namespace="gobot",
                    overrides={
                        "enabled": True,
                        "disk_enabled": False,
                        "memory_max_gb": budget_gb,
                        "num_blocks": 128,
                    },
                )
            except Exception as exc:
                logger.warning("Could not initialize in-memory APC: %s", exc)
                return None, None, "unsupported_route"
        if self.apc_manager is None:
            return None, None, "unsupported_route"
        probe_cache = make_prompt_cache(getattr(model, "language_model", model))
        identity = self.cache_identity(friendly_name, processor, config_obj, probe_cache)
        tenant = hashlib.sha256(repr((identity, str(session_id))).encode()).hexdigest()
        return self.apc_manager, tenant, "miss"

    def create_request(self):
        request_id = f"worker-{uuid.uuid4().hex}"
        with self.lock:
            self._request_events[request_id] = threading.Event()
        return request_id

    def cancel_request(self, request_id):
        if request_id:
            with self.lock:
                event = self._request_events.get(request_id)
                if event is None:
                    return
                event.set()
                cache_key = self._request_cache_keys.get(request_id)
                if cache_key is not None:
                    cache_key[0].invalidate(*cache_key[1:])

    def track_request_cache(self, request_id, identity, session_id, store=None):
        if request_id and identity is not None and session_id:
            with self.lock:
                event = self._request_events.get(request_id)
                if event is None or event.is_set():
                    (store or self.prefix_cache).invalidate(identity, session_id)
                    return
                self._request_cache_keys[request_id] = (store or self.prefix_cache, identity, session_id)

    def finish_request(self, request_id):
        if request_id:
            with self.lock:
                cache_key = self._request_cache_keys.pop(request_id, None)
                event = self._request_events.pop(request_id, None)
                if event is not None and event.is_set() and cache_key is not None:
                    cache_key[0].invalidate(*cache_key[1:])

    def request_cancelled(self, request_id):
        if not request_id:
            return False
        with self.lock:
            event = self._request_events.get(request_id)
            return event is not None and event.is_set()

    def get_model_bundle(self, friendly_name, text_only=True):
        with self.worker_lock, self.lock:
            if friendly_name not in self.registry:
                raise ValueError(f"Model nickname '{friendly_name}' not found.")

            if friendly_name in self.loaded_models:
                bundle = self.loaded_models[friendly_name]
                if not text_only and bundle["is_text_only"]:
                    logger.info(f"👁️ Activating and hydrating Vision Tensors for '{friendly_name}'...")
                    if hasattr(bundle["model"], "vision_tower"):
                        mx.eval(bundle["model"].vision_tower.parameters())
                    bundle["is_text_only"] = False
                    
                return bundle["model"], bundle.get("draft_model"), bundle["processor"], bundle["config_obj"]

            config = self.registry[friendly_name]
            bundle_size = self._get_bundle_disk_size(config)
            
            # --- VRAM Gating Loop ---
            while True:
                available_ram = psutil.virtual_memory().available
                expected_need = bundle_size * 0.7 if text_only else bundle_size
                required_ram = expected_need + (1 * 1024 * 1024 * 1024)
                
                if available_ram >= required_ram: 
                    break
                if not self._evict_largest_bundle(): 
                    break

            logger.info(f"🚀 Loading target model '{friendly_name}'...")
            target_path = os.path.expanduser(config["model"])
            
            # 1. PEEK AT CONFIG TO DETERMINE QUANTIZATION MODE
            try:
                config_obj = load_config(target_path)
                is_tq = config_obj.get("quantization", {}).get("mode") == "turboquant"
            except Exception as e:
                logger.error(f"💥 Config load error:\n{traceback.format_exc()}")
                config_obj = {}
                is_tq = False

            # Inject YaRN / RoPE scaling overrides prior to model construction so
            # the micro-model can extend its native window without clipping tokens.
            if "rope_scaling" in config:
                target_max = config.get("max_context_size", 262144)
                orig_max = (
                    config_obj.get("max_position_embeddings")
                    or (config_obj.get("text_config", {}).get("max_position_embeddings") if isinstance(config_obj.get("text_config"), dict) else None)
                    or config["rope_scaling"].get("original_max_position_embeddings", 65536)
                )
                scaling = dict(config["rope_scaling"])
                if orig_max and target_max > orig_max:
                    scaling["factor"] = float(target_max) / float(orig_max)
                    scaling["original_max_position_embeddings"] = orig_max
                config_obj["rope_scaling"] = scaling
                config_obj["max_position_embeddings"] = target_max
                if "text_config" in config_obj and isinstance(config_obj["text_config"], dict):
                    config_obj["text_config"]["rope_scaling"] = scaling
                    config_obj["text_config"]["max_position_embeddings"] = target_max

            backend = model_capabilities(config)["backend"]
            # Backends are selected from registry metadata, not model object shape.
            if backend == "mlx_lm":
                if is_tq:
                    raise RuntimeError("TurboQuant is not supported by the configured mlx_lm backend.")
                from mlx_lm import load as load_lm
                try:
                    if _supports_keyword(load_lm, "model_config"):
                        model, processor = load_lm(target_path, model_config=config_obj)
                    else:
                        model, processor = load_lm(target_path)
                except Exception as e:
                    logger.warning(f"mlx_lm load failed for '{friendly_name}', falling back to mlx_vlm: {e}")
                    if _supports_keyword(load, "model_config"):
                        model, processor = load(target_path, lazy=True, strict=False, model_config=config_obj)
                    else:
                        model, processor = load(target_path, lazy=True, strict=False)
            # 2. SMART LOADER ROUTING (Integrated from TQ serve.py)
            elif is_tq:
                if not HAS_TQ:
                    raise RuntimeError(f"Model '{friendly_name}' requires TurboQuant, but turboquant-mlx-full is not installed.")
                
                logger.info(f"⚡ Routing to specialized TurboQuant loader...")
                model, processor = load_turboquant(target_path, lazy=True)
                
                # --- APPLY METAL CACHE LIMITER (From TQ serve.py) ---
                # Prevents massive OOM crashes and 80GB leaks during long chunked prefills
                wss = mx.device_info()["max_recommended_working_set_size"]
                active = mx.get_active_memory()
                headroom = wss - active
                
                if headroom < (8 * 1024**3):
                    # Cap cache to headroom minus 2GB reserve, floored at 256MB
                    limit = max(256 * 1024**2, int(headroom - (2 * 1024**3)))
                    mx.set_cache_limit(limit)
                    logger.info(f"📉 Metal cache capped to {limit / 1024**3:.2f} GB to prevent prefill OOM.")
            else:
                model, processor = load(target_path, lazy=True, strict=False)
            
            # 3. DRAFT MODEL LOADING
            draft_model = None
            if "draft_model" in config:
                draft_path = os.path.expanduser(config["draft_model"])
                try:
                    draft_cfg = load_config(draft_path)
                    is_draft_tq = draft_cfg.get("quantization", {}).get("mode") == "turboquant"
                except:
                    is_draft_tq = False
                
                if is_draft_tq and HAS_TQ:
                    logger.info(f"⚡ Routing Draft model to specialized TurboQuant loader...")
                    draft_model, _ = load_turboquant(draft_path, lazy=True)
                else:
                    if config.get("draft_kind") == "mtp":
                        logger.info(f"🚀 Loading Gemma Assistant MTP drafter...")
                    else:
                        logger.info(f"🚀 Loading standard Draft model...")
                    draft_model, _ = load(draft_path, lazy=True, strict=False)

            # 4. EVAL AND HYDRATE TENSORS
            if text_only:
                if hasattr(model, "language_model"):
                    mx.eval(model.language_model.parameters())
                else:
                    mx.eval(model.parameters())
            else:
                mx.eval(model.parameters())
                
            if draft_model:
                mx.eval(draft_model.parameters())

            # Propagate RoPE/max-context overrides onto the instantiated model so
            # the runtime attention layers match the injected config.
            if "rope_scaling" in config:
                target_ctx = config.get("max_context_size", 262144)
                for target in (model, getattr(model, "language_model", None)):
                    if target is None:
                        continue
                    if hasattr(target, "args"):
                        setattr(target.args, "max_position_embeddings", target_ctx)
                        if hasattr(target.args, "rope_scaling"):
                            setattr(target.args, "rope_scaling", config_obj.get("rope_scaling"))
                    if hasattr(target, "config"):
                        if isinstance(target.config, dict):
                            target.config["max_position_embeddings"] = target_ctx
                            target.config["rope_scaling"] = config_obj.get("rope_scaling")
                        else:
                            setattr(target.config, "max_position_embeddings", target_ctx)

            # 5. CHAT TEMPLATE APPLICATION
            try:
                chat_template_path = config.get("chat_template")
                if chat_template_path:
                    full_template_path = os.path.expanduser(chat_template_path)
                    if os.path.isfile(full_template_path):
                        with open(full_template_path, "r", encoding="utf-8") as f:
                            jinja_template_str = f.read()
                        processor.chat_template = jinja_template_str
                        if hasattr(processor, "tokenizer"):
                            processor.tokenizer.chat_template = jinja_template_str
            except Exception as e:
                logger.error(f"💥 Chat template load error:\n{traceback.format_exc()}")

            self.loaded_models[friendly_name] = {
                "model": model,
                "draft_model": draft_model,
                "processor": processor,
                "config_obj": config_obj,
                "size_bytes": bundle_size,
                "is_text_only": text_only,
                "weights_identity": self._weights_identity(config),
            }
            
            return model, draft_model, processor, config_obj

class ModelStatsTracker:
    def __init__(self, max_history: int = 500):
        self.max_history = max_history
        self.lock = threading.Lock()
        # Storage: { model_name: {"prefill_tps": [...], "gen_tps": [...]} }
        self.history: Dict[str, Dict[str, List[float]]] = {}

    def record(self, model_name: str, prefill_tps: Optional[float], gen_tps: Optional[float]):
        with self.lock:
            if model_name not in self.history:
                self.history[model_name] = {"prefill_tps": [], "gen_tps": []}
            
            # Append and maintain moving window
            p_list = self.history[model_name]["prefill_tps"]
            g_list = self.history[model_name]["gen_tps"]
            
            if prefill_tps is not None:
                p_list.append(prefill_tps)
            if gen_tps is not None:
                g_list.append(gen_tps)
            
            if len(p_list) > self.max_history:
                p_list.pop(0)
                g_list.pop(0)

    def get_stats(self) -> Dict[str, Any]:
        with self.lock:
            summary = {}
            for model_name, metrics in self.history.items():
                p_tps = metrics["prefill_tps"]
                g_tps = metrics["gen_tps"]
                
                if not p_tps:
                    continue

                def calc_aggregates(data: List[float]):
                    if not data:
                        return {"avg": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
                    return {
                        "avg": round(statistics.mean(data), 2),
                        "median": round(statistics.median(data), 2),
                        "min": round(min(data), 2),
                        "max": round(max(data), 2)
                    }

                summary[model_name] = {
                    "total_requests_recorded": len(g_tps),
                    "prefill_tok_per_sec": calc_aggregates(p_tps),
                    "generation_tok_per_sec": calc_aggregates(g_tps)
                }
            return summary

manager = DynamicMLXModelManager(MODEL_REGISTRY)
stats_tracker = ModelStatsTracker()

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup actions
    logger.info("🕒 Starting background idle model monitor...")
    asyncio.create_task(auto_unload_checker())
    yield
    # Shutdown actions (none needed)

app = FastAPI(
    title="Dynamic MLX-VLM Server (OpenAI & Anthropic Compatible, Multi-Threaded)",
    lifespan=lifespan
)

# --- CONCURRENCY LOCKS ---
API_LOCKS = {}

# All native MLX operations share one non-cancellable worker. Cancelling an HTTP
# task does not stop its native thread, so the next request cannot enter MLX
# until that worker actually returns.
NATIVE_WORKER = NativeWorker()
NATIVE_EXECUTOR = NATIVE_WORKER.executor

def get_inference_lock():
    """Forces all text generations to run sequentially to prevent VRAM spikes."""
    if "inference" not in API_LOCKS:
        API_LOCKS["inference"] = asyncio.Lock()
    return API_LOCKS["inference"]

def get_embedding_semaphore():
    """Allows up to 2 concurrent embedding models to run simultaneously."""
    if "embedding" not in API_LOCKS:
        API_LOCKS["embedding"] = asyncio.Semaphore(2)
    return API_LOCKS["embedding"]
# -------------------------

import re

def parse_and_clean_tool_calls(response_text: str):
    """Compatibility wrapper; malformed calls remain in text and are logged."""
    parsed = parse_model_output(response_text)
    for parse_error in parsed.errors:
        logger.warning("Tool-call parse error: %s", parse_error)
    return parsed.content, parsed.tool_calls


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    raw_body = await request.body()
    body_str = raw_body.decode("utf-8", errors="ignore")
    logger.error(f"❌ Invalid Request Payload: {exc.errors()}")
    return JSONResponse(status_code=400, content={"detail": exc.errors(), "body": body_str})

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

class ChatCompletionRequest(BaseModel):
    model: str
    messages: List[Any]
    tools: Optional[List[Any]] = None
    max_tokens: Optional[int] = Field(default=8192, ge=1)
    temperature: Optional[float] = Field(default=0.7, ge=0.0, le=2.0)
    top_p: Optional[float] = Field(default=1.0, ge=0.0, le=1.0)
    user: Optional[str] = Field(default=None)
    session_id: Optional[str] = None
    slot_id: Optional[str] = None
    slot: Optional[str] = None
    request_id: Optional[str] = None
    thinking: Optional[Union[bool, str, Dict[str, Any]]] = None
    preserve_thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    top_k: Optional[int] = Field(default=None, ge=1)
    p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    stream: Optional[bool] = Field(default=False)
    dflash_block_size: Optional[int] = Field(default=None)
    draft_block_size: Optional[StrictInt] = Field(default=None, ge=2, le=8)
    dflash_reasoning_effort: Optional[str] = Field(default=None)

class AnthropicMessage(BaseModel):
    role: str
    content: Any

class AnthropicMessagesRequest(BaseModel):
    model: str
    messages: List[AnthropicMessage]
    system: Any = None
    max_tokens: int = Field(default=4096, ge=1)
    temperature: Optional[float] = Field(default=1.0, ge=0.0, le=1.0)
    top_p: Optional[float] = Field(default=1.0, ge=0.0, le=1.0)
    tools: Optional[List[Any]] = None
    metadata: Optional[Dict[str, Any]] = None
    session_id: Optional[str] = None
    slot_id: Optional[str] = None
    slot: Optional[str] = None
    request_id: Optional[str] = None
    thinking: Optional[Union[bool, str, Dict[str, Any]]] = None
    preserve_thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    top_k: Optional[int] = Field(default=None, ge=1)
    p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    stream: Optional[bool] = Field(default=False)
    dflash_block_size: Optional[int] = Field(default=None)
    draft_block_size: Optional[StrictInt] = Field(default=None, ge=2, le=8)
    dflash_reasoning_effort: Optional[str] = Field(default=None)

class OllamaMessage(BaseModel):
    role: str
    content: str
    images: Optional[List[str]] = None
    tool_calls: Optional[List[Any]] = None
    tool_call_id: Optional[str] = None
    thinking: Optional[str] = None

class OllamaChatRequest(BaseModel):
    model: str
    messages: List[OllamaMessage]
    stream: Optional[bool] = True
    format: Optional[Union[str, Dict[str, Any]]] = None
    options: Optional[Dict[str, Any]] = None
    tools: Optional[List[Any]] = None
    keep_alive: Optional[Union[int, str]] = None
    session_id: Optional[str] = None
    slot_id: Optional[str] = None
    slot: Optional[str] = None
    request_id: Optional[str] = None
    thinking: Optional[Union[bool, str, Dict[str, Any]]] = None
    preserve_thinking: Optional[bool] = None
    reasoning_effort: Optional[str] = None
    chat_template_kwargs: Optional[Dict[str, Any]] = None
    draft_block_size: Optional[StrictInt] = Field(default=None, ge=2, le=8)

class OllamaShowRequest(BaseModel):
    name: Optional[str] = None
    model: Optional[str] = None
    verbose: Optional[bool] = False

class OllamaEmbedRequest(BaseModel):
    model: str
    input: Optional[Union[str, List[str]]] = None
    prompt: Optional[str] = None
    keep_alive: Optional[Union[int, str]] = None

class EmbeddingRequest(BaseModel):
    model: str
    input: Union[str, List[str]]
    user: Optional[str] = None


# =========================================================
# SYNCHRONOUS WORKERS (To be run in background threads)
# =========================================================

def _sync_execute_generation_inner(
    model_name: str, 
    formatted_messages: list, 
    has_image: bool, 
    tools: list, 
    max_tokens: int, 
    temperature: float, 
    top_p: float, 
    session_id: str,
    dflash_block_size: Optional[int] = None,
    draft_block_size: Optional[int] = None,
    dflash_reasoning_effort: Optional[str] = None,
    top_k: Optional[int] = None,
    thinking: Any = None,
    preserve_thinking: Optional[bool] = None,
    reasoning_effort: Optional[str] = None,
    chat_template_kwargs: Optional[Dict[str, Any]] = None,
    request_id: Optional[str] = None,
    slot_id: Optional[str] = None,
    _worker_request_id: Optional[str] = None,
    _on_delta=None,
):
    """The synchronous MLX loop, owned until native generation really returns."""
    friendly_name = model_name.lower().replace(":latest", "")
    if friendly_name not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Model '{model_name}' not supported.")
    cancellation_id = _worker_request_id
    if manager.request_cancelled(cancellation_id):
        logger.info("Skipping cancelled request before model execution.")
        return None

    model_last_accessed[friendly_name] = time.time()
    config_data = MODEL_REGISTRY[friendly_name]
    logger.info("Starting inference request_id=%s model=%s", request_id or "(unset)", friendly_name)
    is_mtp_profile = config_data.get("draft_kind") == "mtp"
    has_dflash_profile = bool(config_data.get("draft_model")) and not is_mtp_profile
    if draft_block_size is not None and not is_mtp_profile:
        raise HTTPException(status_code=400, detail="draft_block_size is supported only by configured MTP models.")
    if is_mtp_profile:
        if not config_data.get("draft_model"):
            raise HTTPException(status_code=400, detail="This model profile has no configured MTP drafter.")
        if draft_block_size is not None and dflash_block_size is not None:
            raise HTTPException(status_code=400, detail="Use only one of draft_block_size or dflash_block_size for an MTP model.")
        requested_mtp_block_size = draft_block_size if draft_block_size is not None else dflash_block_size
        try:
            effective_draft_block_size = resolve_draft_block_size(
                requested_mtp_block_size, default=config_data.get("draft_block_size", 4)
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    else:
        effective_draft_block_size = None
        dflash_available = (
            has_dflash_profile and HAS_DFLASH and top_k is None
            and _supports_keyword(stream_dflash_generate, "prefill_step_size")
        )
        if dflash_block_size is not None and not dflash_available:
            raise HTTPException(status_code=400, detail="dflash_block_size is unsupported for this model route.")
    template_defaults = dict(config_data.get("chat_template_defaults") or {})
    if config_data.get("default_reasoning") and "enable_thinking" not in template_defaults:
        template_defaults["enable_thinking"] = True
    try:
        template_options = resolve_chat_template_options(
            config_data.get("family", "generic"),
            thinking=thinking,
            preserve_thinking=preserve_thinking,
            chat_template_kwargs=chat_template_kwargs,
            reasoning_effort=reasoning_effort,
            defaults=template_defaults,
        )
        reserved_template_options = {"tools", "tokenize", "add_generation_prompt"}
        conflicts = reserved_template_options.intersection(template_options)
        if conflicts:
            names = ", ".join(sorted(conflicts))
            raise ValueError(f"chat_template_kwargs cannot override server-controlled fields: {names}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    model, draft_model, processor, config_obj = manager.get_model_bundle(friendly_name, text_only=(not has_image))
    if is_mtp_profile and draft_model is None:
        raise HTTPException(status_code=400, detail="The configured MTP drafter is unavailable.")
    
    try:
        template_input = template_messages(formatted_messages, config_data.get("family", "generic"))
    except (ValueError, json.JSONDecodeError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid tool history: {e}")

    try:
        if model_capabilities(config_data)["backend"] == "mlx_lm":
            conversation = []
            for message in template_input:
                item = dict(message)
                content = item.get("content", [])
                if isinstance(content, list):
                    item["content"] = "\n".join(
                        part.get("text", "") for part in content
                        if isinstance(part, dict) and part.get("type") == "text"
                    )
                conversation.append(item)
            if not hasattr(processor, "apply_chat_template"):
                raise RuntimeError("mlx_lm tokenizer does not provide a chat template")
            template_kwargs = {
                "tokenize": False, "add_generation_prompt": True, "tools": tools,
                **template_options,
            }
            final_prompt = processor.apply_chat_template(conversation, **template_kwargs)
        else:
            final_prompt = apply_chat_template(
                processor,
                config_obj,
                template_input,
                tools=tools,
                num_images=1 if has_image else 0,
                **template_options
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"💥 Chat template formatting error:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Failed applying chat template: {str(e)}")

    tokenizer = getattr(processor, "tokenizer", processor)
    prompt_token_ids = encode_prompt(tokenizer, final_prompt)
    prompt_tokens = len(prompt_token_ids)
    max_tokens = int(max_tokens) if max_tokens is not None else 8192
    try:
        effective_token_budget(
            int(config_data.get("max_context_size", 8192)), prompt_tokens, int(max_tokens)
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    # Prefix reuse is limited to exact text-only mlx_lm caches. Unknown or
    # hybrid cache layouts still receive a fresh request-local cache.
    cache_plan = manager.prepare_prefix_cache(
        friendly_name, session_id, prompt_token_ids, processor, config_obj,
        has_image=has_image,
        cache_allowed=(config_data.get("prompt_cache", False) and not draft_model
                       and not config_data.get("kv_v_bits")),
        slot_id=slot_id,
    )
    tracking_key = slot_id if cache_plan.get("cache_store") is manager.slot_cache else cache_plan.get("session_id")
    manager.track_request_cache(cancellation_id, cache_plan.get("identity"), tracking_key,
                                cache_plan.get("cache_store"))
    prompt_cache = cache_plan["cache"]

    # --- TURBOQUANT KV CACHE COMPRESSION ---
    if prompt_cache and HAS_TQ and config_data.get("kv_v_bits"):
        try:
            from turboquant_mlx.layers.polar_kv_cache import convert_cache_to_turboquant
            
            k_bits = config_data.get("kv_k_bits", 8)
            v_bits = config_data["kv_v_bits"]
            min_tokens = config_data.get("kv_min_tokens", 128)
            group_size = config_data.get("kv_group_size", 64)
            
            logger.info(
                f"🗜️ Compressing KV Cache for '{friendly_name}' -> "
                f"K:{k_bits}bit / V:{v_bits}bit (sink={min_tokens}, group={group_size})"
            )
            
            # Removed fused=False argument
            prompt_cache = convert_cache_to_turboquant(
                prompt_cache,
                k_bits=k_bits,
                v_bits=v_bits,
                group_size=group_size,
                min_tokens_before_quant=min_tokens
            )
        except Exception as e:
            logger.warning(f"⚠️️ Could not apply TurboQuant KV cache quantization: {e}")

    try:
        start_time = time.time()
        mx.clear_cache()
        
        safe_prefill = configured_prefill_step(config_data)
        
        # --- GENERATION ROUTING (DFLASH VS STANDARD) ---
        response_text = ""
        stream_parser_family = config_data.get("tool_call_parser", config_data.get("family", "generic"))
        stream_family_lower = str(stream_parser_family).lower()
        if stream_family_lower.startswith("qwen"):
            stream_reasoning_suffix = "<think>\n"
        elif stream_family_lower.startswith("gemma"):
            stream_reasoning_suffix = "<|channel>thought\n"
        else:
            stream_reasoning_suffix = None
        stream_reasoning_prefilled = (
            stream_reasoning_suffix is not None
            and isinstance(final_prompt, str)
            and final_prompt.endswith(stream_reasoning_suffix)
        )
        safe_text = IncrementalProtocolFilter(
            stream_parser_family, reasoning_prefilled=stream_reasoning_prefilled
        )

        def publish_text(fragment):
            safe = safe_text.push(str(fragment or ""))
            if _on_delta is not None:
                if safe.get("content"):
                    _on_delta({"content": safe["content"]})
                if safe.get("reasoning"):
                    _on_delta({"reasoning": safe["reasoning"]})

        gen_tokens = None
        generated_token_ids = []
        
        is_mtp = config_data.get("draft_kind") == "mtp"
        speculation_snapshot = (
            snapshot_speculation_stats(draft_model) if is_mtp and draft_model is not None else None
        )
        speculation_metrics = None
        if is_mtp:
            speculation_metrics = {
                "draft_block_size": effective_draft_block_size,
                "rounds": None,
                "accepted": None,
                "drafted": None,
                "acceptance_rate": None,
            }
        apc_manager = None
        apc_stats_before = None
        apc_status = None
        
        # Track timing split
        prefill_tps = None
        gen_tps = None
        native_finish_reason = None
        prefill_timing_tokens = None

        # Route 1: DFlash2
        if (draft_model and HAS_DFLASH and not is_mtp and top_k is None
                and _supports_keyword(stream_dflash_generate, "prefill_step_size")):
            b_size = dflash_block_size or config_data.get("dflash_block_size", 5)
            r_effort = dflash_reasoning_effort or config_data.get("dflash_reasoning_effort", "medium")
            
            dflash_gen = stream_dflash_generate(
                model=model, draft_model=draft_model, processor=processor,
                prompt=final_prompt, max_tokens=max_tokens, temp=temperature,
                top_p=top_p, block_size=b_size, reasoning_effort=r_effort,
                prompt_cache=prompt_cache, prefill_step_size=safe_prefill
            )
            
            last_dflash_chunk = None
            try:
                for chunk in dflash_gen:
                    if manager.request_cancelled(cancellation_id):
                        return None
                    last_dflash_chunk = chunk
                    chunk_text = chunk if isinstance(chunk, str) else chunk.text
                    response_text += chunk_text
                    publish_text(chunk_text)
                    token = getattr(chunk, "token", None)
                    if token is not None:
                        generated_token_ids.append(int(token))
            finally:
                close = getattr(dflash_gen, "close", None)
                if callable(close):
                    close()
            
            gen_tokens = getattr(last_dflash_chunk, "generation_tokens", None)
            if gen_tokens is not None:
                gen_tokens = int(gen_tokens)
            if gen_tokens is None:
                gen_tokens = len(generated_token_ids) if generated_token_ids else None
            native_finish_reason = getattr(last_dflash_chunk, "finish_reason", None)
            prefill_tps = getattr(last_dflash_chunk, "prompt_tps", None)
            gen_tps = getattr(last_dflash_chunk, "generation_tps", None)
            # If DFlash only yields text, the token counts/rates remain unknown.

        # Route 2: Native MLX (Autoregressive or MTP Speculative Decoding)
        else:
            is_vlm = bool(config_data.get("vision", False))
            if has_image and not is_vlm:
                raise HTTPException(status_code=400, detail=f"Model '{friendly_name}' does not declare vision support.")
            
            if is_vlm:
                # --- MULTIMODAL VLM ROUTE ---
                gen_kwargs = {
                    "model": model,
                    "processor": processor,
                    "prompt": final_prompt,
                    "max_tokens": max_tokens,
                    "temp": temperature,
                    "top_p": top_p,
                    "repetition_penalty": 1.15,
                    "repetition_context_size": 200,
                    "verbose": True,
                    "prefill_step_size": safe_prefill,
                    "prompt_cache": prompt_cache
                }
                if top_k is not None:
                    gen_kwargs["top_k"] = top_k

                if config_data.get("apc_cache"):
                    apc_manager, apc_tenant, apc_status = manager.get_apc_route(
                        friendly_name, model, processor, config_obj, session_id
                    )
                    if apc_manager is not None:
                        gen_kwargs["apc_manager"] = apc_manager
                        gen_kwargs["apc_tenant"] = apc_tenant
                        apc_stats_before = (
                            apc_manager.stats.stores,
                            apc_manager.stats.exact_stores,
                        )
                    else:
                        cache_plan["cache_status"] = apc_status
                
                if draft_model and is_mtp:
                    gen_kwargs["draft_model"] = draft_model
                    gen_kwargs["draft_kind"] = "mtp"
                    gen_kwargs["draft_block_size"] = effective_draft_block_size

                if _on_delta is None:
                    generation_result = generate(**gen_kwargs)
                    if manager.request_cancelled(cancellation_id):
                        if apc_manager is not None:
                            manager.apc_manager = None
                        return None
                    response_text = generation_result.text
                else:
                    from mlx_vlm import stream_generate as stream_vlm_generate
                    generation_result = None
                    vlm_stream = stream_vlm_generate(**gen_kwargs)
                    try:
                        for generation_result in vlm_stream:
                            if manager.request_cancelled(cancellation_id):
                                if apc_manager is not None:
                                    manager.apc_manager = None
                                return None
                            response_text += generation_result.text
                            publish_text(generation_result.text)
                            token = getattr(generation_result, "token", None)
                            if token is not None:
                                generated_token_ids.append(int(token))
                    finally:
                        close = getattr(vlm_stream, "close", None)
                        if callable(close):
                            close()
                    if generation_result is None:
                        raise RuntimeError("VLM stream ended without a generation result")
                gen_tokens = getattr(generation_result, "generation_tokens", None)
                if gen_tokens is not None:
                    gen_tokens = int(gen_tokens)
                reported_prompt_tokens = getattr(generation_result, "prompt_tokens", None)
                if reported_prompt_tokens is not None:
                    prompt_tokens = int(reported_prompt_tokens)
                    # mlx-vlm reports throughput using the complete prompt
                    # length, including an APC-reused prefix.
                    prefill_timing_tokens = prompt_tokens
                
                prefill_tps = getattr(generation_result, "prompt_tps", None)
                gen_tps = getattr(generation_result, "generation_tps", None)
                native_finish_reason = getattr(generation_result, "finish_reason", None)
                if is_mtp:
                    speculation_metrics = {
                        "draft_block_size": effective_draft_block_size,
                        **speculation_stats_since(draft_model, speculation_snapshot),
                    }
                if apc_manager is not None:
                    cache_plan["cache_hit_tokens"] = int(getattr(generation_result, "cached_tokens", 0) or 0)
                    cache_plan["cache_status"] = "hit" if cache_plan["cache_hit_tokens"] else apc_status
                    cache_plan["cache_stored"] = (
                        apc_manager.stats.stores > apc_stats_before[0]
                        or apc_manager.stats.exact_stores > apc_stats_before[1]
                    )
                
            else:
                # --- PURE TEXT ROUTE (TurboQuant, MoE & Standard Text Models) ---
                from mlx_lm import stream_generate
                try:
                    from mlx_lm.sample_utils import make_sampler
                    sampler_kwargs = {"temp": temperature, "top_p": top_p}
                    if top_k is not None:
                        sampler_kwargs["top_k"] = top_k
                    try:
                        sampler = make_sampler(**sampler_kwargs)
                    except TypeError:
                        if top_k is None:
                            raise
                        logger.warning("Installed MLX sampler does not support top_k; falling back to temperature/top_p.")
                        sampler = make_sampler(temp=temperature, top_p=top_p)
                except ImportError:
                    sampler = None

                logger.info("🚀 Initiating pure-text generation stream...")
                
                # --- MOE / LanguageModelOutput UNWRAPPER ---
                # Mellum 2.1 returns a LanguageModelOutput container with routing states.
                # This proxy strips the container and returns raw logits for MLX slicing.
                class LogitUnwrapperProxy:
                    def __init__(self, target_model):
                        self._model = target_model
                    def __call__(self, *args, **kwargs):
                        out = self._model(*args, **kwargs)
                        if hasattr(out, "logits") and not isinstance(out, (tuple, list)):
                            return out.logits
                        return out
                    def __getattr__(self, name):
                        return getattr(self._model, name)
                        
                safe_model = LogitUnwrapperProxy(model)
                # -------------------------------------------
                
                step_kwargs = {
                    "prompt": list(cache_plan["prompt_suffix"]),
                    "model": safe_model,
                    "tokenizer": tokenizer,
                    "max_tokens": max_tokens,
                    "prefill_step_size": safe_prefill,
                }
                if sampler:
                    step_kwargs["sampler"] = sampler
                else:
                    step_kwargs["temp"] = temperature
                    step_kwargs["top_p"] = top_p
                    
                if prompt_cache:
                    step_kwargs["prompt_cache"] = prompt_cache

                # Cache only the no-generation-prompt portion that is stable
                # when this assistant turn is rendered as conversation history.
                snapshot_prompt_cache = (
                    cache_plan.get("cache_store") is manager.state_snapshot_cache
                    and cache_plan.get("identity") is not None
                )
                checkpoint_attempted = False
                stable_prefix_length = None
                snapshot_boundary = None
                snapshot_boundary_expected = False
                if snapshot_prompt_cache:
                    stable_prefix_length = _mellum_stable_prefix_length(
                        processor, conversation, tools, template_options,
                        final_prompt, prompt_token_ids, tokenizer,
                    )
                    offsets = cache_offsets(prompt_cache)
                    suffix_tokens = tuple(cache_plan["prompt_suffix"])
                    if (stable_prefix_length is not None and offsets and len(set(offsets)) == 1
                            and offsets[0] + len(suffix_tokens) == len(prompt_token_ids)):
                        snapshot_boundary = _last_prefill_snapshot_boundary(
                            offsets[0], len(suffix_tokens), safe_prefill, stable_prefix_length
                        )
                    progress_callback_supported = _supports_prompt_progress_callback(stream_generate)
                    snapshot_boundary_expected = (
                        snapshot_boundary is not None and progress_callback_supported
                    )

                    def save_prompt_checkpoint(processed, total):
                        nonlocal checkpoint_attempted
                        if (checkpoint_attempted or snapshot_boundary_expected is False
                                or snapshot_boundary is None):
                            return
                        expected_offset, expected_processed = snapshot_boundary
                        if total != len(suffix_tokens) or processed != expected_processed:
                            return
                        checkpoint_attempted = True
                        current_offsets = cache_offsets(prompt_cache)
                        if (current_offsets is None or not current_offsets
                                or len(set(current_offsets)) != 1
                                or current_offsets[0] != expected_offset
                                or manager.request_cancelled(cancellation_id)):
                            return
                        consumed_prefix = tuple(prompt_token_ids[:expected_offset])
                        if len(consumed_prefix) != expected_offset:
                            return
                        cache_plan["cache_stored"] = manager.save_prefix_cache(
                            cache_plan, consumed_prefix, cancellation_id
                        )

                    if snapshot_boundary_expected:
                        step_kwargs["prompt_progress_callback"] = save_prompt_checkpoint
                
                # Do not inject prompt_lookup_num_tokens here:
                # mlx_lm generate_step() strictly rejects external n-gram arguments.
                streamer = stream_generate(**step_kwargs)
                
                response_text = ""
                last_generation_response = None
                
                try:
                    for response in streamer:
                        if manager.request_cancelled(cancellation_id):
                            return None
                        model_last_accessed[friendly_name] = time.time()
                        last_generation_response = response

                        chunk = response.text if hasattr(response, "text") else str(response)
                        response_text += chunk
                        publish_text(chunk)
                        token = getattr(response, "token", None)
                        if token is not None:
                            generated_token_ids.append(int(token))
                            if snapshot_prompt_cache and not checkpoint_attempted:
                                checkpoint_attempted = True
                                # If no exact prefill callback boundary exists,
                                # permit a first-yield snapshot only when its
                                # consumed token prefix is still wholly stable.
                                if not snapshot_boundary_expected and stable_prefix_length is not None:
                                    consumed_tokens = _consumed_snapshot_tokens(
                                        prompt_token_ids, generated_token_ids, prompt_cache
                                    )
                                    if (consumed_tokens is not None
                                            and len(consumed_tokens) <= stable_prefix_length
                                            and not manager.request_cancelled(cancellation_id)):
                                        cache_plan["cache_stored"] = manager.save_prefix_cache(
                                            cache_plan, consumed_tokens, cancellation_id
                                        )
                finally:
                    close = getattr(streamer, "close", None)
                    if callable(close):
                        close()
                
                gen_tokens = getattr(last_generation_response, "generation_tokens", None)
                if gen_tokens is None and generated_token_ids:
                    gen_tokens = len(generated_token_ids)
                if last_generation_response is not None:
                    prefill_tps = getattr(last_generation_response, "prompt_tps", None)
                    gen_tps = getattr(last_generation_response, "generation_tps", None)
                    native_finish_reason = getattr(last_generation_response, "finish_reason", None)

        # Persist only the exact prefix known to have entered every cache
        # layer. The ordinary full-KV route still excludes its final sampled
        # token; state snapshots are committed at a verified stable prefill
        # boundary, with a constrained first-yield fallback only when no such
        # progress boundary is available.
        cancelled = manager.request_cancelled(cancellation_id)
        cache_stored = False
        if not cancelled and cache_plan.get("identity") is not None:
            if cache_plan.get("cache_store") is manager.state_snapshot_cache:
                cache_stored = bool(cache_plan.get("cache_stored", False))
                if not cache_stored:
                    cache_plan["cache_status"] = "not_reusable"
                    cache_plan["cache_stored"] = False
            elif generated_token_ids:
                consumed_tokens = tuple(prompt_token_ids) + tuple(generated_token_ids[:-1])
                cache_stored = manager.save_prefix_cache(cache_plan, consumed_tokens, cancellation_id)

        # Refresh activity timestamp at completion
        model_last_accessed[friendly_name] = time.time()

        # RECORD METRICS
        stats_tracker.record(friendly_name, prefill_tps, gen_tps)
        
        duration = time.time() - start_time
        prefill_label = f"{prefill_tps:.1f}" if prefill_tps is not None else "n/a"
        generation_label = f"{gen_tps:.1f}" if gen_tps is not None else "n/a"
        logger.info(f"⚡ Completed in {duration:.2f}s | Prefill: {prefill_label} tok/s | Gen: {generation_label} tok/s")
        
        parser_family = config_data.get("tool_call_parser", config_data.get("family", "generic"))
        parser_family_lower = str(parser_family).lower()
        if parser_family_lower.startswith("qwen"):
            reasoning_prefill_suffix = "<think>\n"
        elif parser_family_lower.startswith("gemma"):
            reasoning_prefill_suffix = "<|channel>thought\n"
        else:
            reasoning_prefill_suffix = None
        reasoning_prefilled = (
            reasoning_prefill_suffix is not None
            and isinstance(final_prompt, str)
            and final_prompt.endswith(reasoning_prefill_suffix)
        )
        parsed = parse_model_output(
            response_text,
            family=parser_family,
            max_tokens=max_tokens,
            generated_tokens=gen_tokens,
            finish_reason=native_finish_reason,
            tools=tools,
            reasoning_prefilled=reasoning_prefilled,
        )
        if _on_delta is not None:
            safe_suffix = safe_text.finish(parsed.content, parsed.reasoning or "")
            if safe_suffix.get("content"):
                _on_delta({"content": safe_suffix["content"]})
            if safe_suffix.get("reasoning"):
                _on_delta({"reasoning": safe_suffix["reasoning"]})
        for parse_error in parsed.errors:
            logger.warning("Tool-call parse error: %s", parse_error)
        actual_prefill_tokens = max(0, prompt_tokens - cache_plan["cache_hit_tokens"])
        timing_prefill_tokens = (
            prefill_timing_tokens if prefill_timing_tokens is not None else actual_prefill_tokens
        )
        if apc_manager is not None:
            cache_resident_bytes = apc_manager.resident_bytes()
            cache_budget_bytes = apc_manager.memory_max_bytes
        else:
            cache_store = cache_plan.get("cache_store", manager.prefix_cache)
            cache_resident_bytes = cache_store.resident_bytes
            cache_budget_bytes = cache_store.byte_budget
        metrics = {
            "slot_id": slot_id,
            "cache_status": cache_plan["cache_status"],
            "cached_tokens": cache_plan["cache_hit_tokens"],
            "cache_hit": cache_plan["cache_hit_tokens"] > 0,
            "cache_stored": cache_plan.get("cache_stored", cache_stored),
            "cache_resident_bytes": cache_resident_bytes,
            "cache_budget_bytes": cache_budget_bytes,
            "prefill_step_size": safe_prefill,
            "prefill_tokens": actual_prefill_tokens,
            "prompt_per_second": prefill_tps,
            "predicted_per_second": gen_tps,
            "timings": {
                "prompt_n": actual_prefill_tokens,
                "predicted_n": gen_tokens,
                "cache_n": cache_plan["cache_hit_tokens"],
                "cache_reuse": cache_plan["cache_hit_tokens"],
                "prompt_per_second": prefill_tps,
                "predicted_per_second": gen_tps,
                "prompt_ms": (timing_prefill_tokens * 1000.0 / prefill_tps) if prefill_tps and prefill_tps > 0 else None,
                "predicted_ms": (gen_tokens * 1000.0 / gen_tps) if gen_tokens is not None and gen_tps and gen_tps > 0 else None,
            },
        }
        if speculation_metrics is not None:
            metrics["speculation"] = speculation_metrics
        return parsed.content, parsed.tool_calls, prompt_tokens, gen_tokens, parsed.reasoning, parsed.finish_reason, metrics

    except HTTPException:
        if "apc_manager" in locals() and apc_manager is not None:
            manager.apc_manager = None
        raise
    except Exception as e:
        if "apc_manager" in locals() and apc_manager is not None:
            # A failed native call may have left APC block ownership ambiguous.
            manager.apc_manager = None
        logger.error(f"💥 Inference generation error:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {str(e)}")


def _sync_execute_generation(*args, **kwargs):
    worker_request_id = kwargs.get("_worker_request_id")
    try:
        with manager.worker_lock:
            return _sync_execute_generation_inner(*args, **kwargs)
    finally:
        manager.finish_request(worker_request_id)


def _embedding_token_limit(model, processor, config_obj, registry_config):
    """Use the narrowest configured, model, and tokenizer sequence limit."""
    limits = []

    def add_limit(value):
        try:
            value = int(value)
        except (TypeError, ValueError, OverflowError):
            return
        # Tokenizers sometimes use huge sentinel values for "unbounded".
        if 0 < value < 1_000_000_000:
            limits.append(value)

    add_limit(registry_config.get("max_context_size"))
    candidates = [config_obj, getattr(model, "config", None)]
    tokenizer = getattr(processor, "tokenizer", processor)
    candidates.append(tokenizer)
    for candidate in candidates:
        if candidate is None:
            continue
        for key in ("max_position_embeddings", "model_max_length", "max_seq_len"):
            value = candidate.get(key) if isinstance(candidate, dict) else getattr(candidate, key, None)
            add_limit(value)
    return min(limits) if limits else 8192


def _call_with_attention_mask(function, input_ids, attention_mask):
    """Pass masks when a model method advertises support, preserving older wrappers."""
    try:
        parameters = inspect.signature(function).parameters.values()
        supports_mask = any(
            p.name == "attention_mask" or p.kind == inspect.Parameter.VAR_KEYWORD
            for p in parameters
        )
    except (TypeError, ValueError):
        supports_mask = False
    if supports_mask:
        return function(input_ids, attention_mask=attention_mask)
    return function(input_ids)


def _embedding_result_value(output):
    if isinstance(output, dict):
        return output.get("text_embeds"), output.get("last_hidden_state")
    return getattr(output, "text_embeds", None), getattr(output, "last_hidden_state", None)


def _masked_mean_pool(hidden_states, attention_mask):
    expanded = mx.expand_dims(attention_mask, -1)
    expanded = mx.broadcast_to(expanded, hidden_states.shape).astype(mx.float32)
    summed = mx.sum(hidden_states * expanded, axis=1)
    counts = mx.maximum(mx.sum(expanded, axis=1), 1e-9)
    return summed / counts


def _compute_embeddings(model, processor, config_obj, registry_config, inputs):
    """Tokenize once and use the model's semantic embedding output when available."""
    if not inputs:
        raise HTTPException(status_code=400, detail="Embedding input must contain at least one item.")

    tokenizer = getattr(processor, "tokenizer", processor)
    batch = tokenizer(inputs, padding=True, truncation=False, return_tensors="np")
    input_ids = mx.array(batch["input_ids"])
    attention_values = batch.get("attention_mask")
    if attention_values is None:
        # With no tokenizer mask, all positions are considered valid. A padded
        # batch should provide a mask; this fallback keeps single-item tokenizers usable.
        attention_values = [[1] * int(input_ids.shape[-1]) for _ in range(int(input_ids.shape[0]))]
    attention_mask = mx.array(attention_values)

    limit = _embedding_token_limit(model, processor, config_obj, registry_config)
    input_length = int(input_ids.shape[-1])
    if input_length > limit:
        raise HTTPException(
            status_code=400,
            detail=f"Embedding input uses up to {input_length} tokens, exceeding the {limit}-token model limit.",
        )

    embeddings = None
    embed_method = getattr(model, "embed", None)
    if callable(embed_method):
        output = _call_with_attention_mask(embed_method, input_ids, attention_mask)
        semantic_embeddings, hidden_states = _embedding_result_value(output)
        embeddings = semantic_embeddings if semantic_embeddings is not None else hidden_states
        if embeddings is None:
            embeddings = output
    else:
        output = _call_with_attention_mask(model, input_ids, attention_mask)
        semantic_embeddings, hidden_states = _embedding_result_value(output)
        if semantic_embeddings is not None:
            embeddings = semantic_embeddings
        else:
            if hidden_states is None and isinstance(output, tuple) and output:
                output = output[0]
            elif hidden_states is not None:
                output = hidden_states
            if len(getattr(output, "shape", ())) == 3:
                embeddings = _masked_mean_pool(output, attention_mask)
            else:
                embeddings = output

    if len(getattr(embeddings, "shape", ())) == 3:
        embeddings = _masked_mean_pool(embeddings, attention_mask)
    mx.eval(embeddings)
    return batch, input_ids, embeddings, embeddings.tolist(), sum(
        sum(int(value) for value in row) for row in attention_values
    ), limit


def _embedding_cleanup():
    """Keep historical eager cleanup by default; allow isolated benchmark toggles."""
    if os.environ.get("GOBOT_EMBEDDING_GC_COLLECT", "1").strip().lower() not in {"0", "false", "no", "off"}:
        gc.collect()
    if os.environ.get("GOBOT_EMBEDDING_CLEAR_METAL_CACHE", "1").strip().lower() in {"0", "false", "no", "off"}:
        return
    if hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
        mx.metal.clear_cache()
    else:
        mx.clear_cache()


def _sync_create_embeddings_inner(request: EmbeddingRequest):
    friendly_name = request.model.lower().replace(":latest", "")
    if friendly_name not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Model '{request.model}' not supported.")

    model_last_accessed[friendly_name] = time.time()
    start_time = time.time()
    model, _, processor, config_obj = manager.get_model_bundle(friendly_name, text_only=True)
    inputs = request.input if isinstance(request.input, list) else [request.input]

    try:
        batch, input_ids, embeddings, embeddings_list, total_tokens, _ = _compute_embeddings(
            model, processor, config_obj, MODEL_REGISTRY[friendly_name], inputs
        )
        data = [{"object": "embedding", "embedding": emb, "index": i} for i, emb in enumerate(embeddings_list)]
        duration = time.time() - start_time
        emb_tps = total_tokens / max(duration, 0.001)
        stats_tracker.record(friendly_name, emb_tps, 0.0)
        model_last_accessed[friendly_name] = time.time()
        logger.info(f"⚡ Embedding completed in {duration:.2f}s | Speed: {emb_tps:.1f} tok/s")
        return {
            "object": "list",
            "data": data,
            "model": request.model,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens}
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"💥 Embedding generation error:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Embedding execution failed: {str(e)}")
    finally:
        if 'input_ids' in locals(): del input_ids
        if 'embeddings' in locals(): del embeddings
        if 'batch' in locals(): del batch
        _embedding_cleanup()

def _sync_create_embeddings(request: EmbeddingRequest):
    with manager.worker_lock:
        return _sync_create_embeddings_inner(request)


def _sync_create_ollama_embeddings_inner(request: OllamaEmbedRequest, is_legacy: bool):
    friendly_name = request.model.lower().replace(":latest", "")
    if friendly_name not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Model '{request.model}' not supported.")

    model_last_accessed[friendly_name] = time.time()
    start_time = time.time()  # Start timing
    model, _, processor, config_obj = manager.get_model_bundle(friendly_name, text_only=True)

    raw_input = request.prompt if is_legacy else (request.input or request.prompt)
    if not raw_input:
        raise HTTPException(status_code=400, detail="Missing 'input' or 'prompt' field.")

    inputs = raw_input if isinstance(raw_input, list) else [raw_input]
    
    try:
        batch, input_ids, embeddings, embeddings_list, total_tokens, _ = _compute_embeddings(
            model, processor, config_obj, MODEL_REGISTRY[friendly_name], inputs
        )
        duration_sec = time.time() - start_time
        duration_ns = int(duration_sec * 1e9)
        emb_tps = total_tokens / max(duration_sec, 0.001)
        stats_tracker.record(friendly_name, emb_tps, 0.0)
        model_last_accessed[friendly_name] = time.time()
        logger.info(f"⚡ Ollama Embedding completed in {duration_sec:.2f}s | Speed: {emb_tps:.1f} tok/s")

        if is_legacy:
            return {"embedding": embeddings_list[0]}
        else:
            return {
                "model": request.model,
                "embeddings": embeddings_list,
                "total_duration": duration_ns,
                "prompt_eval_count": total_tokens
            }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"💥 Ollama Embedding error:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Embedding execution failed: {str(e)}")
    finally:
        if 'input_ids' in locals(): del input_ids
        if 'embeddings' in locals(): del embeddings
        if 'batch' in locals(): del batch
        _embedding_cleanup()

# =========================================================
# ASYNC WRAPPERS (Queueing)
# =========================================================

def _sync_create_ollama_embeddings(request: OllamaEmbedRequest, is_legacy: bool):
    with manager.worker_lock:
        return _sync_create_ollama_embeddings_inner(request, is_legacy)

async def _execute_generation(*args, **kwargs):
    """Queue native generation on the shared worker until the thread finishes."""
    async with get_inference_lock():
        worker_request_id = manager.create_request()
        call_kwargs = dict(kwargs)
        call_kwargs["_worker_request_id"] = worker_request_id
        on_delta = call_kwargs.get("_on_delta")
        if on_delta is not None:
            call_kwargs["_on_delta"] = lambda event: on_delta(
                event, lambda: manager.request_cancelled(worker_request_id)
            )
        return await _run_native(_sync_execute_generation, *args,
                                 _tracking_request_id=worker_request_id, **call_kwargs)


async def _execute_generation_for_request(client_request: Optional[Request], *args, **kwargs):
    """Cancel queued/native generation when the HTTP peer disconnects."""
    if client_request is None:
        return await _execute_generation(*args, **kwargs)
    generation = asyncio.create_task(_execute_generation(*args, **kwargs))
    try:
        while True:
            done, _ = await asyncio.wait((generation,), timeout=0.05)
            if done:
                break
            if await client_request.is_disconnected():
                generation.cancel()
                try:
                    await generation
                except asyncio.CancelledError:
                    pass
                raise HTTPException(status_code=499, detail="Client disconnected.")
        return await generation
    except asyncio.CancelledError:
        generation.cancel()
        try:
            await generation
        except asyncio.CancelledError:
            pass
        raise


async def _run_native(function, *args, _tracking_request_id=None, **kwargs):
    return await NATIVE_WORKER.run(
        function, *args,
        on_cancel=lambda: manager.cancel_request(_tracking_request_id),
        **kwargs,
    )

# ---------------------------------------------------------
# SSE STREAM GENERATORS
# ---------------------------------------------------------
async def live_generation_stream(client_request, dialect: str, model_name: str,
                                 request_id: Optional[str], generation_kwargs: dict):
    """Yield live token deltas while the serialized native worker is generating."""
    channel = BoundedTokenChannel(capacity=16)
    channel.bind_asyncio(asyncio.get_running_loop())

    def on_delta(event, cancelled):
        channel.put(event, cancelled)

    generation_kwargs = dict(generation_kwargs)
    generation_kwargs["_on_delta"] = on_delta
    generation = asyncio.create_task(_execute_generation(**generation_kwargs))
    generation.add_done_callback(lambda _task: channel.close())
    msg_id = f"msg_{uuid.uuid4().hex}"
    completion_id = f"chatcmpl-{uuid.uuid4()}"
    created = int(time.time())
    openai_base = {"id": completion_id, "object": "chat.completion.chunk",
                   "created": created, "model": model_name, "request_id": request_id}

    def event(payload, name=None):
        prefix = f"event: {name}\n" if name else ""
        return f"{prefix}data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    if dialect == "openai":
        yield event({**openai_base, "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]})
    elif dialect == "anthropic":
        yield event({"type": "message_start", "request_id": request_id,
                     "message": {"id": msg_id, "type": "message", "role": "assistant",
                                 "model": model_name, "content": [], "stop_reason": None,
                                 "stop_sequence": None, "usage": {"input_tokens": 0, "output_tokens": 0}}}, "message_start")

    block_indices = {}
    next_block_index = 0
    started_blocks = set()
    try:
        while True:
            if client_request is not None and await client_request.is_disconnected():
                channel.close()
                generation.cancel()
                return
            try:
                item = await channel.get_async()
            except ChannelClosed:
                break
            if dialect == "openai":
                delta = {}
                if item.get("content"):
                    delta["content"] = item["content"]
                if item.get("reasoning"):
                    delta["reasoning_content"] = item["reasoning"]
                if delta:
                    yield event({**openai_base, "choices": [{"index": 0, "delta": delta, "finish_reason": None}]})
            elif dialect == "anthropic":
                for key, block_type, delta_type, index in (
                    ("reasoning", "thinking", "thinking_delta", None),
                    ("content", "text", "text_delta", None),
                ):
                    fragment = item.get(key)
                    if not fragment:
                        continue
                    if key not in block_indices:
                        block_indices[key] = next_block_index
                        next_block_index += 1
                    index = block_indices[key]
                    if key not in started_blocks:
                        started_blocks.add(key)
                        block = {"type": block_type, "thinking" if key == "reasoning" else "text": ""}
                        yield event({"type": "content_block_start", "index": index, "content_block": block}, "content_block_start")
                    delta_key = "thinking" if key == "reasoning" else "text"
                    yield event({"type": "content_block_delta", "index": index,
                                 "delta": {"type": delta_type, delta_key: fragment}}, "content_block_delta")
            else:
                message = {"role": "assistant", "content": item.get("content", "")}
                if item.get("reasoning"):
                    message["thinking"] = item["reasoning"]
                if message["content"] or message.get("thinking"):
                    yield json.dumps({"model": model_name, "request_id": request_id,
                                      "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                      "message": message, "done": False}, ensure_ascii=False) + "\n"

        result = await generation
        if result is None:
            raise RuntimeError("generation was cancelled before completion")
        clean_text, tool_calls, prompt_tokens, completion_tokens, reasoning, finish_reason, metrics = result
        # Final parsing can release a suffix held behind an ambiguous protocol
        # marker. The client has already received the safe prefix.
        if dialect == "openai":
            if reasoning:
                yield event({**openai_base, "choices": [{"index": 0, "delta": {"reasoning_content": reasoning}, "finish_reason": None}]})
            if tool_calls:
                for index, call in enumerate(tool_calls):
                    yield event({**openai_base, "choices": [{"index": 0, "delta": {"tool_calls": [{
                        "index": index, "id": call["id"], "type": "function", "function": call["function"]
                    }]}, "finish_reason": None}]})
            yield event({**openai_base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                         "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
                                   "total_tokens": (prompt_tokens + completion_tokens) if completion_tokens is not None else None,
                                   "prompt_tokens_details": {"cached_tokens": metrics.get("cached_tokens", 0)}},
                         "prompt_cache": metrics, "timings": metrics.get("timings", {})})
            yield "data: [DONE]\n\n"
        elif dialect == "anthropic":
            if reasoning and "reasoning" not in started_blocks:
                block_indices["reasoning"] = next_block_index
                next_block_index += 1
                started_blocks.add("reasoning")
                yield event({"type": "content_block_start", "index": block_indices["reasoning"],
                             "content_block": {"type": "thinking", "thinking": ""}}, "content_block_start")
                yield event({"type": "content_block_delta", "index": block_indices["reasoning"],
                             "delta": {"type": "thinking_delta", "thinking": reasoning}}, "content_block_delta")
            for key in sorted(started_blocks, key=lambda name: block_indices[name]):
                yield event({"type": "content_block_stop", "index": block_indices[key]}, "content_block_stop")
            next_index = next_block_index
            stop_reason = "tool_use" if tool_calls else ("max_tokens" if finish_reason == "length" else "end_turn")
            for call in tool_calls:
                try:
                    arguments = json.loads(call["function"]["arguments"])
                except (KeyError, TypeError, json.JSONDecodeError):
                    arguments = {}
                block = {"type": "tool_use", "id": call["id"].replace("call_", "toolu_"),
                         "name": call["function"]["name"], "input": arguments}
                yield event({"type": "content_block_start", "index": next_index, "content_block": block}, "content_block_start")
                yield event({"type": "content_block_stop", "index": next_index}, "content_block_stop")
                next_index += 1
            yield event({"type": "message_delta", "prompt_cache": metrics,
                         "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                         "usage": {"output_tokens": completion_tokens}}, "message_delta")
            yield event({"type": "message_stop"}, "message_stop")
        else:
            if reasoning:
                yield json.dumps({"model": model_name, "request_id": request_id,
                                  "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                  "message": {"role": "assistant", "content": "", "thinking": reasoning}, "done": False}) + "\n"
            if tool_calls:
                ollama_tools = []
                for call in tool_calls:
                    try:
                        arguments = json.loads(call["function"]["arguments"])
                    except (KeyError, TypeError, json.JSONDecodeError):
                        arguments = {}
                    ollama_tools.append({"function": {"name": call["function"]["name"], "arguments": arguments}})
                yield json.dumps({"model": model_name, "request_id": request_id,
                                  "message": {"role": "assistant", "content": "", "tool_calls": ollama_tools}, "done": False}) + "\n"
            yield json.dumps({"model": model_name, "request_id": request_id,
                              "message": {"role": "assistant", "content": ""}, "done": True,
                              "done_reason": "length" if finish_reason == "length" else ("tool_calls" if tool_calls else "stop"),
                              "prompt_eval_count": prompt_tokens, "eval_count": completion_tokens,
                              "prompt_cache": metrics}, ensure_ascii=False) + "\n"
    except asyncio.CancelledError:
        channel.close()
        generation.cancel()
        try:
            await generation
        except asyncio.CancelledError:
            pass
        raise
    except Exception as exc:
        message = str(getattr(exc, "detail", exc))
        if dialect == "openai":
            yield event({"error": {"message": message, "type": "server_error"}})
        elif dialect == "anthropic":
            yield event({"type": "error", "error": {"type": "api_error", "message": message}}, "error")
        else:
            yield json.dumps({"error": message}, ensure_ascii=False) + "\n"
    finally:
        channel.close()
        if not generation.done():
            generation.cancel()

async def openai_sse_generator(model_name: str, clean_text: str, tool_calls: list, p_tokens: int, c_tokens: int,
                               reasoning: Optional[str] = None, finish_reason: str = "stop",
                               request_id: Optional[str] = None, generation_metrics: Optional[dict] = None):
    chunk_id = f"chatcmpl-{uuid.uuid4()}"
    created_time = int(time.time())
    
    delta = {"role": "assistant"}
    if clean_text:
        delta["content"] = clean_text
    if reasoning:
        delta["reasoning_content"] = reasoning
    if tool_calls:
        delta["tool_calls"] = tool_calls

    chunk1 = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "request_id": request_id,
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}]
    }
    yield f"data: {json.dumps(chunk1)}\n\n"

    chunk2 = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created_time,
        "model": model_name,
        "request_id": request_id,
        "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": p_tokens, "completion_tokens": c_tokens,
                  "total_tokens": (p_tokens + c_tokens) if c_tokens is not None else None,
                  "prompt_tokens_details": {"cached_tokens": (generation_metrics or {}).get("cached_tokens", 0)}},
        "prompt_cache": generation_metrics or {},
        "timings": (generation_metrics or {}).get("timings", {}),
    }
    yield f"data: {json.dumps(chunk2)}\n\n"
    yield "data: [DONE]\n\n"

async def anthropic_sse_generator(model_name: str, clean_text: str, tool_calls: list, p_tokens: int, c_tokens: int,
                                  reasoning: Optional[str] = None, finish_reason: str = "stop",
                                  request_id: Optional[str] = None, generation_metrics: Optional[dict] = None):
    msg_id = f"msg_{uuid.uuid4().hex}"
    
    yield f"event: message_start\ndata: {json.dumps({'type': 'message_start', 'request_id': request_id, 'message': {'id': msg_id, 'type': 'message', 'role': 'assistant', 'model': model_name, 'content': [], 'stop_reason': None, 'stop_sequence': None, 'usage': {'input_tokens': p_tokens, 'output_tokens': 0}}})}\n\n"
    
    next_index = 0
    if reasoning:
        yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': next_index, 'content_block': {'type': 'thinking', 'thinking': ''}})}\n\n"
        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': next_index, 'delta': {'type': 'thinking_delta', 'thinking': reasoning}})}\n\n"
        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': next_index})}\n\n"
        next_index += 1
    if clean_text:
        yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': next_index, 'content_block': {'type': 'text', 'text': ''}})}\n\n"
        yield f"event: content_block_delta\ndata: {json.dumps({'type': 'content_block_delta', 'index': next_index, 'delta': {'type': 'text_delta', 'text': clean_text}})}\n\n"
        yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': next_index})}\n\n"
        next_index += 1

    stop_reason = "max_tokens" if finish_reason == "length" else "end_turn"
    if tool_calls:
        stop_reason = "tool_use"
        for i, tc in enumerate(tool_calls, start=next_index):
            try:
                args_dict = json.loads(tc["function"]["arguments"])
            except json.JSONDecodeError:
                args_dict = {}
            block = {"type": "tool_use", "id": tc["id"].replace("call_", "toolu_"), "name": tc["function"]["name"], "input": args_dict}
            yield f"event: content_block_start\ndata: {json.dumps({'type': 'content_block_start', 'index': i, 'content_block': block})}\n\n"
            yield f"event: content_block_stop\ndata: {json.dumps({'type': 'content_block_stop', 'index': i})}\n\n"

    yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'prompt_cache': generation_metrics or {}, 'delta': {'stop_reason': stop_reason, 'stop_sequence': None}, 'usage': {'output_tokens': c_tokens}})}\n\n"
    yield "event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n"

async def ollama_chat_stream_generator(model_name: str, clean_text: str, tool_calls: list, p_tokens: int, c_tokens: int, duration_ns: int,
                                      reasoning: Optional[str] = None, finish_reason: str = "stop",
                                      request_id: Optional[str] = None, generation_metrics: Optional[dict] = None):
    import datetime
    created_time = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    
    if reasoning:
        chunk_reasoning = {"model": model_name, "request_id": request_id, "created_at": created_time,
                           "message": {"role": "assistant", "content": "", "thinking": reasoning}, "done": False}
        yield f"{json.dumps(chunk_reasoning)}\n"

    # Yield the text content
    if clean_text:
        chunk1 = {
            "model": model_name,
            "request_id": request_id,
            "created_at": created_time,
            "message": {"role": "assistant", "content": clean_text},
            "done": False
        }
        yield f"{json.dumps(chunk1)}\n"
        
    # Yield tool calls if any exist (post-auto-healer)
    if tool_calls:
        ollama_tools = []
        for tc in tool_calls:
            try:
                args_dict = json.loads(tc["function"]["arguments"])
            except json.JSONDecodeError:
                args_dict = {}
            ollama_tools.append({
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": args_dict
                }
            })
        chunk_tool = {
            "model": model_name,
            "request_id": request_id,
            "created_at": created_time,
            "message": {"role": "assistant", "content": "", "tool_calls": ollama_tools},
            "done": False
        }
        yield f"{json.dumps(chunk_tool)}\n"

    # Yield the final closure metrics block
    chunk_done = {
        "model": model_name,
        "request_id": request_id,
        "created_at": created_time,
        "message": {"role": "assistant", "content": ""},
        "done": True,
        "done_reason": "length" if finish_reason == "length" else ("tool_calls" if tool_calls else "stop"),
        "total_duration": duration_ns,
        "prompt_eval_count": p_tokens,
        "eval_count": c_tokens,
        "prompt_cache": generation_metrics or {}
    }
    yield f"{json.dumps(chunk_done)}\n"

def unload_model(friendly_name: str):
  with manager.worker_lock, manager.lock:
      last_used = model_last_accessed.get(friendly_name)
      if last_used is None or time.time() - last_used <= IDLE_TIMEOUT_SECONDS:
          return False
      logger.info(f"⏳ Inactivity timeout (10 min) reached for '{friendly_name}'. Unloading...")
      manager.loaded_models.pop(friendly_name, None)
      manager.prefix_cache.clear()
      manager.state_snapshot_cache.clear()
      manager.slot_cache.clear()
      manager.apc_manager = None
      gc.collect()
      mx.clear_cache()
      model_last_accessed.pop(friendly_name, None)
      logger.info(f"✅ Successfully unloaded '{friendly_name}' from VRAM.")
      return True


async def auto_unload_checker():
  while True:
    await asyncio.sleep(30)
    now = time.time()
    with manager.lock:
      idle_names = [
          name for name, last_used in model_last_accessed.items()
          if name in manager.loaded_models and now - last_used > IDLE_TIMEOUT_SECONDS
      ]
    for friendly_name in idle_names:
      await _run_native(unload_model, friendly_name)

# ---------------------------------------------------------
# ROUTE ENDPOINTS
# ---------------------------------------------------------
def extract_slot_id(request_obj: Any, client_request: Optional[Request] = None) -> Optional[str]:
    # 1. Payload model attribute
    slot_id = getattr(request_obj, "slot_id", None) or getattr(request_obj, "slot", None)
    if slot_id:
        return str(slot_id).strip()

    # 2. Standard OpenAI "user" field carrying a "slot-<id>" cache namespace.
    # Only a slot-prefixed value is treated as a namespace so an ordinary
    # end-user "user" string never becomes a cache key.
    user = getattr(request_obj, "user", None)
    if isinstance(user, str) and user.startswith("slot-"):
        slot = user[len("slot-"):].strip()
        if slot:
            return slot

    # 3. Metadata attribute (Anthropic)
    metadata = getattr(request_obj, "metadata", None)
    if isinstance(metadata, dict):
        if metadata.get("slot_id"): return str(metadata["slot_id"]).strip()
        if metadata.get("slot"): return str(metadata["slot"]).strip()

    # 4. Options attribute (Ollama)
    options = getattr(request_obj, "options", None)
    if isinstance(options, dict):
        if options.get("slot_id"): return str(options["slot_id"]).strip()
        if options.get("slot"): return str(options["slot"]).strip()

    # 5. Legacy HTTP Request Header: X-Gobot-Slot (kept for backward compat;
    # Gobot now sends the namespace on the standard "user" field instead).
    if client_request is not None and hasattr(client_request, "headers"):
        hdr = client_request.headers.get("X-Gobot-Slot") or client_request.headers.get("x-gobot-slot")
        if hdr:
            return hdr.strip()

    return None


@app.head("/")
async def ping():
    return Response(status_code=200)

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest, client_request: Request = None):
    logger.info(f"📥 Received OPENAI request for '{request.model}' (stream={request.stream})")
    
    try:
        formatted_messages, has_image = normalize_messages(request.messages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    slot_id = extract_slot_id(request, client_request)
    session_id = request.session_id or request.user
    if slot_id and not session_id:
        session_id = f"slot:{slot_id}"

    if request.stream:
        return StreamingResponse(live_generation_stream(client_request, "openai", request.model,
            request.request_id, dict(model_name=request.model, formatted_messages=formatted_messages,
                has_image=has_image, tools=request.tools, max_tokens=request.max_tokens,
                temperature=request.temperature, top_p=request.p if request.p is not None else request.top_p,
                session_id=session_id, slot_id=slot_id, dflash_block_size=request.dflash_block_size,
                draft_block_size=request.draft_block_size, dflash_reasoning_effort=request.dflash_reasoning_effort,
                top_k=request.top_k, thinking=request.thinking, preserve_thinking=request.preserve_thinking,
                reasoning_effort=request.reasoning_effort, chat_template_kwargs=request.chat_template_kwargs,
                request_id=request.request_id)), media_type="text/event-stream")

    clean_text, tool_calls, p_tokens, c_tokens, reasoning, finish_reason, generation_metrics = await _execute_generation_for_request(
        client_request,
        model_name=request.model,
        formatted_messages=formatted_messages,
        has_image=has_image,
        tools=request.tools,
        max_tokens=request.max_tokens,
        temperature=request.temperature, 
        top_p=request.p if request.p is not None else request.top_p,
        session_id=session_id,
        slot_id=slot_id,
        dflash_block_size=request.dflash_block_size,
        draft_block_size=request.draft_block_size,
        dflash_reasoning_effort=request.dflash_reasoning_effort,
        top_k=request.top_k,
        thinking=request.thinking,
        preserve_thinking=request.preserve_thinking,
        reasoning_effort=request.reasoning_effort,
        chat_template_kwargs=request.chat_template_kwargs,
        request_id=request.request_id,
    )

    if request.stream:
        return StreamingResponse(
            openai_sse_generator(request.model, clean_text, tool_calls, p_tokens, c_tokens,
                                 reasoning, finish_reason, request.request_id, generation_metrics),
            media_type="text/event-stream"
        )

    assistant_message = {"role": "assistant", "content": clean_text}
    if reasoning:
        assistant_message["reasoning_content"] = reasoning
    if tool_calls:
        assistant_message["tool_calls"] = tool_calls

    return {
        "id": f"chatcmpl-{uuid.uuid4()}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": request.model,
        "request_id": request.request_id,
        "choices": [{
            "index": 0,
            "message": assistant_message,
            "finish_reason": finish_reason
        }],
        "usage": {
            "prompt_tokens": p_tokens,
            "completion_tokens": c_tokens,
            "total_tokens": (p_tokens + c_tokens) if c_tokens is not None else None,
            "prompt_tokens_details": {"cached_tokens": (generation_metrics or {}).get("cached_tokens", 0)}
        },
        "prompt_cache": generation_metrics,
        "timings": (generation_metrics or {}).get("timings", {}),
    }

@app.post("/v1/messages")
async def anthropic_messages(request: AnthropicMessagesRequest, client_request: Request = None):
    logger.info(f"📥 Received ANTHROPIC request for '{request.model}' (stream={request.stream})")
    
    formatted_messages = []
    has_image = False
    
    if request.system is not None:
        if isinstance(request.system, str):
            system_text = request.system
        elif isinstance(request.system, list):
            system_text = "\n".join([b.get("text", "") for b in request.system if isinstance(b, dict) and "text" in b])
        else:
            system_text = str(request.system)
        
        formatted_messages.append({"role": "system", "content": [{"type": "text", "text": system_text}]})

    for msg in request.messages:
        content_list = []
        tool_calls = []
        tool_results = []
        reasoning_parts = []
        if isinstance(msg.content, str):
            content_list.append({"type": "text", "text": msg.content})
        elif isinstance(msg.content, list):
            for part in msg.content:
                if not isinstance(part, dict): 
                    continue
                if part.get("type") == "text":
                    content_list.append({"type": "text", "text": part.get("text", "")})
                elif part.get("type") == "image" and "source" in part:
                    has_image = True
                    src = part["source"]
                    b64_url = f"data:{src.get('media_type', 'image/jpeg')};base64,{src.get('data', '')}"
                    content_list.append({"type": "image_url", "image_url": {"url": b64_url}})
                elif part.get("type") == "tool_use":
                    tool_calls.append({
                        "id": part.get("id"),
                        "type": "function",
                        "function": {"name": part.get("name"), "arguments": json.dumps(part.get("input", {}))},
                    })
                elif part.get("type") == "tool_result":
                    tool_results.append({"role": "tool", "tool_call_id": part.get("tool_use_id"),
                                         "content": part.get("content", "")})
                elif part.get("type") == "thinking":
                    reasoning_parts.append(part.get("thinking", ""))

        converted = {"role": msg.role, "content": content_list}
        if tool_calls:
            converted["tool_calls"] = tool_calls
        if reasoning_parts:
            reasoning = "\n".join(reasoning_parts)
            converted["thinking"] = reasoning
            converted["reasoning_content"] = reasoning
        if content_list or tool_calls or reasoning_parts:
            formatted_messages.append(converted)
        formatted_messages.extend(tool_results)

    session_id = request.metadata.get("user_id") if request.metadata else None
    slot_id = extract_slot_id(request, client_request)
    session_id = request.session_id or session_id
    if slot_id and not session_id:
        session_id = f"slot:{slot_id}"

    if request.stream:
        return StreamingResponse(live_generation_stream(client_request, "anthropic", request.model,
            request.request_id, dict(model_name=request.model, formatted_messages=formatted_messages,
                has_image=has_image, tools=request.tools, max_tokens=request.max_tokens,
                temperature=request.temperature, top_p=request.p if request.p is not None else request.top_p,
                session_id=session_id, slot_id=slot_id, dflash_block_size=request.dflash_block_size,
                draft_block_size=request.draft_block_size, dflash_reasoning_effort=request.dflash_reasoning_effort,
                top_k=request.top_k, thinking=request.thinking, preserve_thinking=request.preserve_thinking,
                reasoning_effort=request.reasoning_effort, chat_template_kwargs=request.chat_template_kwargs,
                request_id=request.request_id)), media_type="text/event-stream")

    clean_text, tool_calls, p_tokens, c_tokens, reasoning, finish_reason, generation_metrics = await _execute_generation_for_request(
        client_request,
        model_name=request.model,
        formatted_messages=formatted_messages,
        has_image=has_image,
        tools=request.tools, 
        max_tokens=request.max_tokens,
        temperature=request.temperature, 
        top_p=request.p if request.p is not None else request.top_p,
        session_id=session_id,
        slot_id=slot_id,
        dflash_block_size=request.dflash_block_size,
        draft_block_size=request.draft_block_size,
        dflash_reasoning_effort=request.dflash_reasoning_effort,
        top_k=request.top_k,
        thinking=request.thinking,
        preserve_thinking=request.preserve_thinking,
        reasoning_effort=request.reasoning_effort,
        chat_template_kwargs=request.chat_template_kwargs,
        request_id=request.request_id,
    )

    if request.stream:
        return StreamingResponse(
            anthropic_sse_generator(request.model, clean_text, tool_calls, p_tokens, c_tokens,
                                    reasoning, finish_reason, request.request_id, generation_metrics),
            media_type="text/event-stream"
        )

    content_blocks = []
    if reasoning:
        content_blocks.append({"type": "thinking", "thinking": reasoning})
    if clean_text:
        content_blocks.append({"type": "text", "text": clean_text})
        
    for tc in tool_calls:
        try:
            args_dict = json.loads(tc["function"]["arguments"])
        except json.JSONDecodeError:
            args_dict = {}
        content_blocks.append({
            "type": "tool_use",
            "id": tc["id"].replace("call_", "toolu_"),
            "name": tc["function"]["name"],
            "input": args_dict
        })
        
    stop_reason = "tool_use" if tool_calls else ("max_tokens" if finish_reason == "length" else "end_turn")

    return {
        "id": f"msg_{uuid.uuid4().hex}",
        "type": "message",
        "role": "assistant",
        "model": request.model,
        "request_id": request.request_id,
        "content": content_blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "reasoning": reasoning,
        "usage": {
            "input_tokens": p_tokens,
            "output_tokens": c_tokens
        },
        "prompt_cache": generation_metrics,
    }

@app.get("/v1/models")
async def list_models_openai():
    return {
        "object": "list",
        "data": [
            {
                "id": name,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "mlx-vlm",
                "context_size": config.get("max_context_size", 8192),
                "chat_template": config.get("chat_template"),
                "capabilities": model_capabilities(config),
            }
            for name, config in MODEL_REGISTRY.items()
        ]
    }

@app.get("/api/tags")
async def list_models_ollama():
    import datetime
    
    models_data = []
    for name, config in MODEL_REGISTRY.items():
        param_match = re.search(r'(\d+[bB])', name)
        params_string = param_match.group(1).upper() if param_match else "unknown"
        
        if name in manager.loaded_models:
            size_bytes = manager.loaded_models[name]["size_bytes"]
        else:
            size_bytes = manager._get_bundle_disk_size(config)
            
        base_name = name.split("/")[-1]
        family = base_name.split("-")[0] if "-" in base_name else "mlx"
            
        models_data.append({
            "name": name,
            "model": name,
            "modified_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "size": size_bytes,
            "digest": f"sha256:{uuid.uuid5(uuid.NAMESPACE_DNS, name).hex}",
            "details": {
                "parent_model": "",
                "format": "safetensors",
                "family": family,
                "families": [family, "mlx"],
                "parameter_size": params_string,
                "quantization_level": "Q4_0"
            }
        })
        
    return {"models": models_data}

@app.post("/api/chat")
async def ollama_chat(request: OllamaChatRequest, client_request: Request = None):
    logger.info(f"📥 Received OLLAMA CHAT request for '{request.model}' (stream={request.stream})")
    
    formatted_messages = []
    has_image = False

    for msg in request.messages:
        content_list = []
        if msg.content:
            content_list.append({"type": "text", "text": msg.content})
            
        # Handle Ollama's base64 image array format
        if msg.images:
            has_image = True
            for img in msg.images:
                # VLM processors expect a URL-style data URI
                b64_url = f"data:image/jpeg;base64,{img}"
                content_list.append({"type": "image_url", "image_url": {"url": b64_url}})
                
        converted = {"role": msg.role, "content": content_list}
        if msg.tool_calls is not None:
            converted["tool_calls"] = msg.tool_calls
        if msg.tool_call_id is not None:
            converted["tool_call_id"] = msg.tool_call_id
        if msg.thinking is not None:
            converted["thinking"] = msg.thinking
            converted["reasoning_content"] = msg.thinking
        formatted_messages.append(converted)
        
    # Inject forced JSON constraint if the client requests JSON mode
    if request.format == "json":
        formatted_messages.append({
            "role": "system", 
            "content": [{"type": "text", "text": "Please return your response entirely in valid JSON format."}]
        })

    # Safely extract Ollama's nested options block
    opts = request.options or {}
    temperature = opts.get("temperature", 0.7)
    top_p = opts.get("top_p", 1.0)
    top_k = opts.get("top_k")
    
    # --- OLLAMA -1 FIX ---
    # Ollama uses -1 (or 0) to request "infinite" generation. 
    # MLX crashes on negative ranges, so we clamp it to a safe max limit.
    raw_predict = opts.get("num_predict", 8192)
    max_tokens = 8192 if (raw_predict is None or raw_predict <= 0) else raw_predict
    # ---------------------

    start_time = time.time()
    
    # Strip :latest to match your strict registry keys
    clean_model_name = request.model.replace(":latest", "")

    slot_id = extract_slot_id(request, client_request)
    session_id = request.session_id
    if slot_id and not session_id:
        session_id = f"slot:{slot_id}"

    if request.stream:
        return StreamingResponse(live_generation_stream(client_request, "ollama", request.model,
            request.request_id, dict(model_name=clean_model_name, formatted_messages=formatted_messages,
                has_image=has_image, tools=request.tools, max_tokens=max_tokens,
                temperature=temperature, top_p=top_p, session_id=session_id, slot_id=slot_id,
                dflash_block_size=opts.get("dflash_block_size"),
                draft_block_size=(request.draft_block_size if request.draft_block_size is not None else opts.get("draft_block_size")),
                dflash_reasoning_effort=opts.get("dflash_reasoning_effort"), top_k=top_k,
                thinking=(request.thinking if request.thinking is not None else opts.get("enable_thinking")),
                preserve_thinking=request.preserve_thinking if request.preserve_thinking is not None else opts.get("preserve_thinking"),
                reasoning_effort=request.reasoning_effort or opts.get("reasoning_effort"),
                chat_template_kwargs=(request.chat_template_kwargs if request.chat_template_kwargs is not None else opts.get("chat_template_kwargs")),
                request_id=request.request_id)), media_type="application/x-ndjson")
    
    clean_text, tool_calls, p_tokens, c_tokens, reasoning, finish_reason, generation_metrics = await _execute_generation_for_request(
        client_request,
        model_name=clean_model_name,
        formatted_messages=formatted_messages,
        has_image=has_image,
        tools=request.tools,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        session_id=session_id,
        slot_id=slot_id,
        dflash_block_size=opts.get("dflash_block_size"),
        draft_block_size=(
            request.draft_block_size if request.draft_block_size is not None
            else opts.get("draft_block_size")
        ),
        dflash_reasoning_effort=opts.get("dflash_reasoning_effort"),
        top_k=top_k,
        thinking=(request.thinking if request.thinking is not None else opts.get("enable_thinking")),
        preserve_thinking=request.preserve_thinking if request.preserve_thinking is not None else opts.get("preserve_thinking"),
        reasoning_effort=request.reasoning_effort or opts.get("reasoning_effort"),
        chat_template_kwargs=(
            request.chat_template_kwargs
            if request.chat_template_kwargs is not None
            else opts.get("chat_template_kwargs")
        ),
        request_id=request.request_id,
    )
    
    duration_ns = int((time.time() - start_time) * 1e9)

    # Route: Streaming vs. Synchronous
    if request.stream:
        return StreamingResponse(
            ollama_chat_stream_generator(request.model, clean_text, tool_calls, p_tokens, c_tokens, duration_ns,
                                         reasoning, finish_reason, request.request_id, generation_metrics),
            media_type="application/x-ndjson"
        )
        
    import datetime
    response_msg = {"role": "assistant", "content": clean_text}
    if reasoning:
        response_msg["thinking"] = reasoning
    
    if tool_calls:
        ollama_tools = []
        for tc in tool_calls:
            try:
                args_dict = json.loads(tc["function"]["arguments"])
            except json.JSONDecodeError:
                args_dict = {}
            ollama_tools.append({
                "function": {
                    "name": tc["function"]["name"],
                    "arguments": args_dict
                }
            })
        response_msg["tool_calls"] = ollama_tools

    return {
        "model": request.model,
        "request_id": request.request_id,
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "message": response_msg,
        "done_reason": "length" if finish_reason == "length" else ("tool_calls" if tool_calls else "stop"),
        "done": True,
        "total_duration": duration_ns,
        "prompt_eval_count": p_tokens,
        "eval_count": c_tokens,
        "prompt_cache": generation_metrics
    }

@app.get("/api/v0/models")
@app.get("/api/v1/models")
async def list_lmstudio_models():
    """Rich LM Studio-compatible endpoint showing active loaded instances and real-time TPS stats."""
    models_data = []
    
    # Grab the rolling averages from our background tracker
    live_stats = stats_tracker.get_stats()
    
    for name, config in MODEL_REGISTRY.items():
        publisher = name.split("/")[0] if "/" in name else "mlx-community"
        param_match = re.search(r'(\d+[bB])', name)
        params_string = param_match.group(1).upper() if param_match else None
        
        if name in manager.loaded_models:
            size_bytes = manager.loaded_models[name]["size_bytes"]
        else:
            size_bytes = manager._get_bundle_disk_size(config)
            
        model_obj = {
            "type": "llm",
            "publisher": publisher,
            "key": name,
            "max_context_length": config.get("max_context_size", 8192),
            "size_bytes": size_bytes,
            "params_string": params_string,
            "capabilities": model_capabilities(config),
            "loaded_instances": []
        }
        
        # If the model is actively in RAM/VRAM, populate the instance and attach stats
        if name in manager.loaded_models:
            safe_id = name.replace('/', '-')
            
            instance_data = {
                "id": f"{safe_id}-active-instance",
                "state": "loaded",
                "config": {
                    "context_length": config.get("max_context_size", 8192)
                }
            }
            
            # Inject the performance stats if we have recorded any generation history
            if name in live_stats:
                model_metrics = live_stats[name]
                instance_data["stats"] = {
                    "tokens_per_second": model_metrics["generation_tok_per_sec"]["avg"],
                    "prefill_tokens_per_second": model_metrics["prefill_tok_per_sec"]["avg"],
                    "total_requests": model_metrics["total_requests_recorded"],
                    "detailed_timings": model_metrics  # Expose min/max/median for deep debugging
                }
                
            model_obj["loaded_instances"].append(instance_data)
            
        models_data.append(model_obj)
        
    return {"models": models_data}

@app.post("/v1/embeddings")
async def create_embeddings(request: EmbeddingRequest):
    logger.info(f"📥 Received EMBEDDING request for '{request.model}'")
    return await _run_native(_sync_create_embeddings, request)

@app.post("/api/embed")
@app.post("/api/embeddings")
async def create_ollama_embeddings(request: OllamaEmbedRequest, req: Request):
    logger.info(f"📥 Received OLLAMA EMBEDDING request for '{request.model}'")
    is_legacy = req.url.path.endswith("/embeddings")
    return await _run_native(_sync_create_ollama_embeddings, request, is_legacy)

@app.post("/api/show")
async def show_model_info(request: OllamaShowRequest):
    model_name = request.name or request.model
    if not model_name:
        raise HTTPException(status_code=400, detail="Missing 'name' field in request.")
        
    # Change this line:
    friendly_name = model_name.lower().replace(":latest", "")
    if friendly_name not in MODEL_REGISTRY:
        raise HTTPException(status_code=404, detail=f"model '{model_name}' not found")
        
    config = MODEL_REGISTRY[friendly_name]
    param_match = re.search(r'(\d+[bB])', friendly_name)
    params_string = param_match.group(1).upper() if param_match else "unknown"
    base_name = friendly_name.split("/")[-1]
    family = base_name.split("-")[0] if "-" in base_name else "mlx"

    template_str = ""
    chat_template_path = config.get("chat_template")
    if chat_template_path:
        full_template_path = os.path.expanduser(chat_template_path)
        if os.path.isfile(full_template_path):
            with open(full_template_path, "r", encoding="utf-8") as f:
                template_str = f.read()

    modelfile = f"FROM {os.path.expanduser(config['model'])}\n"
    if template_str:
        modelfile += f'TEMPLATE """{template_str}"""\n'
    modelfile += f"PARAMETER num_ctx {config.get('max_context_size', 8192)}\n"

    return {
        "license": "MIT",
        "modelfile": modelfile,
        "parameters": f"num_ctx {config.get('max_context_size', 8192)}",
        "template": template_str,
        "system": "",
        "details": {
            "parent_model": "",
            "format": "safetensors",
            "family": family,
            "families": [family, "mlx"],
            "parameter_size": params_string,
            "quantization_level": "Q4_0"
        },
        "model_info": {
            "general.architecture": family,
            "general.parameter_count": params_string
        }
    }

@app.get("/", response_class=HTMLResponse)
async def chat_ui():
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>MLX Model Web UI</title>
        <style>
            :root { --bg: #121214; --card: #1a1a1e; --accent: #6366f1; --accent-hover: #4f46e5; --text: #e2e8f0; --muted: #94a3b8; --user-msg: #27272a; --bot-msg: #1e1e24; --border: #27272a; }
            * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
            body { background: var(--bg); color: var(--text); display: flex; height: 100vh; justify-content: center; align-items: center; }
            .container { width: 100%; max-width: 900px; height: 90vh; display: flex; flex-direction: column; background: var(--card); border: 1px solid var(--border); border-radius: 12px; overflow: hidden; }
            header { padding: 16px 20px; background: var(--bg); border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; }
            header h1 { font-size: 1.1rem; font-weight: 600; color: var(--text); }
            select, input { background: var(--card); color: var(--text); border: 1px solid var(--border); padding: 8px 12px; border-radius: 6px; font-size: 0.9rem; outline: none; }
            select:focus, input:focus { border-color: var(--accent); }
            .session-input { width: 140px; }
            .chat-box { flex: 1; padding: 20px; overflow-y: auto; display: flex; flex-direction: column; gap: 16px; }
            .message { max-width: 80%; padding: 12px 16px; border-radius: 10px; line-height: 1.5; font-size: 0.95rem; white-space: pre-wrap; word-break: break-word; }
            .message.user { align-self: flex-end; background: var(--accent); color: white; border-bottom-right-radius: 2px; }
            .message.assistant { align-self: flex-start; background: var(--bot-msg); border: 1px solid var(--border); color: var(--text); border-bottom-left-radius: 2px; }
            .input-box { padding: 16px; border-top: 1px solid var(--border); background: var(--bg); display: flex; gap: 10px; }
            textarea { flex: 1; background: var(--card); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 0.95rem; resize: none; height: 50px; outline: none; }
            textarea:focus { border-color: var(--accent); }
            button { background: var(--accent); color: white; border: none; padding: 0 20px; border-radius: 8px; font-weight: 600; cursor: pointer; transition: background 0.2s; }
            button:hover { background: var(--accent-hover); }
            button:disabled { opacity: 0.5; cursor: not-allowed; }
        </style>
    </head>
    <body>
        <div class="container">
            <header>
                <h1>⚡ MLX Local Server UI</h1>
                <div style="display: flex; gap: 10px;">
                    <input type="text" id="sessionId" class="session-input" placeholder="Session ID" value="demo">
                    <select id="modelSelect"><option>Loading models...</option></select>
                </div>
            </header>
            <div class="chat-box" id="chatBox">
                <div class="message assistant">Hello! Select a model above and start chatting.</div>
            </div>
            <div class="input-box">
                <textarea id="userInput" placeholder="Type a message... (Press Shift+Enter for new line)"></textarea>
                <button id="sendBtn" onclick="sendMessage()">Send</button>
            </div>
        </div>

        <script>
            const chatBox = document.getElementById('chatBox');
            const userInput = document.getElementById('userInput');
            const modelSelect = document.getElementById('modelSelect');
            const sessionIdInput = document.getElementById('sessionId');
            const sendBtn = document.getElementById('sendBtn');
            let history = [];

            async function fetchModels() {
                try {
                    const res = await fetch('/v1/models');
                    const data = await res.json();
                    modelSelect.innerHTML = '';
                    data.data.forEach(m => {
                        const opt = document.createElement('option');
                        opt.value = m.id;
                        opt.textContent = m.id;
                        modelSelect.appendChild(opt);
                    });
                } catch (e) {
                    modelSelect.innerHTML = '<option>Error loading models</option>';
                }
            }
            fetchModels();

            function appendMessage(role, text) {
                const msg = document.createElement('div');
                msg.className = `message ${role}`;
                msg.textContent = text;
                chatBox.appendChild(msg);
                chatBox.scrollTop = chatBox.scrollHeight;
                return msg;
            }

            async function sendMessage() {
                const text = userInput.value.trim();
                if (!text) return;
                const model = modelSelect.value;
                const userId = sessionIdInput.value.trim() || null;

                appendMessage('user', text);
                history.push({ role: 'user', content: text });
                userInput.value = '';
                userInput.disabled = true; sendBtn.disabled = true;

                const botMsg = appendMessage('assistant', 'Thinking...');

                try {
                    const res = await fetch('/v1/chat/completions', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ model: model, messages: history, user: userId })
                    });
                    const data = await res.json();
                    if (data.choices && data.choices[0]) {
                        const reply = data.choices[0].message.content;
                        botMsg.textContent = reply;
                        history.push({ role: 'assistant', content: reply });
                    } else { botMsg.textContent = "Error: " + JSON.stringify(data); }
                } catch (err) { botMsg.textContent = "Failed connection."; } 
                finally { userInput.disabled = false; sendBtn.disabled = false; userInput.focus(); }
            }
            userInput.addEventListener('keydown', (e) => {
                if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendMessage(); }
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=11434, log_level="info")
