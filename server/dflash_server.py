import os
import asyncio
import threading
import gc
import re
import uuid
import time
import json
import psutil
import logging
import statistics
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import List, Optional, Union, Dict, Any
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
import uvicorn
try:
    from .protocol import model_capabilities, normalize_messages, parse_model_output, template_messages, thinking_enabled
except ImportError:
    from protocol import model_capabilities, normalize_messages, parse_model_output, template_messages, thinking_enabled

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



# --- REGISTRY UPDATED WITH DFLASH PARAMS ---
MODEL_REGISTRY = {
#    "broadcom/gemma-4-e2b": {
#        "model": os.path.expanduser("~/moe/mlx-community/gemma-4-e2b-it-qat-OptiQ-4bit"),
#        "prompt_lookup_size": 0,
#        "ngram_n": 0,
#        "max_context_size": 65536,
#        "chat_template": None
#    },
    "broadcom/gemma-4-26b-a4b": {
        "family": "gemma4",
        "backend": "mlx_vlm",
        "vision": True,
        "tool_call_parser": "gemma",
        "speculation": "mtp",
        "model": os.path.expanduser("~/moe/mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit"),
        "draft_model": os.path.expanduser("~/moe/mlx-community/gemma-4-26B-A4B-it-qat-assistant-8bit"),
        "draft_kind": "mtp",
        "draft_block_size": 4,
        "prompt_lookup_size": 0,
        "ngram_n": 0,
        "max_context_size": 96608,
        # Use the canonical template bundled with the model processor.
        "chat_template": None
    },
    "broadcom/gemma-4-31b": {
        "family": "gemma4",
        "backend": "mlx_vlm",
        "vision": True,
        "tool_call_parser": "gemma",
        "model": os.path.expanduser("~/moe/mlx-community/gemma-4-31B-it-qat-OptiQ-4bit"),
        "prompt_lookup_size": 8,
        "ngram_n": 3,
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
        "prompt_lookup_size": 8,
        "ngram_n": 3,
        "max_context_size": 131072,
        "chat_template": os.path.expanduser("~/moe/mlx-community/gpt-oss-20b-OptiQ-4bit/chat_template.jinja")
    },
    "broadcom/gpt-oss-120b": {
        "family": "gpt_oss",
        "backend": "mlx_vlm",
        "tool_call_parser": "hermes",
        "model": os.path.expanduser("~/moe/mlx-community/gpt-oss-120b-tq3a-tq2e-g32"),
        "prompt_lookup_size": 8,
        "ngram_n": 3,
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
        "model": os.path.expanduser("~/moe/mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit"),
        "prompt_lookup_size": 8,
        "ngram_n": 3,
        "max_context_size": 131072,
        "chat_template": os.path.expanduser("~/moe/mlx-community/Mellum2.1-12B-A2.5B-Thinking-6bit/chat_template.jinja")
    },
    "unclemusclez/jina-embeddings-v2-base-code": {
        "family": "embedding",
        "backend": "mlx_vlm",
        "model": os.path.expanduser("~/moe/mlx-community/jina_embeddings_v2_base_code"),
        "prompt_lookup_size": 0,
        "ngram_n": 0,
        "max_context_size": 131072,
        "chat_template": None
    }
}

class DynamicMLXModelManager:
    def __init__(self, registry):
        self.registry = registry
        self.loaded_models = {}
        self.prompt_caches = {}
        # ADDED: Thread lock to prevent concurrent loading/eviction collisions
        self.lock = threading.Lock()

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

    def _evict_largest_bundle(self):
        # Assumes self.lock is already held by the caller
        if not self.loaded_models: 
            return False
        largest_key = max(self.loaded_models, key=lambda k: self.loaded_models[k]["size_bytes"])
        logger.warning(f"♻️ Evicting largest model stack to protect RAM: '{largest_key}'")
        
        keys_to_clear = [k for k in self.prompt_caches if k.startswith(largest_key)]
        for cache_key in keys_to_clear:
            del self.prompt_caches[cache_key]

        del self.loaded_models[largest_key]
        gc.collect()
        mx.clear_cache()
        return True

    def get_or_create_cache(self, friendly_name: str, session_id: Optional[str] = None):
        with self.lock:
            if friendly_name not in self.loaded_models:
                return None
                
            model = self.loaded_models[friendly_name]["model"]
            target_lm = getattr(model, "language_model", model)
            
            registry_limit = self.registry[friendly_name].get("max_context_size", 8192)
            safe_kv_size = min(registry_limit, 16384)
            
            if not session_id:
                logger.info(f"🧠 Generating ephemeral KV Cache (Max Size: {safe_kv_size})")
                return make_prompt_cache(target_lm, max_kv_size=safe_kv_size)
                
            cache_key = f"{friendly_name}:{session_id}"
            if cache_key not in self.prompt_caches:
                logger.info(f"🧠 Initializing new persistent KV Cache for key: '{cache_key}' (Max Size: {safe_kv_size})")
                self.prompt_caches[cache_key] = make_prompt_cache(target_lm, max_kv_size=safe_kv_size)
                
            return self.prompt_caches[cache_key]

    def get_model_bundle(self, friendly_name, text_only=True):
        with self.lock:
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

            backend = model_capabilities(config)["backend"]
            # Backends are selected from registry metadata, not model object shape.
            if backend == "mlx_lm":
                if is_tq:
                    raise RuntimeError("TurboQuant is not supported by the configured mlx_lm backend.")
                from mlx_lm import load as load_lm
                model, processor = load_lm(target_path)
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
                "is_text_only": text_only
            }
            
            return model, draft_model, processor, config_obj

class ModelStatsTracker:
    def __init__(self, max_history: int = 500):
        self.max_history = max_history
        self.lock = threading.Lock()
        # Storage: { model_name: {"prefill_tps": [...], "gen_tps": [...]} }
        self.history: Dict[str, Dict[str, List[float]]] = {}

    def record(self, model_name: str, prefill_tps: float, gen_tps: float):
        with self.lock:
            if model_name not in self.history:
                self.history[model_name] = {"prefill_tps": [], "gen_tps": []}
            
            # Append and maintain moving window
            p_list = self.history[model_name]["prefill_tps"]
            g_list = self.history[model_name]["gen_tps"]
            
            p_list.append(prefill_tps)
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

# Dedicated executor guarantees we never spawn more than 2 threads.
# This prevents macOS from trapping Metal memory in zombie thread autorelease pools.
EMBEDDING_EXECUTOR = ThreadPoolExecutor(max_workers=2)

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
    request_id: Optional[str] = None
    thinking: Optional[Union[bool, str, Dict[str, Any]]] = None
    top_k: Optional[int] = Field(default=None, ge=1)
    p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    stream: Optional[bool] = Field(default=False)
    dflash_block_size: Optional[int] = Field(default=None)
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
    request_id: Optional[str] = None
    thinking: Optional[Union[bool, str, Dict[str, Any]]] = None
    top_k: Optional[int] = Field(default=None, ge=1)
    p: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    stream: Optional[bool] = Field(default=False)
    dflash_block_size: Optional[int] = Field(default=None)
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
    request_id: Optional[str] = None
    thinking: Optional[Union[bool, str, Dict[str, Any]]] = None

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

def _sync_execute_generation(
    model_name: str, 
    formatted_messages: list, 
    has_image: bool, 
    tools: list, 
    max_tokens: int, 
    temperature: float, 
    top_p: float, 
    session_id: str,
    dflash_block_size: Optional[int] = None,
    dflash_reasoning_effort: Optional[str] = None,
    top_k: Optional[int] = None,
    thinking: Any = None,
    request_id: Optional[str] = None,
):
    """The synchronous MLX loop that blocks, designed to run inside asyncio.to_thread"""
    friendly_name = model_name.lower().replace(":latest", "")
    if friendly_name not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Model '{model_name}' not supported.")

    model_last_accessed[friendly_name] = time.time()
    config_data = MODEL_REGISTRY[friendly_name]
    logger.info("Starting inference request_id=%s model=%s", request_id or "(unset)", friendly_name)
    model, draft_model, processor, config_obj = manager.get_model_bundle(friendly_name, text_only=(not has_image))
    
    try:
        template_input = template_messages(formatted_messages, config_data.get("family", "generic"))
    except (ValueError, json.JSONDecodeError) as e:
        raise HTTPException(status_code=400, detail=f"Invalid tool history: {e}")

    try:
        default_thinking = True if config_data.get("default_reasoning") else None
        enable_thinking = thinking_enabled(thinking, default=default_thinking)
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
            template_kwargs = {"tokenize": False, "add_generation_prompt": True, "tools": tools}
            if enable_thinking is not None:
                template_kwargs["enable_thinking"] = enable_thinking
            final_prompt = processor.apply_chat_template(conversation, **template_kwargs)
        else:
            template_kwargs = {}
            if enable_thinking is not None:
                template_kwargs["enable_thinking"] = enable_thinking
            final_prompt = apply_chat_template(
                processor,
                config_obj,
                template_input,
                tools=tools,
                num_images=1 if has_image else 0,
                **template_kwargs
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"💥 Chat template formatting error:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Failed applying chat template: {str(e)}")

    # --- FETCH OR CREATE PROMPT CACHE ---
    prompt_cache = manager.get_or_create_cache(friendly_name, session_id=session_id)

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
        
        safe_prefill = 512 if "120b" in friendly_name else (2048 if ("31b" in friendly_name or "26b" in friendly_name) else 4096)
        
        # --- GENERATION ROUTING (DFLASH VS STANDARD) ---
        response_text = ""
        gen_tokens = 0
        tokenizer = getattr(processor, "tokenizer", processor)
        prompt_tokens = len(tokenizer.encode(final_prompt))
        
        is_mtp = config_data.get("draft_kind") == "mtp"
        
        # Track timing split
        gen_start_time = time.time()
        prefill_tps = 0.0
        gen_tps = 0.0

        # Route 1: DFlash2
        if draft_model and HAS_DFLASH and not is_mtp and top_k is None:
            b_size = dflash_block_size or config_data.get("dflash_block_size", 5)
            r_effort = dflash_reasoning_effort or config_data.get("dflash_reasoning_effort", "medium")
            
            dflash_gen = stream_dflash_generate(
                model=model, draft_model=draft_model, processor=processor,
                prompt=final_prompt, max_tokens=max_tokens, temp=temperature,
                top_p=top_p, block_size=b_size, reasoning_effort=r_effort,
                prompt_cache=prompt_cache
            )
            
            for chunk in dflash_gen:
                chunk_text = chunk if isinstance(chunk, str) else chunk.text
                response_text += chunk_text
                gen_tokens += len(tokenizer.encode(chunk_text))
            
            total_duration = time.time() - gen_start_time
            gen_tps = gen_tokens / max(total_duration, 0.001)
            prefill_tps = prompt_tokens / max(total_duration * 0.1, 0.001) # Estimate prefill window for DFlash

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
                
                if config_data.get("prompt_lookup_size"): gen_kwargs["prompt_lookup_size"] = config_data["prompt_lookup_size"]
                if config_data.get("ngram_n"): gen_kwargs["ngram_n"] = config_data["ngram_n"]
                if draft_model and is_mtp:
                    gen_kwargs["draft_model"] = draft_model
                    gen_kwargs["draft_kind"] = "mtp"
                    gen_kwargs["draft_block_size"] = config_data.get("draft_block_size", 4)

                generation_result = generate(**gen_kwargs)
                response_text = generation_result.text
                gen_tokens = getattr(generation_result, "generation_tokens", len(tokenizer.encode(response_text)))
                prompt_tokens = getattr(generation_result, "prompt_tokens", prompt_tokens)
                
                prefill_tps = getattr(generation_result, "prompt_tps", prompt_tokens / max(getattr(generation_result, "prompt_time", 0.1), 0.001))
                gen_tps = getattr(generation_result, "generation_tps", gen_tokens / max(getattr(generation_result, "generation_time", 0.1), 0.001))
                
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
                    "prompt": final_prompt,
                    "model": safe_model,
                    "tokenizer": tokenizer,
                    "max_tokens": max_tokens,
                }
                if sampler:
                    step_kwargs["sampler"] = sampler
                else:
                    step_kwargs["temp"] = temperature
                    step_kwargs["top_p"] = top_p
                    
                if prompt_cache:
                    step_kwargs["prompt_cache"] = prompt_cache
                
                # Do not inject prompt_lookup_num_tokens here:
                # mlx_lm generate_step() strictly rejects external n-gram arguments.
                streamer = stream_generate(**step_kwargs)
                
                response_text = ""
                first_token_time = None
                
                for response in streamer:
                    model_last_accessed[friendly_name] = time.time()
                    
                    if not first_token_time:
                        first_token_time = time.time()
                        prefill_time = max(first_token_time - gen_start_time, 0.001)
                        prefill_tps = prompt_tokens / prefill_time
                        
                    chunk = response.text if hasattr(response, "text") else str(response)
                    response_text += chunk
                
                gen_tokens = len(tokenizer.encode(response_text))
                
                if first_token_time:
                    gen_time = max(time.time() - first_token_time, 0.001)
                    gen_tps = gen_tokens / gen_time
                else:
                    prefill_tps = 0.0
                    gen_tps = 0.0

        # Refresh activity timestamp at completion
        model_last_accessed[friendly_name] = time.time()

        # RECORD METRICS
        stats_tracker.record(friendly_name, prefill_tps, gen_tps)
        
        duration = time.time() - start_time
        logger.info(f"⚡ Completed in {duration:.2f}s | Prefill: {prefill_tps:.1f} tok/s | Gen: {gen_tps:.1f} tok/s")
        
        parsed = parse_model_output(
            response_text,
            family=config_data.get("tool_call_parser", config_data.get("family", "generic")),
            max_tokens=max_tokens,
            generated_tokens=gen_tokens,
        )
        for parse_error in parsed.errors:
            logger.warning("Tool-call parse error: %s", parse_error)
        return parsed.content, parsed.tool_calls, prompt_tokens, gen_tokens, parsed.reasoning, parsed.finish_reason

    except Exception as e:
        logger.error(f"💥 Inference generation error:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Inference execution failed: {str(e)}")


def _sync_create_embeddings(request: EmbeddingRequest):
    friendly_name = request.model.lower().replace(":latest", "")
    if friendly_name not in MODEL_REGISTRY:
        raise HTTPException(status_code=400, detail=f"Model '{request.model}' not supported.")

    model_last_accessed[friendly_name] = time.time()
    start_time = time.time()  # Start timing
    model, _, processor, config_obj = manager.get_model_bundle(friendly_name, text_only=True)
    inputs = request.input if isinstance(request.input, list) else [request.input]
    
    try:
        tokenizer = getattr(processor, "tokenizer", processor)
        batch = tokenizer(inputs, padding=True, return_tensors="np")
        input_ids = mx.array(batch["input_ids"])
        
        if hasattr(model, "embed"):
            embeddings = model.embed(input_ids)
        else:
            out = model(input_ids)
            if isinstance(out, tuple): out = out[0]
            elif hasattr(out, "last_hidden_state"): out = out.last_hidden_state
            embeddings = mx.mean(out, axis=1)

        embeddings_list = embeddings.tolist()
        data = [{"object": "embedding", "embedding": emb, "index": i} for i, emb in enumerate(embeddings_list)]
        total_tokens = int(input_ids.size)
        
        # --- RECORD EMBEDDING STATS ---
        duration = time.time() - start_time
        emb_tps = total_tokens / max(duration, 0.001)
        stats_tracker.record(friendly_name, emb_tps, 0.0)  # Record as prefill, 0 generation
        logger.info(f"⚡ Embedding completed in {duration:.2f}s | Speed: {emb_tps:.1f} tok/s")
        
        return {
            "object": "list",
            "data": data,
            "model": request.model,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens}
        }
    except Exception as e:
        logger.error(f"💥 Embedding generation error:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Embedding execution failed: {str(e)}")
    finally:
        if 'input_ids' in locals(): del input_ids
        if 'embeddings' in locals(): del embeddings
        if 'out' in locals(): del out
        if 'batch' in locals(): del batch
        gc.collect()
        # Force Apple Metal to purge Autorelease Pool immediately
        if hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        else:
            mx.clear_cache()

def _sync_create_ollama_embeddings(request: OllamaEmbedRequest, is_legacy: bool):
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
        tokenizer = getattr(processor, "tokenizer", processor)
        batch = tokenizer(inputs, padding=True, return_tensors="np")
        input_ids = mx.array(batch["input_ids"])
        
        if hasattr(model, "embed"):
            embeddings = model.embed(input_ids)
        else:
            out = model(input_ids)
            if isinstance(out, tuple): out = out[0]
            elif hasattr(out, "last_hidden_state"): out = out.last_hidden_state
            embeddings = mx.mean(out, axis=1)

        embeddings_list = embeddings.tolist()
        total_tokens = int(input_ids.size)
        
        # --- RECORD EMBEDDING STATS ---
        duration_sec = time.time() - start_time
        duration_ns = int(duration_sec * 1e9)
        emb_tps = total_tokens / max(duration_sec, 0.001)
        stats_tracker.record(friendly_name, emb_tps, 0.0)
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
    except Exception as e:
        logger.error(f"💥 Ollama Embedding error:\n{traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=f"Embedding execution failed: {str(e)}")
    finally:
        if 'input_ids' in locals(): del input_ids
        if 'embeddings' in locals(): del embeddings
        if 'out' in locals(): del out
        if 'batch' in locals(): del batch
        gc.collect()
        # Force Apple Metal to purge Autorelease Pool immediately
        if hasattr(mx, "metal") and hasattr(mx.metal, "clear_cache"):
            mx.metal.clear_cache()
        else:
            mx.clear_cache()

# =========================================================
# ASYNC WRAPPERS (Queueing)
# =========================================================

async def _execute_generation(*args, **kwargs):
    """Queues text generation sequentially, offloads to worker thread."""
    async with get_inference_lock():
        return await asyncio.to_thread(_sync_execute_generation, *args, **kwargs)

# ---------------------------------------------------------
# SSE STREAM GENERATORS
# ---------------------------------------------------------
async def openai_sse_generator(model_name: str, clean_text: str, tool_calls: list, p_tokens: int, c_tokens: int,
                               reasoning: Optional[str] = None, finish_reason: str = "stop",
                               request_id: Optional[str] = None):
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
        "usage": {"prompt_tokens": p_tokens, "completion_tokens": c_tokens, "total_tokens": p_tokens + c_tokens}
    }
    yield f"data: {json.dumps(chunk2)}\n\n"
    yield "data: [DONE]\n\n"

async def anthropic_sse_generator(model_name: str, clean_text: str, tool_calls: list, p_tokens: int, c_tokens: int,
                                  reasoning: Optional[str] = None, finish_reason: str = "stop",
                                  request_id: Optional[str] = None):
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

    yield f"event: message_delta\ndata: {json.dumps({'type': 'message_delta', 'delta': {'stop_reason': stop_reason, 'stop_sequence': None}, 'usage': {'output_tokens': c_tokens}})}\n\n"
    yield "event: message_stop\ndata: {\"type\": \"message_stop\"}\n\n"

async def ollama_chat_stream_generator(model_name: str, clean_text: str, tool_calls: list, p_tokens: int, c_tokens: int, duration_ns: int,
                                      reasoning: Optional[str] = None, finish_reason: str = "stop",
                                      request_id: Optional[str] = None):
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
        "eval_count": c_tokens
    }
    yield f"{json.dumps(chunk_done)}\n"

def unload_model(friendly_name: str):
  logger.info(f"⏳ Inactivity timeout (10 min) reached for '{friendly_name}'. Unloading...")
  with manager.lock: # ADDED: Thread safety for cache clearing
      if friendly_name in manager.loaded_models:
        del manager.loaded_models[friendly_name]

      keys_to_del = [k for k in manager.prompt_caches if k.startswith(friendly_name)]
      for k in keys_to_del:
        del manager.prompt_caches[k]

      gc.collect()
      mx.clear_cache()
      model_last_accessed.pop(friendly_name, None)
      logger.info(f"✅ Successfully unloaded '{friendly_name}' from VRAM.")


async def auto_unload_checker():
  while True:
    await asyncio.sleep(30)
    now = time.time()
    for friendly_name, last_used in list(model_last_accessed.items()):
      if friendly_name in manager.loaded_models:
        if now - last_used > IDLE_TIMEOUT_SECONDS:
          # Run the unload synchronously but safely wrapped
          await asyncio.to_thread(unload_model, friendly_name)

# ---------------------------------------------------------
# ROUTE ENDPOINTS
# ---------------------------------------------------------
@app.head("/")
async def ping():
    return Response(status_code=200)

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    logger.info(f"📥 Received OPENAI request for '{request.model}' (stream={request.stream})")
    
    try:
        formatted_messages, has_image = normalize_messages(request.messages)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    clean_text, tool_calls, p_tokens, c_tokens, reasoning, finish_reason = await _execute_generation(
        model_name=request.model,
        formatted_messages=formatted_messages,
        has_image=has_image,
        tools=request.tools,
        max_tokens=request.max_tokens,
        temperature=request.temperature, 
        top_p=request.p if request.p is not None else request.top_p,
        session_id=request.session_id or request.user,
        dflash_block_size=request.dflash_block_size,
        dflash_reasoning_effort=request.dflash_reasoning_effort,
        top_k=request.top_k,
        thinking=request.thinking,
        request_id=request.request_id,
    )

    if request.stream:
        return StreamingResponse(
            openai_sse_generator(request.model, clean_text, tool_calls, p_tokens, c_tokens,
                                 reasoning, finish_reason, request.request_id),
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
            "total_tokens": p_tokens + c_tokens
        }
    }

@app.post("/v1/messages")
async def anthropic_messages(request: AnthropicMessagesRequest):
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

    clean_text, tool_calls, p_tokens, c_tokens, reasoning, finish_reason = await _execute_generation(
        model_name=request.model,
        formatted_messages=formatted_messages,
        has_image=has_image,
        tools=request.tools, 
        max_tokens=request.max_tokens,
        temperature=request.temperature, 
        top_p=request.p if request.p is not None else request.top_p,
        session_id=request.session_id or session_id,
        dflash_block_size=request.dflash_block_size,
        dflash_reasoning_effort=request.dflash_reasoning_effort,
        top_k=request.top_k,
        thinking=request.thinking,
        request_id=request.request_id,
    )

    if request.stream:
        return StreamingResponse(
            anthropic_sse_generator(request.model, clean_text, tool_calls, p_tokens, c_tokens,
                                    reasoning, finish_reason, request.request_id),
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
        }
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
async def ollama_chat(request: OllamaChatRequest):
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
    
    clean_text, tool_calls, p_tokens, c_tokens, reasoning, finish_reason = await _execute_generation(
        model_name=clean_model_name,
        formatted_messages=formatted_messages,
        has_image=has_image,
        tools=request.tools,
        max_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        session_id=None,
        dflash_block_size=opts.get("dflash_block_size"),
        dflash_reasoning_effort=opts.get("dflash_reasoning_effort"),
        top_k=top_k,
        thinking=request.thinking,
        request_id=request.request_id,
    )
    
    duration_ns = int((time.time() - start_time) * 1e9)

    # Route: Streaming vs. Synchronous
    if request.stream:
        return StreamingResponse(
            ollama_chat_stream_generator(request.model, clean_text, tool_calls, p_tokens, c_tokens, duration_ns,
                                         reasoning, finish_reason, request.request_id),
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
        "eval_count": c_tokens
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
                    "context_length": min(config.get("max_context_size", 8192), 16384)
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
    loop = asyncio.get_running_loop()
    # Runs safely in our contained 2-thread pool
    return await loop.run_in_executor(EMBEDDING_EXECUTOR, _sync_create_embeddings, request)

@app.post("/api/embed")
@app.post("/api/embeddings")
async def create_ollama_embeddings(request: OllamaEmbedRequest, req: Request):
    logger.info(f"📥 Received OLLAMA EMBEDDING request for '{request.model}'")
    is_legacy = req.url.path.endswith("/embeddings")
    loop = asyncio.get_running_loop()
    # Runs safely in our contained 2-thread pool
    return await loop.run_in_executor(EMBEDDING_EXECUTOR, _sync_create_ollama_embeddings, request, is_legacy)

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
