"""Endpoint orchestration tests with MLX imports stubbed (no model/runtime load)."""
import asyncio
import importlib.util
import json
import os
import sys
import types
import unittest
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


def _module(name, package=False, **attrs):
    module = types.ModuleType(name)
    if package:
        module.__path__ = []
    for key, value in attrs.items():
        setattr(module, key, value)
    sys.modules[name] = module
    return module


def _install_mlx_stubs():
    mx = _module("mlx.core", clear_cache=lambda: None, eval=lambda *args, **kwargs: None)
    _module("mlx", package=True, core=mx)
    _module("mlx_vlm", package=True, load=lambda *a, **k: None, generate=lambda **k: None)
    _module("mlx_vlm.prompt_utils", apply_chat_template=lambda *a, **k: "prompt")
    _module("mlx_vlm.utils", load_config=lambda *a, **k: {})
    _module("mlx_vlm.models", package=True)
    _module("mlx_vlm.models.cache", make_prompt_cache=lambda *a, **k: None)
    mlx_lm = _module("mlx_lm", package=True)
    mlx_lm_utils = _module("mlx_lm.utils", _load_tokenizer=lambda *a, **k: None)
    mlx_lm.utils = mlx_lm_utils
    mlx_lm.stream_generate = lambda **kwargs: iter([SimpleNamespace(text="ok")])
    _module("mlx_lm.sample_utils", make_sampler=lambda **kwargs: object())


@unittest.skipUnless(importlib.util.find_spec("fastapi") and importlib.util.find_spec("pydantic"),
                     "endpoint test needs the server's FastAPI/Pydantic runtime")
class ServerEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_mlx_stubs()
        from server import dflash_server
        cls.server = dflash_server

    def test_extract_slot_id_reads_standard_user_field(self):
        extract = self.server.extract_slot_id
        # Standard OpenAI "user" carrying a slot- namespace becomes the cache slot.
        req = SimpleNamespace(user="slot-reducer", session_id=None)
        self.assertEqual(extract(req, None), "reducer")
        # An ordinary user string with no slot- prefix is not a cache namespace.
        plain = SimpleNamespace(user="alice@example.com", session_id=None)
        self.assertIsNone(extract(plain, None))
        # Explicit slot_id still wins over the user field.
        explicit = SimpleNamespace(slot_id="compactor", user="slot-reducer", session_id=None)
        self.assertEqual(extract(explicit, None), "compactor")
        # Legacy X-Gobot-Slot header still works as a fallback.
        headers = {"X-Gobot-Slot": "safety"}
        req2 = SimpleNamespace(user=None, session_id=None)
        self.assertEqual(extract(req2, SimpleNamespace(headers=headers)), "safety")

    def test_openai_valid_request_reaches_generation_and_returns_correlation_id(self):
        request = SimpleNamespace(
            model="broadcom/mellum-2.1",
            messages=[{"role": "assistant", "content": "prior", "reasoning_content": "thinking",
                       "tool_calls": [{"id": "call-7", "type": "function",
                                       "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}}]},
                      {"role": "tool", "tool_call_id": "call-7", "name": "lookup", "content": "done"}],
            tools=[], max_tokens=20, temperature=0.2, top_p=0.9, p=None, top_k=None,
            user=None, session_id="session-1", request_id="req-1", thinking={"type": "enabled"},
            preserve_thinking=True, reasoning_effort="low", chat_template_kwargs={"custom": "kept"},
            stream=False, dflash_block_size=None, draft_block_size=None, dflash_reasoning_effort=None,
        )
        cache_metrics = {"cache_status": "hit", "cached_tokens": 2, "cache_hit": True,
                         "timings": {"prompt_n": 3, "predicted_n": 4, "prompt_ms": 1.5}}
        execute = AsyncMock(return_value=("answer", [], 3, 4, "separate thought", "stop", cache_metrics))
        with patch.object(self.server, "_execute_generation", execute):
            result = asyncio.run(self.server.chat_completions(request))
        self.assertEqual(result["request_id"], "req-1")
        self.assertEqual(result["choices"][0]["message"]["reasoning_content"], "separate thought")
        self.assertEqual(result["prompt_cache"]["cached_tokens"], 2)
        self.assertTrue(result["prompt_cache"]["cache_hit"])
        self.assertEqual(result["timings"]["prompt_ms"], 1.5)
        self.assertEqual(result["usage"]["prompt_tokens_details"]["cached_tokens"], 2)
        kwargs = execute.await_args.kwargs
        self.assertEqual(kwargs["session_id"], "session-1")
        self.assertEqual(kwargs["request_id"], "req-1")
        self.assertEqual(kwargs["thinking"], {"type": "enabled"})
        self.assertTrue(kwargs["preserve_thinking"])
        self.assertEqual(kwargs["reasoning_effort"], "low")
        self.assertEqual(kwargs["chat_template_kwargs"], {"custom": "kept"})
        messages = kwargs["formatted_messages"]
        self.assertEqual(messages[0]["tool_calls"][0]["id"], "call-7")
        self.assertEqual(messages[0]["reasoning_content"], "thinking")
        self.assertEqual(messages[1]["tool_call_id"], "call-7")

    def test_anthropic_and_ollama_wire_template_controls_to_generation(self):
        server = self.server
        execute = AsyncMock(return_value=("ok", [], 1, 1, None, "stop", {}))
        anthropic = server.AnthropicMessagesRequest(
            model="test/qwen", messages=[{"role": "user", "content": "hi"}],
            thinking=True, preserve_thinking=True, reasoning_effort="medium",
            chat_template_kwargs={"custom": "anthropic"},
        )
        with patch.object(server, "_execute_generation_for_request", execute):
            asyncio.run(server.anthropic_messages(anthropic))
        anth_kwargs = execute.await_args.kwargs
        self.assertTrue(anth_kwargs["thinking"])
        self.assertTrue(anth_kwargs["preserve_thinking"])
        self.assertEqual(anth_kwargs["reasoning_effort"], "medium")
        self.assertEqual(anth_kwargs["chat_template_kwargs"], {"custom": "anthropic"})

        execute.reset_mock()
        ollama = server.OllamaChatRequest(
            model="test/qwen", messages=[{"role": "user", "content": "hi"}],
            stream=False, preserve_thinking=False, reasoning_effort="low",
            chat_template_kwargs={}, options={
                "enable_thinking": True, "preserve_thinking": True,
                "reasoning_effort": "medium", "chat_template_kwargs": {"custom": "nested"},
                "draft_block_size": 5,
            },
        )
        with patch.object(server, "_execute_generation_for_request", execute):
            asyncio.run(server.ollama_chat(ollama))
        ollama_kwargs = execute.await_args.kwargs
        self.assertTrue(ollama_kwargs["thinking"])
        self.assertFalse(ollama_kwargs["preserve_thinking"])
        self.assertEqual(ollama_kwargs["reasoning_effort"], "low")
        self.assertEqual(ollama_kwargs["chat_template_kwargs"], {})
        self.assertEqual(ollama_kwargs["draft_block_size"], 5)

    def test_template_request_fields_are_typed_and_reserved_fields_cannot_be_overridden(self):
        request = self.server.ChatCompletionRequest(
            model="test/qwen", messages=[], preserve_thinking=True,
            reasoning_effort="medium", chat_template_kwargs={"temperature": 0.2},
        )
        self.assertTrue(request.preserve_thinking)
        self.assertEqual(request.reasoning_effort, "medium")
        self.assertEqual(request.chat_template_kwargs, {"temperature": 0.2})

        load_model = Mock()
        invalid = self.server.ChatCompletionRequest(
            model="test/qwen", messages=[], chat_template_kwargs={"tools": []}
        )
        with patch.dict(self.server.MODEL_REGISTRY, {
            "test/qwen": {"family": "qwen3.6", "backend": "mlx_lm"}
        }):
            with patch.object(self.server.manager, "get_model_bundle", load_model):
                # Validation happens before backend loading.
                with self.assertRaises(self.server.HTTPException) as raised:
                    self.server._sync_execute_generation_inner(
                        model_name=invalid.model, formatted_messages=[], has_image=False, tools=[{}],
                        max_tokens=1, temperature=0.1, top_p=1.0, session_id=None,
                        chat_template_kwargs=invalid.chat_template_kwargs,
                    )
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("server-controlled fields: tools", str(raised.exception.detail))
        load_model.assert_not_called()

    def test_explicit_draft_block_size_is_strict_and_mtp_only(self):
        for value in (True, 1.0, "4", 0, 1, 9):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    self.server.ChatCompletionRequest(
                        model="test/gemma", messages=[], draft_block_size=value
                    )

        load_model = Mock()
        with patch.dict(self.server.MODEL_REGISTRY, {
            "test/gemma-mtp": {
                "family": "gemma4", "backend": "mlx_vlm", "draft_kind": "mtp",
                "draft_model": "/draft", "draft_block_size": 4,
            }
        }):
            with patch.object(self.server.manager, "get_model_bundle", load_model):
                with self.assertRaises(self.server.HTTPException) as raised:
                    self.server._sync_execute_generation_inner(
                        model_name="test/gemma-mtp", formatted_messages=[], has_image=False,
                        tools=None, max_tokens=128, temperature=0.1, top_p=1.0,
                        session_id=None, draft_block_size=1,
                    )
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("2 through 8", raised.exception.detail)
        load_model.assert_not_called()

        load_model.reset_mock()
        with patch.dict(self.server.MODEL_REGISTRY, {
            "test/gemma-mtp": {
                "family": "gemma4", "backend": "mlx_vlm", "draft_kind": "mtp",
                "draft_model": "/draft", "draft_block_size": 4,
            }
        }):
            with patch.object(self.server.manager, "get_model_bundle", load_model):
                with self.assertRaises(self.server.HTTPException) as raised:
                    self.server._sync_execute_generation_inner(
                        model_name="test/gemma-mtp", formatted_messages=[], has_image=False,
                        tools=None, max_tokens=128, temperature=0.1, top_p=1.0,
                        session_id=None, dflash_block_size=1,
                    )
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("2 through 8", raised.exception.detail)
        load_model.assert_not_called()

        load_model = Mock()
        with patch.dict(self.server.MODEL_REGISTRY, {
            "test/plain": {"family": "mellum", "backend": "mlx_lm"}
        }):
            with patch.object(self.server.manager, "get_model_bundle", load_model):
                with self.assertRaises(self.server.HTTPException) as raised:
                    self.server._sync_execute_generation_inner(
                        model_name="test/plain", formatted_messages=[], has_image=False, tools=None,
                        max_tokens=1, temperature=0.1, top_p=1.0, session_id=None,
                        draft_block_size=3,
                    )
        self.assertEqual(raised.exception.status_code, 400)
        load_model.assert_not_called()

    def test_mtp_request_block_size_reaches_native_generator_and_reports_real_delta(self):
        server = self.server
        generated = []
        drafter = object()

        class Model:
            def parameters(self):
                return []

        class Processor:
            def encode(self, text, **kwargs):
                return [1, 2, 3]

        def render(*args, **kwargs):
            return "gemma prompt"

        def generate(**kwargs):
            generated.append(kwargs)
            return SimpleNamespace(text="Done", prompt_tokens=3, generation_tokens=2,
                                   prompt_tps=20.0, generation_tps=10.0, finish_reason="stop")

        config = {
            "family": "gemma4", "tool_call_parser": "gemma4", "backend": "mlx_vlm",
            "vision": True, "draft_kind": "mtp", "draft_model": "/draft", "draft_block_size": 4,
            "max_context_size": 32,
        }
        plan = {"cache": None, "prompt_suffix": (1, 2, 3), "identity": None,
                "session_id": "s", "cache_hit_tokens": 0, "cache_status": "disabled"}
        with patch.dict(server.MODEL_REGISTRY, {"test/gemma-mtp": config}):
            with patch.object(server.manager, "get_model_bundle", return_value=(Model(), drafter, Processor(), {})):
                with patch.object(server, "apply_chat_template", side_effect=render):
                    with patch.object(server.manager, "prepare_prefix_cache", return_value=plan):
                        with patch.object(server.stats_tracker, "record"):
                            with patch.object(server, "snapshot_speculation_stats", return_value=(2, 1.0, 4)):
                                with patch.object(server, "speculation_stats_since", return_value={
                                    "rounds": 3, "accepted": 7, "drafted": 12,
                                    "acceptance_rate": 7 / 12,
                                }):
                                    with patch.object(server, "generate", side_effect=generate):
                                        result = server._sync_execute_generation(
                                            model_name="test/gemma-mtp",
                                            formatted_messages=[{"role": "user", "content": "hi"}],
                                            has_image=False, tools=None, max_tokens=8, temperature=0.2,
                                            top_p=0.9, session_id="s", thinking=True, draft_block_size=6,
                                            request_id="r-mtp",
                                        )
        self.assertEqual(generated[0]["draft_kind"], "mtp")
        self.assertEqual(generated[0]["draft_block_size"], 6)
        self.assertEqual(result[6]["speculation"], {
            "draft_block_size": 6, "rounds": 3, "accepted": 7, "drafted": 12,
            "acceptance_rate": 7 / 12,
        })

    def test_openai_invalid_content_returns_400_before_generation(self):
        request = SimpleNamespace(model="broadcom/mellum-2.1", stream=False,
                                  messages=[{"role": "user", "content": 9}])
        execute = AsyncMock()
        with patch.object(self.server, "_execute_generation", execute):
            with self.assertRaises(self.server.HTTPException) as raised:
                asyncio.run(self.server.chat_completions(request))
        self.assertEqual(raised.exception.status_code, 400)
        execute.assert_not_awaited()

    def test_http_disconnect_cancels_waiter_but_keeps_native_worker_leased(self):
        server = self.server
        entered = threading.Event()
        release = threading.Event()
        disconnected = threading.Event()
        next_started = threading.Event()

        class Request:
            async def is_disconnected(self):
                return disconnected.is_set()

        def slow_generation(**kwargs):
            entered.set()
            release.wait(2)
            return None

        def next_native_job():
            next_started.set()
            return "next"

        async def exercise():
            with patch.object(server, "_sync_execute_generation_inner", side_effect=slow_generation):
                first = asyncio.create_task(server._execute_generation_for_request(Request(), model_name="test"))
                await asyncio.to_thread(entered.wait, 1)
                self.assertTrue(entered.is_set())
                disconnected.set()
                with self.assertRaises(server.HTTPException) as raised:
                    await first
                self.assertEqual(raised.exception.status_code, 499)

                second = asyncio.create_task(server.NATIVE_WORKER.run(next_native_job))
                await asyncio.sleep(0.08)
                self.assertFalse(next_started.is_set())
                self.assertEqual(len(server.manager._request_events), 1)
                release.set()
                self.assertEqual(await second, "next")
                await asyncio.sleep(0)
                self.assertEqual(server.manager._request_events, {})

        try:
            asyncio.run(exercise())
        finally:
            release.set()

    def test_anthropic_thinking_text_and_tools_get_distinct_block_indices(self):
        async def collect():
            return [item async for item in self.server.anthropic_sse_generator(
                "model", "answer", [{"id": "call_x", "function": {"name": "f", "arguments": "{}"}}],
                2, 3, "thought", "tool_calls", "req-2")]
        events = asyncio.run(collect())
        blocks = []
        for event in events:
            if "event: content_block_start" in event:
                data = json.loads(event.split("data: ", 1)[1])
                blocks.append((data["index"], data["content_block"]["type"]))
        self.assertEqual(blocks, [(0, "thinking"), (1, "text"), (2, "tool_use")])
        self.assertIn('"request_id": "req-2"', events[0])
        self.assertFalse(any("signature_delta" in event for event in events))
        self.assertFalse(any('"signature": "local"' in event for event in events))

    def test_cache_budget_is_divided_across_reuse_stores_and_zero_disables_apc(self):
        with patch.dict(os.environ, {"MLX_PREFIX_CACHE_BYTES": "300"}):
            manager = self.server.DynamicMLXModelManager({
                "test": {"family": "gemma4", "backend": "mlx_vlm", "apc_cache": True}
            })
        self.assertEqual(manager.prefix_cache.byte_budget, 100)
        self.assertEqual(manager.state_snapshot_cache.byte_budget, 100)

        with patch.dict(os.environ, {"MLX_PREFIX_CACHE_BYTES": "0"}):
            disabled = self.server.DynamicMLXModelManager({
                "test": {"family": "gemma4", "backend": "mlx_vlm", "apc_cache": True}
            })
        route = disabled.get_apc_route("test", object(), object(), {}, "session")
        self.assertEqual(route, (None, None, "disabled"))

        quantized = self.server.DynamicMLXModelManager({
            "test": {"family": "gemma4", "backend": "mlx_vlm", "apc_cache": True,
                     "kv_v_bits": 3}
        })
        route = quantized.get_apc_route("test", object(), object(), {}, "session")
        self.assertEqual(route, (None, None, "unsupported_kv_layout"))

        self.assertFalse(self.server.MODEL_REGISTRY["broadcom/gemma-4-26b-a4b"]["prompt_cache"])
        self.assertFalse(self.server.MODEL_REGISTRY["broadcom/gemma-4-31b"]["prompt_cache"])
        self.assertFalse(self.server.MODEL_REGISTRY["broadcom/gemma-4-31b"]["apc_cache"])

    def test_sync_template_receives_mellum_default_and_explicit_thinking(self):
        server = self.server
        seen = []

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                seen.append(kwargs)
                return "rendered prompt"

            def encode(self, text):
                return [1 for _ in text]

        class Model:
            def parameters(self):
                return []

        config = {"family": "mellum", "backend": "mlx_lm", "default_reasoning": "high"}
        with patch.dict(server.MODEL_REGISTRY, {"test/mellum": config}):
            tokenizer = Tokenizer()
            with patch.object(server.manager, "get_model_bundle", return_value=(Model(), None, tokenizer, {})):
                with patch.object(server.manager, "prepare_prefix_cache", side_effect=lambda _name, _sid, tokens, *_args, **_kwargs: {
                    "cache": None, "prompt_suffix": tuple(tokens), "identity": None,
                    "session_id": _sid, "cache_hit_tokens": 0, "cache_status": "disabled",
                }):
                    with patch.object(server.stats_tracker, "record"):
                        common = dict(model_name="test/mellum", formatted_messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                                      has_image=False, tools=None, max_tokens=8, temperature=0.1, top_p=1.0, session_id=None)
                        server._sync_execute_generation(**common, thinking=None, request_id="r-default")
                        server._sync_execute_generation(**common, thinking=False, request_id="r-explicit")
        self.assertEqual(seen[0]["enable_thinking"], True)
        self.assertEqual(seen[1]["enable_thinking"], False)

    def test_sync_generation_passes_exact_token_ids_and_bounded_prefill(self):
        server = self.server
        generated = []

        class Tokenizer:
            bos_token = None

            def apply_chat_template(self, messages, **kwargs):
                return "prefix-generation" if kwargs["add_generation_prompt"] else "prefix"

            def encode(self, text, **kwargs):
                return [31, 32, 33, 34] if text == "prefix-generation" else [31, 32, 33]

        class Model:
            def parameters(self):
                return []

        def stream_generate(**kwargs):
            generated.append(kwargs)
            callback = kwargs.get("prompt_progress_callback")
            if callback:
                callback(4, 4)
            return iter([
                SimpleNamespace(text="a", token=41, generation_tokens=1, prompt_tps=20.0, generation_tps=10.0),
                SimpleNamespace(text="b", token=42, generation_tokens=2, prompt_tps=20.0, generation_tps=10.0,
                               finish_reason="stop"),
            ])

        config = {"family": "mellum", "backend": "mlx_lm", "max_context_size": 32, "prefill_step_size": 7}
        plan = {"cache": None, "prompt_suffix": (31, 32, 33, 34), "identity": None,
                "session_id": "s", "cache_hit_tokens": 0, "cache_status": "unsupported_kv_layout"}
        with patch.dict(server.MODEL_REGISTRY, {"test/mellum": config}):
            with patch.object(server.manager, "get_model_bundle", return_value=(Model(), None, Tokenizer(), {})):
                with patch.object(server.manager, "prepare_prefix_cache", return_value=plan):
                    with patch.object(server.stats_tracker, "record"):
                        with patch.object(sys.modules["mlx_lm"], "stream_generate", side_effect=stream_generate):
                            result = server._sync_execute_generation(
                                model_name="test/mellum", formatted_messages=[{"role": "user", "content": "hi"}],
                                has_image=False, tools=None, max_tokens=2, temperature=0.2, top_p=0.9,
                                session_id="s", thinking=False, request_id="r-prefill",
                            )
        self.assertEqual(generated[0]["prompt"], [31, 32, 33, 34])
        self.assertEqual(generated[0]["prefill_step_size"], 7)
        self.assertEqual(generated[0]["max_tokens"], 2)
        self.assertEqual(result[2:4], (4, 2))
        self.assertEqual(result[5], "stop")
        self.assertEqual(result[6]["cache_status"], "unsupported_kv_layout")
        self.assertEqual(result[6]["cached_tokens"], 0)
        self.assertFalse(result[6]["cache_hit"])
        self.assertEqual(result[6]["timings"]["prompt_n"], 4)

    def test_snapshot_cache_uses_last_stable_prefill_boundary(self):
        server = self.server
        saved = []
        snapshot_store = SimpleNamespace(resident_bytes=0, byte_budget=1024)
        cache = SimpleNamespace(offset=0)

        class Tokenizer:
            bos_token = None

            def apply_chat_template(self, messages, **kwargs):
                return "prefix-generation" if kwargs["add_generation_prompt"] else "prefix"

            def encode(self, text, **kwargs):
                return [31, 32, 33, 34] if text == "prefix-generation" else [31, 32, 33]

        class Model:
            def parameters(self):
                return []

        def stream_generate(**kwargs):
            def responses():
                callback = kwargs["prompt_progress_callback"]
                callback(0, 4)
                cache.offset = 3
                callback(3, 4)
                # generate_step then consumes the final prompt token and its
                # lookahead token before the first response is yielded.
                cache.offset = 5
                callback(4, 4)
                yield SimpleNamespace(text="<tool_call>...", token=81,
                                       generation_tokens=1, prompt_tps=20.0,
                                       generation_tps=10.0, finish_reason="stop")
            return responses()

        plan = {"cache": [cache], "prompt_suffix": (31, 32, 33, 34), "identity": "id",
                "session_id": "s", "cache_hit_tokens": 0, "cache_status": "miss",
                "cache_store": snapshot_store}
        config = {"family": "mellum", "backend": "mlx_lm", "max_context_size": 32}
        with patch.dict(server.MODEL_REGISTRY, {"test/mellum": config}):
            with patch.object(server.manager, "get_model_bundle", return_value=(Model(), None, Tokenizer(), {})):
                with patch.object(server.manager, "prepare_prefix_cache", return_value=plan):
                    with patch.object(server.manager, "state_snapshot_cache", snapshot_store):
                        with patch.object(server.manager, "save_prefix_cache",
                                          side_effect=lambda _plan, tokens, _rid=None: saved.append((tuple(tokens), cache.offset)) or True):
                            with patch.object(server.stats_tracker, "record"):
                                with patch.object(server, "_supports_prompt_progress_callback", return_value=True):
                                    with patch.object(sys.modules["mlx_lm"], "stream_generate", side_effect=stream_generate):
                                        result = server._sync_execute_generation(
                                            model_name="test/mellum",
                                            formatted_messages=[{"role": "user", "content": "hi"}],
                                            has_image=False, tools=None, max_tokens=1, temperature=0.2,
                                            top_p=0.9, session_id="s", thinking=False, request_id="r-snapshot",
                                        )
        self.assertEqual(saved, [((31, 32, 33), 3)])
        self.assertEqual(result[5], "stop")
        self.assertTrue(result[6]["cache_stored"])

    def test_snapshot_boundary_selects_last_full_prefill_chunk(self):
        server = self.server
        self.assertEqual(server._last_prefill_snapshot_boundary(0, 2807, 512, 2798), (2560, 2560))
        self.assertEqual(server._last_prefill_snapshot_boundary(0, 2807, 2048, 2798), (2048, 2048))
        self.assertEqual(server._last_prefill_snapshot_boundary(2560, 271, 512, 2822), (2560, 0))
        self.assertIsNone(server._last_prefill_snapshot_boundary(0, 1, 512, 0))

    def test_snapshot_cache_hit_callback_uses_suffix_progress_and_absolute_offset(self):
        server = self.server
        saved = []
        snapshot_store = SimpleNamespace(resident_bytes=0, byte_budget=1024)
        cache = SimpleNamespace(offset=3)

        class Tokenizer:
            bos_token = None

            def apply_chat_template(self, messages, **kwargs):
                return "prefix-generation" if kwargs["add_generation_prompt"] else "prefix"

            def encode(self, text, **kwargs):
                return [31, 32, 33, 34] if text == "prefix-generation" else [31, 32, 33]

        class Model:
            def parameters(self):
                return []

        def stream_generate(**kwargs):
            def responses():
                callback = kwargs["prompt_progress_callback"]
                callback(0, 1)  # suffix progress begins after the 3-token hit
                cache.offset = 5
                callback(1, 1)
                yield SimpleNamespace(text="x", token=81, generation_tokens=1,
                                      prompt_tps=20.0, generation_tps=10.0,
                                      finish_reason="stop")
            return responses()

        plan = {"cache": [cache], "prompt_suffix": (34,), "identity": "id",
                "session_id": "s", "cache_hit_tokens": 3, "cache_status": "hit",
                "cache_store": snapshot_store}
        config = {"family": "mellum", "backend": "mlx_lm", "max_context_size": 32}
        with patch.dict(server.MODEL_REGISTRY, {"test/mellum": config}):
            with patch.object(server.manager, "get_model_bundle", return_value=(Model(), None, Tokenizer(), {})):
                with patch.object(server.manager, "prepare_prefix_cache", return_value=plan):
                    with patch.object(server.manager, "state_snapshot_cache", snapshot_store):
                        with patch.object(server.manager, "save_prefix_cache",
                                          side_effect=lambda _plan, tokens, _rid=None: saved.append((tuple(tokens), cache.offset)) or True):
                            with patch.object(server.stats_tracker, "record"):
                                with patch.object(server, "_supports_prompt_progress_callback", return_value=True):
                                    with patch.object(sys.modules["mlx_lm"], "stream_generate", side_effect=stream_generate):
                                        server._sync_execute_generation(
                                            model_name="test/mellum",
                                            formatted_messages=[{"role": "user", "content": "hi"}],
                                            has_image=False, tools=None, max_tokens=1, temperature=0.2,
                                            top_p=0.9, session_id="s", thinking=False,
                                            request_id="r-snapshot-hit",
                                        )
        self.assertEqual(saved, [((31, 32, 33), 3)])

    def test_snapshot_cache_fails_closed_without_callback_or_exact_offset(self):
        server = self.server
        saved = []
        statuses = []

        class Tokenizer:
            bos_token = None

            def apply_chat_template(self, messages, **kwargs):
                return "prefix-generation" if kwargs["add_generation_prompt"] else "prefix"

            def encode(self, text, **kwargs):
                return [31, 32, 33, 34] if text == "prefix-generation" else [31, 32, 33]

        class Model:
            def parameters(self):
                return []

        for callback_mode, cache_offset in (("missing", 5), ("present", 6), ("mixed", None)):
            cache = SimpleNamespace(offset=0)
            second_cache = SimpleNamespace(offset=0)
            cache_list = [cache] if callback_mode != "mixed" else [cache, second_cache]
            snapshot_store = SimpleNamespace(resident_bytes=0, byte_budget=1024)
            plan = {"cache": cache_list, "prompt_suffix": (31, 32, 33, 34), "identity": "id",
                    "session_id": "s", "cache_hit_tokens": 0, "cache_status": "miss",
                    "cache_store": snapshot_store}

            def stream_generate(**kwargs):
                def responses():
                    cache.offset = cache_offset if cache_offset is not None else 5
                    second_cache.offset = 4 if callback_mode == "mixed" else cache.offset
                    callback = kwargs.get("prompt_progress_callback")
                    if callback_mode != "missing" and callback:
                        callback(3, 4)
                    yield SimpleNamespace(text="x", token=81, generation_tokens=1,
                                          prompt_tps=20.0, generation_tps=10.0,
                                          finish_reason="length")
                return responses()

            with patch.dict(server.MODEL_REGISTRY, {"test/mellum": {
                    "family": "mellum", "backend": "mlx_lm", "max_context_size": 32}}):
                with patch.object(server.manager, "get_model_bundle", return_value=(Model(), None, Tokenizer(), {})):
                    with patch.object(server.manager, "prepare_prefix_cache", return_value=plan):
                        with patch.object(server.manager, "state_snapshot_cache", snapshot_store):
                            with patch.object(server.manager, "save_prefix_cache",
                                              side_effect=lambda *_args: saved.append(callback_mode) or True):
                                with patch.object(server.stats_tracker, "record"):
                                    with patch.object(server, "_supports_prompt_progress_callback", return_value=True):
                                        with patch.object(sys.modules["mlx_lm"], "stream_generate", side_effect=stream_generate):
                                            result = server._sync_execute_generation(
                                                model_name="test/mellum",
                                                formatted_messages=[{"role": "user", "content": "hi"}],
                                                has_image=False, tools=None, max_tokens=1, temperature=0.2,
                                                top_p=0.9, session_id="s", thinking=False,
                                                request_id=f"r-snapshot-{callback_mode}",
                                            )
            statuses.append(result[6]["cache_status"])
        self.assertEqual(saved, [])
        self.assertEqual(statuses, ["not_reusable"] * 3)

    def test_snapshot_cache_cancellation_before_first_yield_never_saves(self):
        server = self.server
        saved = []
        snapshot_store = SimpleNamespace(resident_bytes=0, byte_budget=1024)
        cache = SimpleNamespace(offset=0)

        class Tokenizer:
            bos_token = None

            def apply_chat_template(self, messages, **kwargs):
                return "prefix-generation" if kwargs["add_generation_prompt"] else "prefix"

            def encode(self, text, **kwargs):
                return [31, 32, 33, 34] if text == "prefix-generation" else [31, 32, 33]

        class Model:
            def parameters(self):
                return []

        def stream_generate(**kwargs):
            def responses():
                cache.offset = 3
                kwargs["prompt_progress_callback"](3, 4)
                cache.offset = 5
                yield SimpleNamespace(text="x", token=81, generation_tokens=1,
                                      prompt_tps=20.0, generation_tps=10.0,
                                      finish_reason="length")
            return responses()

        plan = {"cache": [cache], "prompt_suffix": (31, 32, 33, 34), "identity": "id",
                "session_id": "s", "cache_hit_tokens": 0, "cache_status": "miss",
                "cache_store": snapshot_store}
        config = {"family": "mellum", "backend": "mlx_lm", "max_context_size": 32}
        with patch.dict(server.MODEL_REGISTRY, {"test/mellum": config}):
            with patch.object(server.manager, "get_model_bundle", return_value=(Model(), None, Tokenizer(), {})):
                with patch.object(server.manager, "prepare_prefix_cache", return_value=plan):
                    with patch.object(server.manager, "state_snapshot_cache", snapshot_store):
                        with patch.object(server.manager, "request_cancelled", side_effect=[False, True, True]):
                            with patch.object(server.manager, "save_prefix_cache",
                                              side_effect=lambda *_args: saved.append(True) or True):
                                with patch.object(server.stats_tracker, "record"):
                                    with patch.object(server, "_supports_prompt_progress_callback", return_value=True):
                                        with patch.object(sys.modules["mlx_lm"], "stream_generate", side_effect=stream_generate):
                                            result = server._sync_execute_generation(
                                                model_name="test/mellum",
                                                formatted_messages=[{"role": "user", "content": "hi"}],
                                                has_image=False, tools=None, max_tokens=1, temperature=0.2,
                                                top_p=0.9, session_id="s", thinking=False,
                                                request_id="r-snapshot-cancel",
                                            )
        self.assertIsNone(result)
        self.assertEqual(saved, [])

    def test_qwen_template_controls_and_prefilled_thinking_reach_parser(self):
        server = self.server
        seen = []

        class Tokenizer:
            bos_token = None

            def apply_chat_template(self, messages, **kwargs):
                seen.append(kwargs)
                return "<think>\n"

            def encode(self, text, **kwargs):
                return [31, 32, 33]

        class Model:
            def parameters(self):
                return []

        def stream_generate(**kwargs):
            return iter([SimpleNamespace(
                text=("started thinking</think><|channel|>final\nSubmitted."
                      "<tool_call><function=submit>\n<parameter=count>\n5\n</parameter>"
                      "</function></tool_call>"),
                token=81, generation_tokens=1, prompt_tps=20.0,
                generation_tps=10.0, finish_reason="stop",
            )])

        config = {"family": "qwen3.6", "tool_call_parser": "qwen3.6", "backend": "mlx_lm",
                  "max_context_size": 32}
        plan = {"cache": None, "prompt_suffix": (31, 32, 33), "identity": None,
                "session_id": "s", "cache_hit_tokens": 0, "cache_status": "disabled"}
        tools = [{"type": "function", "function": {
            "name": "submit", "parameters": {
                "type": "object", "properties": {"count": {"type": "integer"}},
            },
        }}]
        with patch.dict(server.MODEL_REGISTRY, {"test/qwen": config}):
            with patch.object(server.manager, "get_model_bundle", return_value=(Model(), None, Tokenizer(), {})):
                with patch.object(server.manager, "prepare_prefix_cache", return_value=plan):
                    with patch.object(server.stats_tracker, "record"):
                        with patch.object(sys.modules["mlx_lm"], "stream_generate", side_effect=stream_generate):
                            result = server._sync_execute_generation(
                                model_name="test/qwen",
                                formatted_messages=[{"role": "user", "content": "submit five"}],
                                has_image=False, tools=tools, max_tokens=8, temperature=0.2, top_p=0.9,
                                session_id="s", thinking=None, preserve_thinking=True,
                                reasoning_effort=None, chat_template_kwargs={"custom_flag": "kept"},
                                request_id="r-qwen",
                            )
        self.assertTrue(seen[0]["enable_thinking"])
        self.assertTrue(seen[0]["preserve_thinking"])
        self.assertEqual(seen[0]["custom_flag"], "kept")
        self.assertEqual(result[0], "Submitted.")
        self.assertEqual(result[4], "started thinking")
        self.assertEqual(result[1][0]["function"]["name"], "submit")
        self.assertEqual(json.loads(result[1][0]["function"]["arguments"]), {"count": 5})

    def test_gemma_prefilled_thought_is_detected_from_actual_prompt_suffix(self):
        server = self.server
        seen = []
        completion = (
            "Private reasoning.<channel|><|channel>final\nSubmitted."
            "<|tool_call>call:submit{count:5}<tool_call|>"
        )

        class Processor:
            def encode(self, text, **kwargs):
                return [31, 32, 33]

        class Model:
            def parameters(self):
                return []

        def render(*args, **kwargs):
            seen.append(kwargs)
            return "<|channel>thought\n"

        def generate(**kwargs):
            return SimpleNamespace(text=completion, prompt_tokens=3, generation_tokens=1,
                                   prompt_tps=20.0, generation_tps=10.0, finish_reason="stop")

        class Tokenizer:
            def encode(self, text, **kwargs):
                return [31, 32, 33]

        config = {"family": "gemma4", "tool_call_parser": "gemma4", "backend": "mlx_vlm",
                  "vision": True, "max_context_size": 32}
        plan = {"cache": None, "prompt_suffix": (31, 32, 33), "identity": None,
                "session_id": "s", "cache_hit_tokens": 0, "cache_status": "unsupported_route"}
        tools = [{"type": "function", "function": {
            "name": "submit", "parameters": {
                "type": "object", "properties": {"count": {"type": "integer"}},
            },
        }}]
        with patch.dict(server.MODEL_REGISTRY, {"test/gemma": config}):
            with patch.object(server.manager, "get_model_bundle", return_value=(Model(), None, Processor(), {})):
                with patch.object(server, "apply_chat_template", side_effect=render):
                    with patch.object(server.manager, "prepare_prefix_cache", return_value=plan):
                        with patch.object(server.stats_tracker, "record"):
                            with patch.object(server, "generate", side_effect=generate):
                                result = server._sync_execute_generation(
                                    model_name="test/gemma", formatted_messages=[{"role": "user", "content": "submit"}],
                                    has_image=False, tools=tools, max_tokens=8, temperature=0.2, top_p=0.9,
                                    session_id="s", thinking=True, request_id="r-gemma-prefill",
                                )
        self.assertTrue(seen[0]["enable_thinking"])
        self.assertEqual(result[0], "Submitted.")
        self.assertEqual(result[4], "Private reasoning.")
        self.assertEqual(json.loads(result[1][0]["function"]["arguments"]), {"count": 5})

    def test_sync_generation_rejects_prompt_plus_output_over_context(self):
        server = self.server

        class Tokenizer:
            bos_token = None

            def apply_chat_template(self, messages, **kwargs):
                return "prompt"

            def encode(self, text, **kwargs):
                return [1, 2, 3, 4]

        class Model:
            def parameters(self):
                return []

        config = {"family": "mellum", "backend": "mlx_lm", "max_context_size": 8}
        with patch.dict(server.MODEL_REGISTRY, {"test/mellum": config}):
            with patch.object(server.manager, "get_model_bundle", return_value=(Model(), None, Tokenizer(), {})):
                with patch.object(server.manager, "prepare_prefix_cache") as prepare:
                    with self.assertRaises(server.HTTPException) as raised:
                        server._sync_execute_generation(
                            model_name="test/mellum", formatted_messages=[{"role": "user", "content": "hi"}],
                            has_image=False, tools=None, max_tokens=5, temperature=0.2, top_p=0.9,
                            session_id=None,
                        )
        self.assertEqual(raised.exception.status_code, 400)
        prepare.assert_not_called()

    def test_manager_prefix_cache_reuses_only_verified_exact_prefix(self):
        server = self.server

        class FakeArray:
            nbytes = 64

        class KVCache:
            def __init__(self):
                self.offset = 0
                self.keys = FakeArray()
                self.values = FakeArray()

            def trim(self, count):
                self.offset -= min(count, self.offset)
                return count

            def is_trimmable(self):
                return True

        class Model:
            def make_cache(self):
                return [KVCache()]

        class Tokenizer:
            name_or_path = "test-tokenizer"
            chat_template = "template-v1"

        class Processor:
            tokenizer = Tokenizer()

        config = {"family": "mellum", "backend": "mlx_lm", "prompt_cache": True, "model": "/weights"}
        manager = server.DynamicMLXModelManager({"test/mellum": config})
        manager.loaded_models["test/mellum"] = {
            "model": Model(), "weights_identity": "weights-v1",
        }
        with patch.object(server, "make_prompt_cache", side_effect=lambda *_a, **_kw: [KVCache()]):
            first = manager.prepare_prefix_cache("test/mellum", "session", [1, 2, 3], Processor(), {})
            first["cache"][0].offset = 3
            self.assertTrue(manager.save_prefix_cache(first, [1, 2, 3]))
            hit = manager.prepare_prefix_cache("test/mellum", "session", [1, 2, 3, 4], Processor(), {})
            self.assertEqual(hit["cache_status"], "hit")
            self.assertEqual(hit["prompt_suffix"], (4,))
            diverged = manager.prepare_prefix_cache("test/mellum", "session", [1, 8, 3, 4], Processor(), {})
            diverged["cache"][0].offset = 4
            self.assertTrue(manager.save_prefix_cache(diverged, [1, 8, 3, 4]))
            cancelled_id = manager.create_request()
            sibling_id = manager.create_request()
            manager.track_request_cache(cancelled_id, diverged["identity"], "session")
            manager.cancel_request(cancelled_id)
            self.assertTrue(manager.request_cancelled(cancelled_id))
            self.assertFalse(manager.request_cancelled(sibling_id))
            self.assertFalse(manager.save_prefix_cache(diverged, [1, 8, 3, 4], cancelled_id))
            manager.finish_request(cancelled_id)
            manager.finish_request(sibling_id)
        self.assertEqual(diverged["cache_status"], "miss")
        self.assertEqual(diverged["prompt_suffix"], (1, 8, 3, 4))
        self.assertEqual(manager.prefix_cache.entries, {})
        self.assertFalse(manager.request_cancelled(cancelled_id))
        self.assertEqual(manager._request_events, {})
        self.assertEqual(manager._request_cache_keys, {})

    def test_mellum_rotating_snapshot_route_reuses_strict_suffix(self):
        server = self.server

        class Array:
            def __init__(self, value):
                self.value = value
                self.shape = (value,)
                self.nbytes = 64

        class RotatingKVCache:
            __module__ = "mlx_lm.models.cache"

            def __init__(self, offset=0, max_size=4, keys=None, values=None):
                self.offset = offset
                self.max_size = max_size
                self.keys = keys or Array(offset)
                self.values = values or Array(offset)

            @property
            def state(self):
                return self.keys, self.values, self.offset, self.max_size

            @state.setter
            def state(self, state):
                self.keys, self.values, self.offset, self.max_size = state

            @classmethod
            def from_state(cls, state):
                obj = cls.__new__(cls)
                obj.state = state
                return obj

        class Model:
            def make_cache(self):
                return [RotatingKVCache()]

        class Processor:
            name_or_path = "snapshot-tokenizer"
            chat_template = "template"

        def copy_array(value):
            return Array(value.value)

        config = {"family": "mellum", "backend": "mlx_lm", "prompt_cache": True,
                  "state_snapshot_cache": True, "model": "/weights", "max_context_size": 64}
        manager = server.DynamicMLXModelManager({"test/mellum": config})
        manager.state_snapshot_cache.array_copy = copy_array
        manager.loaded_models["test/mellum"] = {"model": Model(), "weights_identity": "weights-v1"}
        processor = Processor()
        with patch.object(server, "make_prompt_cache", side_effect=lambda *_a, **_kw: [RotatingKVCache()]):
            first = manager.prepare_prefix_cache("test/mellum", "session", [1, 2, 3], processor, {})
            first["cache"][0].offset = 3
            self.assertEqual(first["cache_status"], "miss")
            self.assertTrue(manager.save_prefix_cache(first, [1, 2, 3]))
            hit = manager.prepare_prefix_cache("test/mellum", "session", [1, 2, 3, 4], processor, {})
        self.assertEqual(hit["cache_status"], "hit")
        self.assertEqual(hit["prompt_suffix"], (4,))
        self.assertEqual(hit["cache"][0].offset, 3)
        self.assertEqual(hit["cache"][0].max_size, 4)


if __name__ == "__main__":
    unittest.main()
