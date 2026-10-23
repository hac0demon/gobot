"""Endpoint orchestration tests with MLX imports stubbed (no model/runtime load)."""
import asyncio
import importlib.util
import json
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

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

    def test_openai_valid_request_reaches_generation_and_returns_correlation_id(self):
        request = SimpleNamespace(
            model="broadcom/mellum-2.1",
            messages=[{"role": "assistant", "content": "prior", "reasoning_content": "thinking",
                       "tool_calls": [{"id": "call-7", "type": "function",
                                       "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}}]},
                      {"role": "tool", "tool_call_id": "call-7", "name": "lookup", "content": "done"}],
            tools=[], max_tokens=20, temperature=0.2, top_p=0.9, p=None, top_k=None,
            user=None, session_id="session-1", request_id="req-1", thinking={"type": "enabled"},
            stream=False, dflash_block_size=None, dflash_reasoning_effort=None,
        )
        execute = AsyncMock(return_value=("answer", [], 3, 4, "separate thought", "stop"))
        with patch.object(self.server, "_execute_generation", execute):
            result = asyncio.run(self.server.chat_completions(request))
        self.assertEqual(result["request_id"], "req-1")
        self.assertEqual(result["choices"][0]["message"]["reasoning_content"], "separate thought")
        kwargs = execute.await_args.kwargs
        self.assertEqual(kwargs["session_id"], "session-1")
        self.assertEqual(kwargs["request_id"], "req-1")
        self.assertEqual(kwargs["thinking"], {"type": "enabled"})
        messages = kwargs["formatted_messages"]
        self.assertEqual(messages[0]["tool_calls"][0]["id"], "call-7")
        self.assertEqual(messages[0]["reasoning_content"], "thinking")
        self.assertEqual(messages[1]["tool_call_id"], "call-7")

    def test_openai_invalid_content_returns_400_before_generation(self):
        request = SimpleNamespace(model="broadcom/mellum-2.1", stream=False,
                                  messages=[{"role": "user", "content": 9}])
        execute = AsyncMock()
        with patch.object(self.server, "_execute_generation", execute):
            with self.assertRaises(self.server.HTTPException) as raised:
                asyncio.run(self.server.chat_completions(request))
        self.assertEqual(raised.exception.status_code, 400)
        execute.assert_not_awaited()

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
            with patch.object(server.manager, "get_model_bundle", return_value=(Model(), None, Tokenizer(), {})):
                with patch.object(server.manager, "get_or_create_cache", return_value=None):
                    with patch.object(server.stats_tracker, "record"):
                        common = dict(model_name="test/mellum", formatted_messages=[{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                                      has_image=False, tools=None, max_tokens=8, temperature=0.1, top_p=1.0, session_id=None)
                        server._sync_execute_generation(**common, thinking=None, request_id="r-default")
                        server._sync_execute_generation(**common, thinking=False, request_id="r-explicit")
        self.assertEqual(seen[0]["enable_thinking"], True)
        self.assertEqual(seen[1]["enable_thinking"], False)


if __name__ == "__main__":
    unittest.main()
