"""Model-free tests for the shared OpenAI/Ollama embedding path."""
import importlib.util
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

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
    mx = _module(
        "mlx.core", array=lambda value: value, clear_cache=lambda: None,
        eval=lambda *args, **kwargs: None,
    )
    _module("mlx", package=True, core=mx)
    _module("mlx_vlm", package=True, load=lambda *a, **k: None, generate=lambda **k: None)
    _module("mlx_vlm.prompt_utils", apply_chat_template=lambda *a, **k: "prompt")
    _module("mlx_vlm.utils", load_config=lambda *a, **k: {})
    _module("mlx_vlm.models", package=True)
    _module("mlx_vlm.models.cache", make_prompt_cache=lambda *a, **k: None)
    mlx_lm = _module("mlx_lm", package=True)
    _module("mlx_lm.utils", _load_tokenizer=lambda *a, **k: None)
    mlx_lm.utils = sys.modules["mlx_lm.utils"]
    mlx_lm.stream_generate = lambda **kwargs: iter([])
    _module("mlx_lm.sample_utils", make_sampler=lambda **kwargs: object())


class _Tensor:
    def __init__(self, values):
        self.values = values
        self.shape = self._shape(values)

    @classmethod
    def _shape(cls, value):
        if not isinstance(value, (list, tuple)):
            return ()
        if not value:
            return (0,)
        return (len(value),) + cls._shape(value[0])

    def tolist(self):
        return self.values


@unittest.skipUnless(
    importlib.util.find_spec("fastapi") and importlib.util.find_spec("pydantic"),
    "embedding endpoint test needs the server's FastAPI/Pydantic runtime",
)
class EmbeddingEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_mlx_stubs()
        from server import dflash_server

        cls.server = dflash_server

    def setUp(self):
        self.mx_array_patch = patch.object(self.server.mx, "array", side_effect=_Tensor)
        self.mx_eval_patch = patch.object(self.server.mx, "eval", return_value=None)
        self.gc_patch = patch.object(self.server.gc, "collect", return_value=0)
        self.mx_array_patch.start()
        self.mx_eval_patch.start()
        self.gc_patch.start()
        self.addCleanup(self.mx_array_patch.stop)
        self.addCleanup(self.mx_eval_patch.stop)
        self.addCleanup(self.gc_patch.stop)

    def _model_and_processor(self, token_ids, mask, vectors):
        class Tokenizer:
            model_max_length = 8192

            def __init__(self):
                self.kwargs = None

            def __call__(self, inputs, **kwargs):
                self.kwargs = kwargs
                return {"input_ids": token_ids, "attention_mask": mask}

        class Model:
            config = SimpleNamespace(max_position_embeddings=8192)

            def __init__(self):
                self.received_mask = None
                self.calls = 0

            def __call__(self, input_ids, attention_mask=None):
                self.calls += 1
                self.received_mask = attention_mask.tolist()
                hidden = _Tensor([[[99.0, 99.0]] for _ in vectors])
                return SimpleNamespace(text_embeds=_Tensor(vectors), last_hidden_state=hidden)

        tokenizer = Tokenizer()
        model = Model()
        return model, SimpleNamespace(tokenizer=tokenizer), tokenizer

    def test_openai_and_ollama_share_masked_normalized_model_output(self):
        server = self.server
        token_ids = [[1, 2, 0], [3, 0, 0]]
        mask = [[1, 1, 0], [1, 0, 0]]
        vectors = [[0.6, 0.8], [0.0, 1.0]]
        model, processor, tokenizer = self._model_and_processor(token_ids, mask, vectors)
        registry = {"test/jina": {"family": "embedding", "max_context_size": 131072}}

        with patch.dict(server.MODEL_REGISTRY, registry), \
             patch.object(server.manager, "get_model_bundle", return_value=(model, None, processor, {})), \
             patch.object(server.stats_tracker, "record"):
            openai_result = server._sync_create_embeddings_inner(
                server.EmbeddingRequest(model="test/jina", input=["first", "second"])
            )
            ollama_result = server._sync_create_ollama_embeddings_inner(
                server.OllamaEmbedRequest(model="test/jina", input=["first", "second"]), False
            )

        self.assertEqual(openai_result["data"][0]["embedding"], vectors[0])
        self.assertEqual(openai_result["data"][1]["embedding"], vectors[1])
        self.assertEqual(openai_result["usage"]["prompt_tokens"], 3)
        self.assertEqual(ollama_result["embeddings"], vectors)
        self.assertEqual(ollama_result["prompt_eval_count"], 3)
        self.assertEqual(model.received_mask, mask)
        self.assertEqual(tokenizer.kwargs, {
            "padding": True, "truncation": False, "return_tensors": "np"
        })
        self.assertEqual(model.calls, 2)

    def test_effective_token_limit_rejects_without_truncating(self):
        server = self.server
        long_ids = [1] * 8193
        model, processor, tokenizer = self._model_and_processor(
            [long_ids], [[1] * len(long_ids)], [[0.0, 1.0]]
        )
        with self.assertRaises(server.HTTPException) as raised:
            server._compute_embeddings(
                model, processor, {}, {"max_context_size": 131072}, ["too long"]
            )
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("8192-token model limit", raised.exception.detail)
        self.assertEqual(tokenizer.kwargs["truncation"], False)
        self.assertEqual(model.calls, 0)

    def test_generic_embed_method_remains_supported(self):
        server = self.server

        class Tokenizer:
            model_max_length = 128

            def __call__(self, inputs, **kwargs):
                return {"input_ids": [[1, 2]], "attention_mask": [[1, 1]]}

        class Model:
            def embed(self, input_ids):
                return _Tensor([[0.25, 0.75]])

        _, _, _, vectors, tokens, limit = server._compute_embeddings(
            Model(), SimpleNamespace(tokenizer=Tokenizer()), {}, {"max_context_size": 256}, ["x"]
        )
        self.assertEqual(vectors, [[0.25, 0.75]])
        self.assertEqual(tokens, 2)
        self.assertEqual(limit, 128)

    def test_hidden_state_fallback_mean_pool_excludes_padding(self):
        server = self.server

        class Tokenizer:
            model_max_length = 128

            def __call__(self, inputs, **kwargs):
                return {
                    "input_ids": [[1, 2, 0], [3, 0, 0]],
                    "attention_mask": [[1, 1, 0], [1, 0, 0]],
                }

        class Model:
            def __call__(self, input_ids, attention_mask=None):
                self.mask = attention_mask.tolist()
                return SimpleNamespace(last_hidden_state=np.array([
                    [[2.0, 0.0], [4.0, 0.0], [100.0, 100.0]],
                    [[2.0, 0.0], [100.0, 100.0], [100.0, 100.0]],
                ]))

        with patch.object(server.mx, "array", side_effect=np.array), \
             patch.object(server.mx, "expand_dims", side_effect=np.expand_dims, create=True), \
             patch.object(server.mx, "broadcast_to", side_effect=np.broadcast_to, create=True), \
             patch.object(server.mx, "sum", side_effect=np.sum, create=True), \
             patch.object(server.mx, "maximum", side_effect=np.maximum, create=True), \
             patch.object(server.mx, "float32", np.float32, create=True):
            model = Model()
            _, _, _, vectors, _, _ = server._compute_embeddings(
                model, SimpleNamespace(tokenizer=Tokenizer()), {},
                {"max_context_size": 128}, ["first", "second"],
            )

        self.assertEqual(model.mask, [[1, 1, 0], [1, 0, 0]])
        self.assertEqual(vectors, [[3.0, 0.0], [2.0, 0.0]])

    def test_cleanup_defaults_to_historical_behavior(self):
        server = self.server
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(server.gc, "collect") as collect, \
             patch.object(server.mx, "clear_cache") as clear_cache:
            server._embedding_cleanup()
        collect.assert_called_once_with()
        clear_cache.assert_called_once_with()

    def test_cleanup_can_be_disabled_for_controlled_benchmark(self):
        server = self.server
        with patch.dict(os.environ, {
            "GOBOT_EMBEDDING_GC_COLLECT": "0",
            "GOBOT_EMBEDDING_CLEAR_METAL_CACHE": "0",
        }), patch.object(server.gc, "collect") as collect, \
             patch.object(server.mx, "clear_cache") as clear_cache:
            server._embedding_cleanup()
        collect.assert_not_called()
        clear_cache.assert_not_called()

