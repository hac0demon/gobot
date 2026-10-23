import io
import json
import math
import tempfile
import unittest
import urllib.error
from pathlib import Path

from scripts import benchmark_embeddings


class FakeResponse:
    def __init__(self, body, status=200):
        self.body = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body
        self.status = status
        self.headers = {"Content-Type": "application/json"}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def getcode(self):
        return self.status

    def read(self):
        return self.body


def _embedding_for(text):
    if text == benchmark_embeddings._inputs()["short"]:
        return [1.0, 0.0, 0.0]
    if text == benchmark_embeddings._inputs()["medium"]:
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]


class BenchmarkEmbeddingsTests(unittest.TestCase):
    def test_default_model_and_fixture_size_are_bounded(self):
        fixtures = benchmark_embeddings._inputs()
        self.assertEqual(benchmark_embeddings.DEFAULT_MODEL, "unclemusclez/jina-embeddings-v2-base-code")
        self.assertGreater(len(fixtures["medium"].encode("utf-8")), 1800)
        self.assertLessEqual(len(fixtures["medium"].encode("utf-8")), benchmark_embeddings.MAX_MEDIUM_BYTES)

    def test_batch_response_is_sorted_by_index_and_metrics_validate_finite_vector(self):
        raw = json.dumps({
            "data": [
                {"index": 1, "embedding": [0.0, 1, 0]},
                {"index": 0, "embedding": [1, 0.0, 0]},
            ],
            "usage": {"prompt_tokens": 6},
        }).encode("utf-8")
        record = benchmark_embeddings.request_once(
            endpoint="http://127.0.0.1:11434/v1/embeddings",
            model="test-model", label="unit", scenario="batch", iteration=1,
            inputs=["first", "second"], input_kinds=["short", "medium"], timeout=2,
            expected_dimensions=3,
            opener=lambda *_args, **_kwargs: FakeResponse(raw),
            memory_sampler=lambda _pid: {"server_rss_bytes": 123}, server_pid=10,
        )
        self.assertIsNone(record["stop_reason"])
        self.assertEqual([item["vector"] for item in record["vectors"]], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
        self.assertEqual(record["vectors"][0]["dimensions"], 3)
        self.assertEqual(record["vectors"][0]["norm"], 1.0)
        self.assertEqual(record["usage"]["prompt_tokens"], 6)
        self.assertEqual(record["memory_before"]["server_rss_bytes"], 123)
        self.assertIn('"data"', record["raw_response"])

    def test_full_run_records_batch_order_and_padding_invariance(self):
        requests = []

        def opener(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            requests.append(payload)
            inputs = payload["input"]
            if isinstance(inputs, str):
                inputs = [inputs]
            vectors = [_embedding_for(text) for text in inputs]
            return FakeResponse({
                "data": [{"index": index, "embedding": vector} for index, vector in enumerate(vectors)],
                "usage": {"prompt_tokens": len(inputs) * 10, "total_tokens": len(inputs) * 10},
            })

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "embeddings.jsonl"
            summary = benchmark_embeddings.run_benchmark(
                endpoint="http://127.0.0.1:11434/v1/embeddings",
                model="test-model", label="fixture", output=output,
                repeats=1, batch_repeats=1, expected_dimensions=3, opener=opener,
                memory_sampler=lambda _pid: None, status_stream=io.StringIO(),
            )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual([row["scenario"] for row in rows[:-1]], [
            "warmup", "short_single", "medium_single", "batch8_equal", "batch8_mixed", "batch32_short",
        ])
        self.assertEqual([len(request["input"]) if isinstance(request["input"], list) else 1 for request in requests],
                         [1, 1, 1, 8, 8, 32])
        mixed_request = requests[4]["input"]
        expected = benchmark_embeddings._inputs()
        kinds = ["short", "medium", "short", "medium", "medium", "short", "medium", "short"]
        self.assertEqual(mixed_request, [expected[kind] for kind in kinds])
        comparisons = summary["comparisons"]
        self.assertEqual(len(comparisons), 48)
        self.assertTrue(all(item["invariance_match"] for item in comparisons))
        self.assertTrue(all(math.isclose(item["cosine_similarity"], 1.0) for item in comparisons))
        self.assertEqual(summary["scenarios"]["batch32_short"]["requests"], 1)

    def test_nonfinite_vector_is_rejected(self):
        vectors, error = benchmark_embeddings._extract_vectors({"data": [{"embedding": [1.0, float("nan")]}]})
        self.assertEqual(vectors, [])
        self.assertIn("non-finite", error)

    def test_response_missing_one_batch_vector_is_invalid(self):
        record = benchmark_embeddings.request_once(
            endpoint="http://127.0.0.1:11434/v1/embeddings",
            model="test-model", label="unit", scenario="batch", iteration=1,
            inputs=["first", "second"], input_kinds=["short", "short"], timeout=2,
            expected_dimensions=3,
            opener=lambda *_args, **_kwargs: FakeResponse({
                "data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}],
            }),
            memory_sampler=lambda _pid: None,
        )
        self.assertEqual(record["stop_reason"], "invalid_response")
        self.assertIn("does not match input count", record["vector_error"])

    def test_response_with_unexpected_embedding_width_is_invalid(self):
        vectors, error = benchmark_embeddings._extract_vectors({
            "data": [{"index": 0, "embedding": [1.0, 0.0, 0.0]}],
        }, expected_count=1, expected_dimensions=768)
        self.assertEqual(vectors, [])
        self.assertIn("expected 768", error)

    def test_zero_norm_vector_is_rejected(self):
        vectors, error = benchmark_embeddings._extract_vectors({
            "data": [{"index": 0, "embedding": [0.0, 0.0, 0.0]}],
        }, expected_count=1, expected_dimensions=3)
        self.assertEqual(vectors, [])
        self.assertIn("zero norm", error)

    def test_comparison_reports_fp16_tolerance_and_raw_differences(self):
        records = [
            {"scenario": "short_single", "iteration": 1, "input_kinds": ["short"], "vectors": [
                {"vector": [1.0, 0.0, 0.0]},
            ]},
            {"scenario": "batch8_equal", "iteration": 1, "input_kinds": ["short"], "vectors": [
                {"vector": [0.9998, 0.0005, 0.0]},
            ]},
        ]
        comparison = benchmark_embeddings._comparisons(records)[0]
        self.assertTrue(comparison["invariance_match"])
        self.assertEqual(comparison["max_abs_distance"], 0.0005)
        self.assertEqual(comparison["invariance_tolerance"]["cosine_min"], 0.99999)
        self.assertEqual(comparison["invariance_tolerance"]["max_abs_distance_max"], 1e-3)

    def test_http_error_is_recorded_then_stops(self):
        def fail_with_500(request, timeout):
            raise urllib.error.HTTPError(
                request.full_url, 500, "server error", {"Content-Type": "application/json"},
                io.BytesIO(b'{"error":"overloaded"}'),
            )

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "failed.jsonl"
            with self.assertRaises(benchmark_embeddings.EmbeddingBenchmarkError):
                benchmark_embeddings.run_benchmark(
                    output=output, repeats=1, batch_repeats=1, opener=fail_with_500,
                    memory_sampler=lambda _pid: None, status_stream=io.StringIO(),
                )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows[0]["scenario"], "warmup")
        self.assertEqual(rows[0]["http_status"], 500)
        self.assertEqual(rows[0]["stop_reason"], "http_error")
        self.assertTrue(rows[-1]["stopped_early"])


if __name__ == "__main__":
    unittest.main()
