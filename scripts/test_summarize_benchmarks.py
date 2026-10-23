import json
import gzip
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_benchmarks import build_report


def request_row(scenario, iteration, session, output, cached, *, exact=True, stop=None, status=200):
    cache_status = "hit" if cached else "miss"
    return {
        "record_type": "request",
        "label": "test",
        "model": "test-model",
        "scenario": scenario,
        "iteration": iteration,
        "session_id": session,
        "http_status": status,
        "stop_reason": stop,
        "wall_ms": 10 if stop is None else 999,
        "completion_tokens": 3,
        "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        "expected_content_exact_match": exact,
        "assistant_content": output,
        "generated_tool_calls": False,
        "generated_tool_call_count": 0,
        "cache_metadata": {
            "prompt_cache": {"cache_status": cache_status, "cached_tokens": 4 if cached else 0}
        },
        "server_timings_raw": {"timings": {"prompt_ms": 2.5}},
        "speculation_metadata": {"draft_block_size": 4, "stats": {"rounds": 2, "accepted": 3}},
        "request": {"messages": [{"role": "user", "content": "same"}]},
        "memory_before": {"server_rss_bytes": 100, "system_available_bytes": 200, "swap_used_bytes": 0},
        "memory_after": {"server_rss_bytes": 120, "system_available_bytes": 180, "swap_used_bytes": 0},
    }


class SummarizeBenchmarksTests(unittest.TestCase):
    def test_stats_exclude_failed_requests_and_keep_function_checks_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "sample.jsonl"
            rows = [
                request_row("short", 1, "s1", "benchmark ready.", False),
                request_row("short", 2, "s2", "wrong", False, exact=False),
                request_row("short", 3, "s3", "failed", False, stop="server_error", status=500),
                {"record_type": "summary", "requests": 3},
            ]
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

            report = build_report(root)

        run = report["runs"]["sample.jsonl"]
        short = run["scenarios"]["short"]
        self.assertEqual(short["requests"], 3)
        self.assertEqual(short["valid_http_responses"], 2)
        self.assertEqual(short["request_errors"], 1)
        self.assertEqual(short["metrics_on_valid_http_responses"]["wall_ms"]["median"], 10)
        self.assertEqual(short["functional_output"]["exact_matches"], 1)
        self.assertEqual(short["functional_output"]["mismatches"], 1)
        metrics = short["metrics_on_valid_http_responses"]
        self.assertEqual(metrics["native_timing_fields"]["timings.prompt_ms"]["median"], 2.5)
        self.assertEqual(metrics["speculation_fields"]["stats.rounds"]["median"], 2)

    def test_cache_pair_reports_identical_messages_sessions_outputs_and_hits(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            append = request_row("cache_append", 1, "target", "followup ready.", True)
            control = request_row("cache_control", 1, "control", "followup ready.", False)
            (root / "cache.jsonl").write_text("".join(json.dumps(row) + "\n" for row in (
                append, control, {"record_type": "summary", "requests": 2},
            )), encoding="utf-8")

            report = build_report(root)

        pair = report["runs"]["cache.jsonl"]["cache_append_vs_fresh_control"][0]
        self.assertTrue(pair["messages_identical"])
        self.assertTrue(pair["sessions_distinct"])
        self.assertTrue(pair["assistant_output_equal"])
        self.assertEqual(pair["append_cached_tokens"], 4)
        self.assertEqual(pair["control_cached_tokens"], 0)

    def test_warmup_is_separate_and_incomplete_files_are_marked(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            rows = [request_row("warmup", 1, "warm", "benchmark ready.", False)]
            (root / "partial.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
            report = build_report(root)

        run = report["runs"]["partial.jsonl"]
        self.assertEqual(run["collection_state"], "in_progress_or_partial")
        self.assertEqual(run["warmup"]["requests"], 1)
        self.assertEqual(run["scenarios"], {})
        self.assertEqual(run["warmup"]["memory_os_rss_before_after_bytes"]["native_highwater_bytes"], None)

    def test_known_wrong_pid_mellum_file_is_diagnostic_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "updated-mellum.jsonl").write_text(
                json.dumps({"record_type": "summary", "requests": 0}) + "\n", encoding="utf-8"
            )
            report = build_report(root)

        run = report["runs"]["updated-mellum.jsonl"]
        self.assertTrue(run["diagnostic_only"])
        self.assertIn("wrong server PID", run["diagnostic_reason"])

    def test_malformed_lines_are_reported_without_discarding_valid_rows(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            valid = request_row("short", 1, "s", "benchmark ready.", False)
            (root / "bad.jsonl").write_text(json.dumps(valid) + "\nnot-json\n", encoding="utf-8")
            report = build_report(root)

        run = report["runs"]["bad.jsonl"]
        self.assertEqual(run["malformed_lines"], 1)
        self.assertEqual(run["request_count"], 1)
        self.assertEqual(run["collection_state"], "in_progress_or_partial")

    def test_embedding_schema_reports_vector_metrics_without_chat_fields(self):
        embedding = {
            "record_type": "request",
            "label": "embeddings",
            "model": "test-embedding-model",
            "scenario": "short_single",
            "iteration": 1,
            "http_status": 200,
            "stop_reason": None,
            "wall_ms": 12.0,
            "input_count": 1,
            "expected_dimensions": 3,
            "input_kinds": ["short"],
            "request": {"model": "test-embedding-model", "input": "identical input"},
            "vectors": [{"dimensions": 3, "finite": True, "norm": 1.0,
                          "unit_norm_match": True, "vector": [1.0, 0.0, 0.0]}],
            "vector_error": None,
            "usage": {"prompt_tokens": 4, "total_tokens": 4},
            "memory_before": {"server_rss_bytes": 10},
            "memory_after": {"server_rss_bytes": 11},
        }
        batch_comparison = {
            "scenario": "batch8_equal", "iteration": 1, "index": 0,
            "input_kind": "short", "cosine_similarity": 0.999999,
            "max_abs_distance": 0.0001, "invariance_match": True,
            "invariance_tolerance": {"cosine_min": 0.99999, "max_abs_distance_max": 0.001},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run = [embedding, {**embedding, "scenario": "batch8_equal", "input_count": 1,
                               "request": {"model": "test-embedding-model", "input": ["identical input"]}},
                   {"record_type": "summary", "comparisons": [batch_comparison]}]
            (root / "baseline-embeddings.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in run), encoding="utf-8"
            )
            report = build_report(root)

        result = report["runs"]["baseline-embeddings.jsonl"]
        self.assertEqual(result["schema"], "embeddings")
        self.assertEqual(result["scenarios"]["short_single"]["vector_correctness"]["returned_vector_count"], 1)
        self.assertEqual(result["scenarios"]["short_single"]["norm"]["observed"]["median"], 1.0)
        self.assertNotIn("functional_output", result["scenarios"]["short_single"])
        self.assertEqual(result["vector_comparisons"]["within_reported_tolerance"], 1)

    def test_cross_configuration_vectors_are_paired_only_for_identical_inputs(self):
        def embedding_row(text, vector, scenario="short_single", iteration=1):
            return {
                "record_type": "request", "label": "embedding", "model": "model",
                "scenario": scenario, "iteration": iteration, "http_status": 200,
                "stop_reason": None, "input_count": 1, "input_kinds": ["short"],
                "request": {"input": text},
                "vectors": [{"vector": vector, "dimensions": len(vector), "finite": True,
                             "norm": 1.0, "unit_norm_match": True}],
            }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            base = [embedding_row("same", [1.0, 0.0]), embedding_row("different", [0.0, 1.0], "short_single", 2)]
            updated = [embedding_row("same", [1.0, 0.0]), embedding_row("different from baseline", [0.0, 1.0], "short_single", 2)]
            (root / "baseline-embeddings.jsonl.gz").write_bytes(gzip.compress(
                "".join(json.dumps(row) + "\n" for row in base).encode(), mtime=0,
            ))
            (root / "updated-embeddings.jsonl.gz").write_bytes(gzip.compress(
                "".join(json.dumps(row) + "\n" for row in updated).encode(), mtime=0,
            ))
            report = build_report(root)

        pairs = report["benchmark_manifest"]["embedding_same_input_configuration_pairs"]
        comparison = next(item for item in pairs if item["left_configuration"] == "baseline-embeddings.jsonl")
        self.assertEqual(comparison["identical_input_observations"], 1)
        self.assertEqual(comparison["exact_vector_matches"], 1)

    def test_gzip_jsonl_uses_logical_filename_and_embedding_manifest(self):
        row = {
            "record_type": "request", "label": "compressed", "model": "embedding-model",
            "scenario": "short_single", "iteration": 1, "http_status": 200,
            "stop_reason": None, "wall_ms": 9.0, "input_count": 1,
            "expected_dimensions": 2, "input_kinds": ["short"],
            "request": {"input": "same input"},
            "vectors": [{"vector": [1.0, 0.0], "dimensions": 2, "finite": True,
                          "norm": 1.0, "unit_norm_match": True}],
            "usage": {"prompt_tokens": 2, "total_tokens": 2},
        }
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            compressed_path = root / "baseline-embeddings.jsonl.gz"
            compressed_path.write_bytes(gzip.compress((json.dumps(row) + "\n").encode(), mtime=0))
            report = build_report(root)

        run = report["runs"]["baseline-embeddings.jsonl"]
        self.assertEqual(run["schema"], "embeddings")
        self.assertEqual(run["logical_filename"], "baseline-embeddings.jsonl")
        self.assertEqual(run["source_filename"], "baseline-embeddings.jsonl.gz")
        self.assertEqual(run["manifest"]["status"], "primary comparison")

    def test_plain_and_gzipped_duplicate_jsonl_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            content = json.dumps({"record_type": "summary", "requests": 0}) + "\n"
            (root / "run.jsonl").write_text(content, encoding="utf-8")
            (root / "run.jsonl.gz").write_bytes(gzip.compress(content.encode(), mtime=0))
            with self.assertRaisesRegex(ValueError, "both plain and compressed"):
                build_report(root)


if __name__ == "__main__":
    unittest.main()
