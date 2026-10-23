import io
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from scripts import benchmark_server


class FakeResponse:
    def __init__(self, body, status=200, headers=None):
        self.body = json.dumps(body).encode("utf-8") if isinstance(body, dict) else body
        self.status = status
        self.headers = headers or {"Content-Type": "application/json"}

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def getcode(self):
        return self.status

    def read(self):
        return self.body


def response_for_request(request):
    body = json.loads(request.data.decode("utf-8"))
    return FakeResponse({
        "id": "resp-1",
        "choices": [{"message": {"role": "assistant", "content": "benchmark ready."}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2},
        "prompt_cache": {"cache_status": "miss", "cached_tokens": 0},
        "timings": {"prompt_ms": 1.25},
        "speculation": {"rounds": 1, "drafted": 4, "accepted": 2},
    })


class BenchmarkServerTests(unittest.TestCase):
    def test_payload_has_reproducible_parameters_and_matching_legacy_identity(self):
        session_id = "session-test"
        record = benchmark_server.request_once(
            endpoint="http://localhost/v1/chat/completions",
            model="test-model",
            label="unit",
            scenario="short",
            iteration=1,
            session_id=session_id,
            messages=benchmark_server._short_messages(),
            timeout=3,
            draft_block_size=4,
            thinking=True,
            expected_content="benchmark ready.",
            opener=lambda _request, timeout: response_for_request(_request),
            memory_sampler=lambda _pid: None,
        )
        payload = record["request"]
        self.assertEqual(payload["session_id"], session_id)
        self.assertEqual(payload["user"], session_id)
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["max_tokens"], 128)
        self.assertIs(payload["thinking"], True)
        self.assertIs(payload["stream"], False)
        self.assertEqual(payload["draft_block_size"], 4)
        self.assertEqual(record["usage"]["completion_tokens"], 2)
        self.assertEqual(record["cache_metadata"]["prompt_cache"]["cache_status"], "miss")
        self.assertEqual(record["speculation_metadata"]["speculation"]["rounds"], 1)
        self.assertEqual(record["server_timings_raw"]["timings"]["prompt_ms"], 1.25)
        self.assertIn('"completion_tokens": 2', record["raw_response"])
        self.assertTrue(record["expected_content_exact_match"])
        self.assertFalse(record["generated_tool_calls"])
        self.assertIsNone(record["reasoning_chars"])

    def test_short_mode_writes_incremental_records_then_summary(self):
        calls = []

        def opener(request, timeout):
            calls.append((request, timeout))
            return response_for_request(request)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "run.jsonl"
            status = io.StringIO()
            summary = benchmark_server.run_benchmark(
                endpoint="http://localhost/v1/chat/completions",
                model="test-model",
                label="probe",
                output=output,
                mode="short",
                repeats=2,
                timeout=5,
                opener=opener,
                memory_sampler=lambda _pid: None,
                status_stream=status,
            )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(calls), 3)  # distinct warmup plus two independent short sessions
        self.assertEqual([row["scenario"] for row in rows[:-1]], ["warmup", "short", "short"])
        self.assertEqual(rows[-1]["record_type"], "summary")
        self.assertEqual(summary["scenarios"]["short"]["requests"], 2)
        self.assertEqual(len({row["session_id"] for row in rows[:-1]}), 3)
        self.assertIn("median wall=", status.getvalue())
        self.assertNotIn("TTFT", status.getvalue())

    def test_core_mode_runs_short_long_decode_without_cache_triplets(self):
        payloads = []

        def opener(request, timeout):
            payloads.append(json.loads(request.data.decode("utf-8")))
            return response_for_request(request)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "core.jsonl"
            summary = benchmark_server.run_benchmark(
                endpoint="http://localhost/v1/chat/completions",
                model="test-model",
                label="core",
                output=output,
                mode="core",
                repeats=1,
                timeout=5,
                opener=opener,
                memory_sampler=lambda _pid: None,
                status_stream=io.StringIO(),
            )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual([row["scenario"] for row in rows[:-1]], ["warmup", "short", "long", "decode"])
        self.assertEqual(len(payloads), 4)
        self.assertEqual(set(summary["scenarios"]), {"warmup", "short", "long", "decode"})
        self.assertFalse(any(row["scenario"].startswith("cache_") for row in rows[:-1]))

    def test_cache_case_reuses_session_and_appends_returned_assistant(self):
        sent = []

        def opener(request, timeout):
            payload = json.loads(request.data.decode("utf-8"))
            sent.append(payload)
            return response_for_request(request)

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "cache.jsonl"
            benchmark_server.run_benchmark(
                endpoint="http://localhost/v1/chat/completions",
                model="test-model",
                label="cache",
                output=output,
                mode="cache",
                repeats=3,
                timeout=5,
                opener=opener,
                memory_sampler=lambda _pid: None,
                status_stream=io.StringIO(),
            )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

        self.assertEqual(len(sent), 10)
        self.assertEqual([row["scenario"] for row in rows[:-1]], [
            "warmup", "cache_initial", "cache_append", "cache_control",
            "cache_initial", "cache_append", "cache_control",
            "cache_initial", "cache_append", "cache_control",
        ])
        self.assertEqual(sent[0]["messages"], benchmark_server._short_messages())
        for initial_index, append_index, control_index in ((1, 2, 3), (4, 5, 6), (7, 8, 9)):
            self.assertEqual(sent[initial_index]["session_id"], sent[append_index]["session_id"])
            self.assertNotEqual(sent[append_index]["session_id"], sent[control_index]["session_id"])
            self.assertEqual(sent[append_index]["messages"], sent[control_index]["messages"])
            self.assertEqual(sent[append_index]["messages"][-2], {
                "role": "assistant", "content": "benchmark ready."
            })
            self.assertEqual(sent[append_index]["messages"][-1]["role"], "user")

    def test_transport_error_is_recorded_and_stops_before_next_request(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "failed.jsonl"
            with self.assertRaises(benchmark_server.BenchmarkRequestError):
                benchmark_server.run_benchmark(
                    endpoint="http://localhost/v1/chat/completions",
                    model="test-model",
                    label="failure",
                    output=output,
                    mode="short",
                    repeats=3,
                    opener=lambda *_args, **_kwargs: (_ for _ in ()).throw(TimeoutError("timed out")),
                    memory_sampler=lambda _pid: None,
                    status_stream=io.StringIO(),
                )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["scenario"], "warmup")
        self.assertEqual(rows[0]["stop_reason"], "transport_error")
        self.assertEqual(rows[1]["errors"], 1)

    def test_http_500_response_is_recorded_then_stops(self):
        def fail_with_500(request, timeout):
            raise urllib.error.HTTPError(
                request.full_url, 500, "server error", {"Content-Type": "application/json"},
                io.BytesIO(b'{"error":"overloaded"}'),
            )

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "server-error.jsonl"
            with self.assertRaises(benchmark_server.BenchmarkRequestError):
                benchmark_server.run_benchmark(
                    endpoint="http://localhost/v1/chat/completions",
                    model="test-model",
                    label="failure",
                    output=output,
                    mode="short",
                    opener=fail_with_500,
                    memory_sampler=lambda _pid: None,
                    status_stream=io.StringIO(),
                )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["http_status"], 500)
        self.assertEqual(rows[0]["stop_reason"], "server_error")
        self.assertEqual(rows[1]["errors"], 1)

    def test_decode_case_uses_long_output_task_and_token_cap(self):
        payloads = []

        def opener(request, timeout):
            payloads.append(json.loads(request.data.decode("utf-8")))
            return response_for_request(request)

        with tempfile.TemporaryDirectory() as temporary:
            benchmark_server.run_benchmark(
                endpoint="http://localhost/v1/chat/completions",
                model="test-model",
                label="decode",
                output=Path(temporary) / "decode.jsonl",
                mode="decode",
                repeats=1,
                opener=opener,
                memory_sampler=lambda _pid: None,
                status_stream=io.StringIO(),
            )

        self.assertEqual(len(payloads), 2)  # short warmup plus decode
        self.assertEqual(payloads[1]["max_tokens"], 128)
        self.assertFalse(payloads[1]["thinking"])
        self.assertIn("thread-safe LRU cache", payloads[1]["messages"][0]["content"])

    def test_thinking_option_is_carried_as_boolean(self):
        payload = benchmark_server._request_payload(
            "model", "session", "request", benchmark_server._short_messages(), None,
            thinking=True,
        )
        self.assertIs(payload["thinking"], True)

    def test_soft_output_expectation_and_protocol_fields_do_not_stop_benchmark(self):
        raw = json.dumps({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "<think>internal text</think>READY",
                    "reasoning_content": "internal text",
                    "tool_calls": [{"id": "call-1"}],
                },
                "finish_reason": "stop",
            }],
            "usage": {"completion_tokens": 12},
        }).encode("utf-8")
        record = benchmark_server.request_once(
            endpoint="http://localhost/v1/chat/completions",
            model="test-model",
            label="quality",
            scenario="long",
            iteration=1,
            session_id="s",
            messages=benchmark_server._long_messages(),
            timeout=2,
            expected_content="READY",
            opener=lambda *_args, **_kwargs: FakeResponse(raw),
            memory_sampler=lambda _pid: None,
        )
        self.assertIsNone(record["stop_reason"])
        self.assertFalse(record["expected_content_exact_match"])
        self.assertTrue(record["generated_tool_calls"])
        self.assertEqual(record["generated_tool_call_count"], 1)
        self.assertEqual(record["reasoning_chars"], len("internal text"))
        self.assertIn("<think>", record["raw_response"])

    def test_malformed_or_missing_assistant_response_stops_after_record(self):
        responses = (b"not json", b'{"choices":[]}', b'{"choices":[{"message":{"role":"user","content":"wrong role"}}]}')
        for index, raw in enumerate(responses):
            with self.subTest(index=index), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / "invalid.jsonl"
                with self.assertRaises(benchmark_server.BenchmarkRequestError):
                    benchmark_server.run_benchmark(
                        endpoint="http://localhost/v1/chat/completions",
                        model="test-model",
                        label="invalid",
                        output=output,
                        mode="short",
                        opener=lambda *_args, **_kwargs: FakeResponse(raw),
                        memory_sampler=lambda _pid: None,
                        status_stream=io.StringIO(),
                    )
                row = json.loads(output.read_text(encoding="utf-8").splitlines()[0])
                self.assertEqual(row["stop_reason"], "invalid_response")

    def test_summary_excludes_failed_records_from_medians_and_counts_errors(self):
        summary = benchmark_server._summary([
            {"scenario": "short", "http_status": 200, "stop_reason": None, "wall_ms": 100, "completion_tokens": 12},
            {"scenario": "short", "http_status": 500, "stop_reason": "server_error", "wall_ms": 10000, "completion_tokens": 90},
        ])
        self.assertEqual(summary["errors"], 1)
        self.assertEqual(summary["scenarios"]["short"]["successful_requests"], 1)
        self.assertEqual(summary["scenarios"]["short"]["errors"], 1)
        self.assertEqual(summary["scenarios"]["short"]["wall_ms_median"], 100)
        self.assertEqual(summary["scenarios"]["short"]["completion_tokens_median"], 12)

    def test_existing_output_is_not_overwritten_and_invalid_block_size_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "existing.jsonl"
            output.write_text("preserve\n", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                benchmark_server.run_benchmark(
                    endpoint="http://localhost/v1/chat/completions",
                    model="test-model",
                    label="x",
                    output=output,
                    mode="short",
                    opener=lambda *_args, **_kwargs: response_for_request(_args[0]),
                    memory_sampler=lambda _pid: None,
                    status_stream=io.StringIO(),
                )
            self.assertEqual(output.read_text(encoding="utf-8"), "preserve\n")

        with self.assertRaises(ValueError):
            benchmark_server._request_payload("m", "s", "r", [], 9)

    def test_long_source_prompt_is_approximately_two_thousand_tokens(self):
        estimate = benchmark_server.approximate_tokens(
            benchmark_server._long_messages()[0]["content"]
        )
        self.assertGreaterEqual(estimate, 1800)
        self.assertLessEqual(estimate, 2200)


if __name__ == "__main__":
    unittest.main()
