import json
from pathlib import Path
import sys
import unittest
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_local


class FakeResponse:
    def __init__(self, payload, status=200, headers=None):
        self.status = status
        self.headers = headers or {}
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def getcode(self):
        return self.status

    def read(self):
        return self.payload


class LocalEvaluationTests(unittest.TestCase):
    def test_fixture_and_cold_warm_different_prefix_sessions(self):
        tasks = eval_local.load_tasks(Path(__file__).resolve().parents[1] / "testdata" / "eval_tasks.json")
        variants = list(eval_local.variant_requests(tasks[0], warm_repeats=2))
        self.assertEqual([item[0] for item in variants], ["cold", "warm", "warm", "append_turn", "different_prefix"])
        self.assertEqual(len({item[1] for item in variants}), 1)
        self.assertEqual(variants[0][3], variants[1][3])
        self.assertNotEqual(variants[0][3], variants[4][3])

    def test_records_requests_usage_cache_ids_and_tool_calls_without_execution(self):
        calls = []

        def opener(request, timeout):
            calls.append((request, timeout))
            return FakeResponse({
                "id": "response-1",
                "choices": [{"message": {"content": "", "reasoning_content": "Checking the label.", "tool_calls": [{
                    "id": "call-1", "type": "function",
                    "function": {"name": "record_label", "arguments": "{\"label\":\"alpha\"}"},
                }]}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 13, "completion_tokens": 4, "cached_tokens": 8},
                "cache_stats": {"hit": True},
            }, headers={"X-Request-ID": "server-request", "X-Cache-Hit": "true"})

        tasks = eval_local.load_tasks(Path(__file__).resolve().parents[1] / "testdata" / "eval_tasks.json")
        task = tasks[1]
        records = eval_local.evaluate([task], "http://127.0.0.1:1/v1/chat/completions", "local-test", "openai", 1, 1, opener=opener)
        self.assertEqual(len(records), 4)
        self.assertEqual(len(calls), 4)
        self.assertTrue(all(request.get_method() == "POST" for request, _ in calls))
        self.assertTrue(all(record["final_outcome"] == "tool_calls_returned" for record in records))
        self.assertTrue(all(record["tool_call_count"] == 1 for record in records))
        payloads = [json.loads(request.data.decode("utf-8")) for request, _ in calls]
        self.assertTrue(all(payload["session_id"] == payloads[0]["session_id"] for payload in payloads))
        self.assertEqual([payload["request_id"] for payload in payloads], [record["request_id"] for record in records])
        self.assertEqual(len({payload["request_id"] for payload in payloads}), len(payloads))
        self.assertEqual(payloads[0]["messages"], payloads[1]["messages"])
        append_messages = payloads[2]["messages"]
        self.assertEqual(append_messages[-3]["role"], "assistant")
        self.assertEqual(append_messages[-3]["reasoning_content"], "Checking the label.")
        self.assertEqual(append_messages[-3]["tool_calls"][0]["id"], "call-1")
        self.assertEqual(append_messages[-2]["role"], "tool")
        self.assertIn("no tool was executed", append_messages[-2]["content"])
        self.assertIn("different-prefix", payloads[3]["messages"][0]["content"])
        self.assertEqual(records[0]["response_id"], "response-1")
        self.assertEqual(records[0]["usage"]["prompt_tokens"], 13)
        self.assertIn("cache_stats", records[0]["cache_metadata"])
        self.assertEqual(records[0]["cache_metadata"]["response_headers"]["x-cache-hit"], "true")
        self.assertEqual(records[0]["response_request_id"], "server-request")
        self.assertIn('"tool_calls"', records[0]["raw_response"])
        self.assertEqual(records[0]["request"]["messages"][-1]["content"], "Record the label alpha.")
        summary = eval_local.summarize(records)
        self.assertEqual(summary["request_count"], 4)
        self.assertEqual(summary["tool_call_count"], 4)
        self.assertEqual(summary["final_outcomes"], {"tool_calls_returned": 4})

    def test_qwen_malformed_call_is_counted_and_context_overflow_is_classified(self):
        malformed = "<tool_call><function=lookup><parameter=query>oops"

        def qwen_opener(_request, timeout):
            return FakeResponse({"choices": [{"message": {"content": malformed}, "finish_reason": "stop"}]})

        task = {"id": "bad-qwen", "messages": [{"role": "user", "content": "x"}]}
        qwen = eval_local.request_once("http://local", "qwen-test", "qwen", task, "cold", "s1", 0, task["messages"], 1, opener=qwen_opener)
        self.assertEqual(qwen["malformed_tool_call_count"], 1)
        self.assertEqual(qwen["final_outcome"], "malformed_tool_call")

        # HTTPError bodies remain available and are recorded without retries.
        def overflow_with_body(request, timeout):
            error = HTTPError(request.full_url, 400, "Bad Request", {}, None)
            error.read = lambda: b'{"error":"maximum context length exceeded"}'
            raise error

        overflow = eval_local.request_once("http://local", "local-test", "openai", task, "cold", "s2", 0, task["messages"], 1, opener=overflow_with_body)
        self.assertTrue(overflow["context_overflow"])
        self.assertEqual(overflow["final_outcome"], "context_overflow")
        for detail in ("tokens remaining", "leaving no room", "exceeding the context"):
            with self.subTest(context_error=detail):
                self.assertTrue(eval_local._is_context_overflow(400, f"request failed: {detail}"))

    def test_prompt_cache_length_expectation_and_structured_call_validation(self):
        task = {
            "id": "validated-call",
            "messages": [{"role": "user", "content": "call the tool"}],
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        }

        def response(payload):
            return lambda _request, timeout=None: FakeResponse(payload)

        valid = eval_local.request_once("http://local", "m", "openai", task, "cold", "s", 0, task["messages"], 1, opener=response({
            "choices": [{"message": {"tool_calls": [{
                "id": "call-1", "type": "function",
                "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"},
            }]}, "finish_reason": "tool_calls"}],
            "prompt_cache": {"hit_tokens": 12},
        }))
        self.assertEqual(valid["final_outcome"], "tool_calls_returned")
        self.assertEqual(valid["cache_metadata"]["prompt_cache"]["hit_tokens"], 12)

        malformed_calls = [
            {"id": "", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
            {"id": "call-2", "type": "function", "function": {"name": "undeclared", "arguments": "{}"}},
            {"id": "call-3", "type": "function", "function": {"name": "lookup", "arguments": "[]"}},
            {"id": "call-4", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\":1,\"q\":2}"}},
        ]
        for call in malformed_calls:
            malformed = eval_local.request_once("http://local", "m", "openai", task, "cold", "s", 0, task["messages"], 1, opener=response({
                "choices": [{"message": {"tool_calls": [call]}, "finish_reason": "tool_calls"}],
            }))
            self.assertEqual(malformed["malformed_structured_tool_call_count"], 1)
            self.assertEqual(malformed["tool_call_count"], 0)
            self.assertEqual(malformed["final_outcome"], "malformed_tool_call")

        truncated = eval_local.request_once("http://local", "m", "openai", task, "cold", "s", 0, task["messages"], 1, opener=response({
            "choices": [{"message": {"content": "partial"}, "finish_reason": "length"}],
        }))
        self.assertEqual(truncated["final_outcome"], "truncated")

        expectation_task = dict(task, expected_substring="expected")
        mismatch = eval_local.request_once("http://local", "m", "openai", expectation_task, "cold", "s", 0, task["messages"], 1, opener=response({
            "choices": [{"message": {"content": "other answer"}, "finish_reason": "stop"}],
        }))
        self.assertFalse(mismatch["expected_substring_match"])
        self.assertEqual(mismatch["final_outcome"], "expectation_failed")

    def test_structured_calls_are_authoritative_and_ids_must_be_unique(self):
        task = {
            "id": "one-call",
            "messages": [{"role": "user", "content": "lookup"}],
            "tools": [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
        }

        def response(message):
            return lambda _request, timeout=None: FakeResponse({
                "choices": [{"message": message, "finish_reason": "tool_calls"}]
            })

        textual = "<tool_call>\n<function=lookup>\n<parameter=q>\nhello\n</parameter>\n</function>\n</tool_call>"
        structured = {"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{\"q\":\"hello\"}"}}
        both = eval_local.request_once("http://local", "m", "qwen", task, "cold", "s", 0, task["messages"], 1, opener=response({
            "content": textual, "tool_calls": [structured],
        }))
        self.assertEqual(both["tool_call_count"], 1)
        self.assertEqual(both["parsed_text_tool_call_count"], 0)
        self.assertEqual(both["final_outcome"], "tool_calls_returned")

        duplicate_id = dict(structured)
        duplicate_id2 = dict(structured)
        duplicate_id2["function"] = dict(structured["function"])
        repeated = eval_local.request_once("http://local", "m", "openai", task, "cold", "s", 0, task["messages"], 1, opener=response({
            "tool_calls": [duplicate_id, duplicate_id2],
        }))
        self.assertEqual(repeated["malformed_structured_tool_call_count"], 2)
        self.assertEqual(repeated["tool_call_count"], 0)

        invalid_shape = eval_local.request_once("http://local", "m", "openai", task, "cold", "s", 0, task["messages"], 1, opener=response({
            "tool_calls": "not-an-array",
        }))
        self.assertEqual(invalid_shape["malformed_tool_call_count"], 1)
        self.assertEqual(invalid_shape["final_outcome"], "malformed_tool_call")

    def test_context_mentions_in_success_are_not_overflow_and_append_expectation_is_separate(self):
        task = {
            "id": "context-explanation",
            "messages": [{"role": "user", "content": "explain context"}],
            "expected_substring": "first answer",
        }

        def response(payload):
            return lambda _request, timeout=None: FakeResponse(payload)

        success_payload = {"choices": [{"message": {"content": "A context window is a token limit."}, "finish_reason": "stop"}]}
        normal = eval_local.request_once("http://local", "m", "openai", task, "warm", "s", 1, task["messages"], 1, opener=response(success_payload))
        self.assertFalse(normal["context_overflow"])

        unrelated_error = {"error": {"message": "invalid parameter"}, "choices": [{"message": {"content": "context window"}}]}
        no_overflow = eval_local.request_once("http://local", "m", "openai", task, "warm", "s", 1, task["messages"], 1, opener=response(unrelated_error))
        self.assertFalse(no_overflow["context_overflow"])

        append = eval_local.request_once("http://local", "m", "openai", task, "append_turn", "s", 0, task["messages"], 1, opener=response(success_payload))
        self.assertEqual(append["final_outcome"], "answered")
        self.assertIsNone(append["expected_substring_match"])
        append_task = dict(task, append_expected_substring="followup")
        append_mismatch = eval_local.request_once("http://local", "m", "openai", append_task, "append_turn", "s", 0, task["messages"], 1, opener=response(success_payload))
        self.assertEqual(append_mismatch["final_outcome"], "expectation_failed")

        error_payload = {"error": {"message": "leaving no room for output tokens"}}
        explicit_error = eval_local.request_once("http://local", "m", "openai", task, "cold", "s", 0, task["messages"], 1, opener=response(error_payload))
        self.assertTrue(explicit_error["context_overflow"])


if __name__ == "__main__":
    unittest.main()
