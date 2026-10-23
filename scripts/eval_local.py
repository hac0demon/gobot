#!/usr/bin/env python3
"""Opt-in OpenAI-compatible local model evaluator; never executes tool calls."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request
import uuid
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "server"))

from protocol import parse_model_output  # noqa: E402
from qwen_protocol import parse_qwen_output  # noqa: E402


FAMILY_ALIASES = {
    "gemma": "gemma4",
    "mellum": "mellum",
    "qwen": "qwen",
    "openai": "generic",
}
CONTEXT_ERROR_MARKERS = (
    "context length", "context window", "maximum context", "too many tokens",
    "prompt is too long", "exceeds the model's context", "max_position_embeddings",
    "tokens remaining", "leaving no room", "exceeding the context", "exceeding context",
    "context overflow",
)
CACHE_FIELDS = {
    "cache", "cache_info", "cache_stats", "cached_tokens", "prefill",
    "prefill_ms", "prefill_tokens", "prompt_tokens_details", "timings",
    "cached_tokens_details", "cache_hit", "cache_hits", "prefill_time_ms",
    "prompt_cache", "prompt_cache_stats", "prompt_cache_hit", "prompt_cache_hits",
    "prompt_cache_tokens", "prompt_cache_usage", "prompt_cache_details",
}


def load_tasks(path: Path) -> List[Dict[str, Any]]:
    with path.open(encoding="utf-8") as source:
        tasks = json.load(source)
    if not isinstance(tasks, list) or any(not isinstance(task, dict) for task in tasks):
        raise ValueError("evaluation fixture must be a JSON list of task objects")
    for task in tasks:
        if not isinstance(task.get("id"), str) or not isinstance(task.get("messages"), list):
            raise ValueError("each task must include a string id and messages array")
    return tasks


def variant_requests(task: Mapping[str, Any], warm_repeats: int) -> Iterable[Tuple[str, str, int, List[Dict[str, Any]]]]:
    """Yield one session's cold, warm, append-turn, and changed-prefix requests."""
    base_messages = [dict(message) for message in task["messages"]]
    session_id = uuid.uuid4().hex
    yield "cold", session_id, 0, base_messages
    for iteration in range(1, max(1, warm_repeats) + 1):
        yield "warm", session_id, iteration, [dict(message) for message in base_messages]

    different_messages = [dict(message) for message in base_messages]
    system_index = next((i for i, message in enumerate(different_messages) if message.get("role") == "system"), None)
    if system_index is None:
        different_messages.insert(0, {"role": "system", "content": "Evaluation prefix variant: different-prefix."})
    else:
        system = dict(different_messages[system_index])
        system["content"] = str(system.get("content", "")) + "\nEvaluation prefix variant: different-prefix."
        different_messages[system_index] = system
    yield "append_turn", session_id, 0, [dict(message) for message in base_messages]
    yield "different_prefix", session_id, 0, different_messages


def parse_response_content(content: str, family: str) -> Tuple[List[Dict[str, Any]], List[str], str]:
    if not content:
        return [], [], content
    if family.lower() == "qwen":
        parsed = parse_qwen_output(content)
    else:
        parsed = parse_model_output(content, family=FAMILY_ALIASES.get(family.lower(), family))
    return parsed.tool_calls, parsed.errors, parsed.content


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _decode_response(raw: bytes) -> Tuple[str, Optional[Dict[str, Any]]]:
    text = raw.decode("utf-8", errors="replace")
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return text, None
    return text, value if isinstance(value, dict) else None


def _is_context_overflow(status: Optional[int], raw: str, decoded: Optional[Mapping[str, Any]] = None) -> bool:
    error_payload: Any = decoded.get("error") if isinstance(decoded, Mapping) else None
    if status is not None and status >= 400:
        searchable = raw
    elif error_payload is not None:
        searchable = json.dumps(error_payload, ensure_ascii=False)
    else:
        return False
    lower = searchable.lower()
    return any(marker in lower for marker in CONTEXT_ERROR_MARKERS)


def _structured_call_errors(calls: Sequence[Any], task: Mapping[str, Any]) -> List[str]:
    allowed_names = set()
    for tool in task.get("tools", []):
        function = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(function, dict) and isinstance(function.get("name"), str):
            allowed_names.add(function["name"])
    errors: List[str] = []

    def no_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(value):
        raise ValueError("nonstandard JSON constant " + value)

    def finite_float(value):
        number = float(value)
        if number == float("inf") or number == float("-inf") or number != number:
            raise ValueError("non-finite JSON number")
        return number

    id_counts: Dict[str, int] = {}
    for call in calls:
        call_id = call.get("id") if isinstance(call, dict) else None
        if isinstance(call_id, str) and call_id.strip():
            id_counts[call_id] = id_counts.get(call_id, 0) + 1

    for index, call in enumerate(calls):
        try:
            if not isinstance(call, dict) or call.get("type") != "function":
                raise ValueError("call must be a function tool call")
            if not isinstance(call.get("id"), str) or not call["id"].strip():
                raise ValueError("call id is missing")
            if id_counts.get(call["id"], 0) > 1:
                raise ValueError("call id is duplicated")
            function = call.get("function")
            if not isinstance(function, dict):
                raise ValueError("function object is missing")
            name = function.get("name")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("function name is missing")
            if allowed_names and name not in allowed_names:
                raise ValueError("function name is not declared in the request")
            if task.get("tools") and not allowed_names:
                raise ValueError("request tool declarations have no valid function names")
            arguments = function.get("arguments")
            if not isinstance(arguments, str):
                raise ValueError("function arguments must be a JSON string")
            decoded = json.loads(
                arguments,
                object_pairs_hook=no_duplicate_keys,
                parse_constant=reject_constant,
                parse_float=finite_float,
            )
            if not isinstance(decoded, dict):
                raise ValueError("function arguments must decode to a JSON object")
        except (ValueError, TypeError, json.JSONDecodeError, RecursionError) as error:
            errors.append(f"structured tool call {index}: {error}")
    return errors


def _append_turn_messages(base_messages: Sequence[Mapping[str, Any]], prior: Mapping[str, Any]) -> List[Dict[str, Any]]:
    messages = [dict(message) for message in base_messages]
    assistant = prior.get("assistant_message")
    if not isinstance(assistant, dict):
        messages.append({"role": "assistant", "content": str(prior.get("response_content", ""))})
        messages.append({"role": "user", "content": "Continue using the preceding evaluation response."})
        return messages

    assistant = dict(assistant)
    messages.append(assistant)
    calls = assistant.get("tool_calls")
    if isinstance(calls, list) and calls:
        for index, call in enumerate(calls):
            call_id = call.get("id") if isinstance(call, dict) else None
            messages.append({
                "role": "tool",
                "tool_call_id": call_id if isinstance(call_id, str) and call_id else f"eval-call-{index}",
                "content": '{"evaluation":"synthetic result; no tool was executed"}',
            })
    messages.append({"role": "user", "content": "Continue using the synthetic evaluation result."})
    return messages


def request_once(
    endpoint: str,
    model: str,
    family: str,
    task: Mapping[str, Any],
    variant: str,
    session_id: str,
    iteration: int,
    messages: List[Dict[str, Any]],
    timeout: float,
    opener: Callable[..., Any] = urllib.request.urlopen,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    request_id = uuid.uuid4().hex
    payload: Dict[str, Any] = {
        "model": model,
        "request_id": request_id,
        "session_id": session_id,
        "messages": messages,
        "stream": False,
        "temperature": task.get("temperature", 0),
        "max_tokens": task.get("max_tokens", 256),
    }
    if task.get("tools"):
        payload["tools"] = task["tools"]
    if task.get("tool_choice") is not None:
        payload["tool_choice"] = task["tool_choice"]

    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "X-Request-ID": request_id,
        "X-Session-ID": session_id,
    }
    if api_key:
        headers["Authorization"] = "Bearer " + api_key
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    started_at = _utc_now()
    started = time.perf_counter()
    status: Optional[int] = None
    response_headers: Dict[str, str] = {}
    raw_bytes = b""
    transport_error: Optional[str] = None
    try:
        with opener(request, timeout=timeout) as response:
            status = getattr(response, "status", None) or response.getcode()
            response_headers = {key.lower(): value for key, value in response.headers.items()}
            raw_bytes = response.read()
    except urllib.error.HTTPError as error:
        status = error.code
        response_headers = {key.lower(): value for key, value in error.headers.items()} if error.headers else {}
        raw_bytes = error.read()
    except Exception as error:  # record connection/timeouts per task and continue
        transport_error = f"{type(error).__name__}: {error}"
    elapsed_ms = (time.perf_counter() - started) * 1000
    completed_at = _utc_now()

    raw_response, decoded = _decode_response(raw_bytes)
    choice: Mapping[str, Any] = {}
    message: Mapping[str, Any] = {}
    if decoded:
        choices = decoded.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            choice = choices[0]
            candidate = choice.get("message")
            if isinstance(candidate, dict):
                message = candidate

    content_value = message.get("content", "")
    if isinstance(content_value, list):
        content = "".join(
            item.get("text", "") for item in content_value
            if isinstance(item, dict) and isinstance(item.get("text", ""), str)
        )
    else:
        content = content_value if isinstance(content_value, str) else ""
    structured_calls = message.get("tool_calls", [])
    if not isinstance(structured_calls, list):
        structured_calls = []
    has_structured_field = "tool_calls" in message
    structured_shape_errors = []
    if has_structured_field and not isinstance(message.get("tool_calls"), list):
        structured_shape_errors.append("message.tool_calls must be an array")
    parsed_calls, parse_errors, cleaned_content = ([], [], content)
    if not has_structured_field:
        parsed_calls, parse_errors, cleaned_content = parse_response_content(content, family)
    structured_errors = _structured_call_errors(structured_calls, task)
    parsed_call_errors = _structured_call_errors(parsed_calls, task)
    valid_structured_calls = [call for index, call in enumerate(structured_calls) if not any(error.startswith(f"structured tool call {index}:") for error in structured_errors)]
    valid_parsed_calls = [call for index, call in enumerate(parsed_calls) if not any(error.startswith(f"structured tool call {index}:") for error in parsed_call_errors)]
    malformed_count = len(structured_shape_errors) + len(parse_errors) + len(structured_errors) + len(parsed_call_errors)
    tool_call_count = len(valid_structured_calls) if has_structured_field else len(valid_parsed_calls)
    context_overflow = _is_context_overflow(status, raw_response, decoded)
    expected = task.get("append_expected_substring") if variant == "append_turn" else task.get("expected_substring")
    if context_overflow:
        final_outcome = "context_overflow"
    elif transport_error or status is not None and status >= 400:
        final_outcome = "http_error" if status is not None else "transport_error"
    elif malformed_count:
        final_outcome = "malformed_tool_call"
    elif choice.get("finish_reason") == "length":
        final_outcome = "truncated"
    elif isinstance(expected, str) and expected not in content:
        final_outcome = "expectation_failed"
    elif tool_call_count:
        final_outcome = "tool_calls_returned"
    elif content.strip():
        final_outcome = "answered"
    else:
        final_outcome = "empty_response"

    server_cache = _extract_cache_metadata(decoded or {})
    header_cache = {key: value for key, value in response_headers.items() if "cache" in key or "prefill" in key}
    if header_cache:
        server_cache["response_headers"] = header_cache
    return {
        "task_id": task["id"],
        "variant": variant,
        "iteration": iteration,
        "model": model,
        "family": family,
        "endpoint": endpoint,
        "request_id": request_id,
        "session_id": session_id,
        "request_started_at": started_at,
        "response_completed_at": completed_at,
        "elapsed_ms": round(elapsed_ms, 3),
        "http_status": status,
        "response_request_id": response_headers.get("x-request-id"),
        "response_session_id": response_headers.get("x-session-id"),
        "response_id": decoded.get("id") if decoded else None,
        "finish_reason": choice.get("finish_reason"),
        "usage": decoded.get("usage") if decoded else None,
        "cache_metadata": server_cache,
        "response_headers": response_headers,
        "structured_tool_call_count": len(valid_structured_calls),
        "reported_structured_tool_call_count": len(structured_calls),
        "parsed_text_tool_call_count": len(parsed_calls),
        "tool_call_count": tool_call_count,
        "malformed_structured_tool_call_count": len(structured_errors),
        "malformed_tool_call_count": malformed_count,
        "parse_errors": structured_shape_errors + parse_errors + structured_errors + parsed_call_errors,
        "context_overflow": context_overflow,
        "expected_substring_match": (expected in content) if isinstance(expected, str) else None,
        "expectation": expected if isinstance(expected, str) else None,
        "final_outcome": final_outcome,
        "transport_error": transport_error,
        "request": payload,
        "response_content": content,
        "raw_response": raw_response,
        "assistant_message": _history_assistant_message(message, valid_structured_calls, valid_parsed_calls, cleaned_content),
    }


def _extract_cache_metadata(decoded: Mapping[str, Any]) -> Dict[str, Any]:
    found: Dict[str, Any] = {}

    def walk(value: Any, prefix: str = "") -> None:
        if not isinstance(value, Mapping):
            return
        for key, item in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            lowered = str(key).lower()
            if key in CACHE_FIELDS or "cache" in lowered or "prefill" in lowered:
                found[path] = item
            if isinstance(item, Mapping):
                walk(item, path)

    walk(decoded)
    return found


def _history_assistant_message(
    original: Mapping[str, Any],
    structured_calls: Sequence[Mapping[str, Any]],
    parsed_calls: Sequence[Mapping[str, Any]],
    cleaned_content: str,
) -> Dict[str, Any]:
    message = dict(original)
    message["role"] = "assistant"
    message["content"] = cleaned_content
    if structured_calls:
        message["tool_calls"] = list(structured_calls)
    elif parsed_calls:
        message["tool_calls"] = list(parsed_calls)
    else:
        message.pop("tool_calls", None)
    return message


def evaluate(
    tasks: Sequence[Mapping[str, Any]],
    endpoint: str,
    model: str,
    family: str,
    timeout: float,
    warm_repeats: int,
    opener: Callable[..., Any] = urllib.request.urlopen,
    api_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    records = []
    for task in tasks:
        prior_record: Optional[Dict[str, Any]] = None
        for variant, session_id, iteration, messages in variant_requests(task, warm_repeats):
            if variant == "append_turn":
                messages = _append_turn_messages(task["messages"], prior_record or {})
            record = request_once(
                endpoint, model, family, task, variant, session_id, iteration,
                messages, timeout, opener=opener, api_key=api_key,
            )
            records.append(record)
            prior_record = record
    return records


def summarize(records: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    outcomes: Dict[str, int] = {}
    for record in records:
        outcome = str(record.get("final_outcome", "unknown"))
        outcomes[outcome] = outcomes.get(outcome, 0) + 1
    return {
        "request_count": len(records),
        "tool_call_count": sum(int(record.get("tool_call_count", 0)) for record in records),
        "malformed_tool_call_count": sum(int(record.get("malformed_tool_call_count", 0)) for record in records),
        "context_overflow_count": sum(bool(record.get("context_overflow")) for record in records),
        "final_outcomes": outcomes,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=os.environ.get("GOBOT_EVAL_ENDPOINT", "http://127.0.0.1:11434/v1/chat/completions"))
    parser.add_argument("--model", required=True, help="Model identifier served by the configured endpoint.")
    parser.add_argument("--family", choices=sorted(FAMILY_ALIASES), default="openai", help="Response protocol parser family.")
    parser.add_argument("--tasks", type=Path, default=REPO_ROOT / "testdata" / "eval_tasks.json")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "eval-results.jsonl")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--warm-repeats", type=int, default=2, help="Requests with an identical prefix in one session.")
    parser.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY"))
    args = parser.parse_args(argv)

    tasks = load_tasks(args.tasks)
    records = evaluate(tasks, args.endpoint, args.model, args.family, args.timeout, args.warm_repeats, api_key=args.api_key)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(args.output), **summarize(records)}, sort_keys=True))
    return 0 if all(record["final_outcome"] not in {"http_error", "transport_error"} for record in records) else 1


if __name__ == "__main__":
    raise SystemExit(main())
