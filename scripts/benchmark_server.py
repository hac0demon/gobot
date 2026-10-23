#!/usr/bin/env python3
"""Run small, opt-in OpenAI-compatible server timing/cache probes.

This script never executes tools and never starts, stops, or restarts a server.
It writes one flushed JSONL record per HTTP request plus a final summary row.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence


DEFAULT_REPEATS = 3
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_MAX_TOKENS = 128
LONG_SOURCE_LINES = 80


class BenchmarkRequestError(RuntimeError):
    """A request failed and the run should stop after its record is saved."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _synthetic_source() -> str:
    lines = [
        "# Synthetic source fixture for prompt-prefill measurements.",
        "# Values are deterministic and contain no executable request instructions.",
        "from dataclasses import dataclass",
        "",
        "@dataclass",
        "class Record:",
        "    identifier: str",
        "    state: str",
        "    attempts: int",
        "",
    ]
    for index in range(LONG_SOURCE_LINES):
        lines.append(
            f'record_{index:03d} = Record(identifier="item-{index:03d}", '
            f'state="queued", attempts={index % 5})  # source fixture row {index:03d}'
        )
    return "\n".join(lines)


def approximate_tokens(text: str) -> int:
    """Return a transparent rough estimate; no server tokenizer is available here."""
    return max(1, math.ceil(len(text.encode("utf-8")) / 4))


def _short_messages() -> list[dict[str, str]]:
    return [{"role": "user", "content": "Reply with exactly: benchmark ready."}]


def _long_messages() -> list[dict[str, str]]:
    source = _synthetic_source()
    return [{
        "role": "user",
        "content": (
            "Read this synthetic source fixture and reply with exactly READY. "
            "Do not execute or modify anything.\n\n" + source
        ),
    }]


def _decode_messages() -> list[dict[str, str]]:
    return [{
        "role": "user",
        "content": (
            "Write a detailed, self-contained Python implementation of a thread-safe LRU cache. "
            "Include an explicit capacity, get/put/eviction behavior, input validation, type hints, "
            "docstrings, and a short explanation of invariants and time complexity. Show the full "
            "implementation and explanation. Use only the Python standard library. Do not call tools."
        ),
    }]


def _request_payload(
    model: str,
    session_id: str,
    request_id: str,
    messages: Sequence[Mapping[str, Any]],
    draft_block_size: Optional[int],
    max_tokens: int = DEFAULT_MAX_TOKENS,
    thinking: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "stream": False,
        "temperature": 0,
        "max_tokens": max_tokens,
        "thinking": thinking,
        # Both fields intentionally share an ID for legacy server versions.
        "session_id": session_id,
        "user": session_id,
        "request_id": request_id,
    }
    if draft_block_size is not None:
        if type(draft_block_size) is not int or not 1 <= draft_block_size <= 8:
            raise ValueError("draft-block-size must be an integer from 1 through 8")
        payload["draft_block_size"] = draft_block_size
    return payload


def _extract_named_metadata(value: Any, markers: tuple[str, ...]) -> dict[str, Any]:
    found: dict[str, Any] = {}

    def walk(item: Any, prefix: str = "") -> None:
        if isinstance(item, Mapping):
            for key, child in item.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                if any(marker in str(key).lower() for marker in markers):
                    found[path] = child
                if isinstance(child, (Mapping, list)):
                    walk(child, path)
        elif isinstance(item, list):
            for index, child in enumerate(item):
                if isinstance(child, (Mapping, list)):
                    walk(child, f"{prefix}[{index}]")

    walk(value)
    return found


def _memory_snapshot(server_pid: Optional[int]) -> Optional[dict[str, Any]]:
    if server_pid is None:
        return None
    try:
        import psutil  # Optional; the benchmark otherwise uses only stdlib.
    except ImportError as error:
        return {"error": f"{type(error).__name__}: {error}"}
    try:
        process = psutil.Process(server_pid)
        system = psutil.virtual_memory()
        swap = psutil.swap_memory()
        return {
            "server_rss_bytes": process.memory_info().rss,
            "system_available_bytes": system.available,
            "swap_used_bytes": swap.used,
        }
    except (OSError, ValueError, psutil.Error) as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _choice_message(decoded: Optional[Mapping[str, Any]]) -> Optional[dict[str, Any]]:
    if not isinstance(decoded, Mapping):
        return None
    choices = decoded.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
        return None
    message = choices[0].get("message")
    return dict(message) if isinstance(message, Mapping) else None


def _message_content(message: Optional[Mapping[str, Any]]) -> Optional[str]:
    if not isinstance(message, Mapping):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content
            if isinstance(part, Mapping) and isinstance(part.get("text", ""), str)
        )
    return None


def request_once(
    *,
    endpoint: str,
    model: str,
    label: str,
    scenario: str,
    iteration: int,
    session_id: str,
    messages: Sequence[Mapping[str, Any]],
    timeout: float,
    draft_block_size: Optional[int] = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    thinking: bool = False,
    expected_content: Optional[str] = None,
    server_pid: Optional[int] = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
    memory_sampler: Callable[[Optional[int]], Optional[dict[str, Any]]] = _memory_snapshot,
) -> dict[str, Any]:
    request_id = uuid.uuid4().hex
    payload = _request_payload(
        model, session_id, request_id, messages, draft_block_size,
        max_tokens=max_tokens, thinking=thinking,
    )
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    memory_before = memory_sampler(server_pid)
    started_at = _utc_now()
    started = time.perf_counter()
    status: Optional[int] = None
    response_headers: dict[str, str] = {}
    raw_bytes = b""
    transport_error: Optional[str] = None
    try:
        with opener(request, timeout=timeout) as response:
            status = getattr(response, "status", None) or response.getcode()
            response_headers = {str(k).lower(): str(v) for k, v in response.headers.items()}
            raw_bytes = response.read()
    except urllib.error.HTTPError as error:
        status = error.code
        response_headers = {str(k).lower(): str(v) for k, v in error.headers.items()} if error.headers else {}
        raw_bytes = error.read()
    except Exception as error:
        transport_error = f"{type(error).__name__}: {error}"
    wall_ms = round((time.perf_counter() - started) * 1000, 3)
    completed_at = _utc_now()
    memory_after = memory_sampler(server_pid)
    raw_response = raw_bytes.decode("utf-8", errors="replace")
    try:
        decoded_value = json.loads(raw_response)
    except (json.JSONDecodeError, TypeError):
        decoded_value = None
    decoded = decoded_value if isinstance(decoded_value, dict) else None
    message = _choice_message(decoded)
    assistant_content = _message_content(message)
    tool_calls = message.get("tool_calls") if message else None
    reasoning = message.get("reasoning_content", message.get("reasoning")) if message else None
    usage = decoded.get("usage") if decoded else None
    completion_tokens = usage.get("completion_tokens") if isinstance(usage, Mapping) else None
    choices = decoded.get("choices") if decoded else None
    finish_reason = (
        choices[0].get("finish_reason")
        if isinstance(choices, list) and choices and isinstance(choices[0], Mapping)
        else None
    )
    record = {
        "record_type": "request",
        "label": label,
        "scenario": scenario,
        "iteration": iteration,
        "model": model,
        "endpoint": endpoint,
        "request_id": request_id,
        "session_id": session_id,
        "request_started_at": started_at,
        "response_completed_at": completed_at,
        "wall_ms": wall_ms,
        "http_status": status,
        "response_headers": response_headers,
        "transport_error": transport_error,
        "finish_reason": finish_reason,
        "usage": usage,
        "completion_tokens": completion_tokens,
        "server_timings_raw": _extract_named_metadata(decoded or {}, ("timing",)),
        "cache_metadata": _extract_named_metadata(decoded or {}, ("cache", "prefill")),
        "speculation_metadata": _extract_named_metadata(decoded or {}, ("speculat", "draft", "acceptance")),
        "memory_before": memory_before,
        "memory_after": memory_after,
        "request": payload,
        "raw_response": raw_response,
        "response": decoded,
        "assistant_message": message,
        "assistant_content": assistant_content,
        "expected_content": expected_content,
        "expected_content_exact_match": (
            assistant_content.strip() == expected_content
            if expected_content is not None and assistant_content is not None
            else None
        ),
        "generated_tool_calls": bool(tool_calls),
        "generated_tool_call_count": len(tool_calls) if isinstance(tool_calls, list) else (0 if tool_calls is None else None),
        "reasoning_chars": len(reasoning) if isinstance(reasoning, str) else None,
    }
    if transport_error:
        record["stop_reason"] = "transport_error"
    elif status is not None and status >= 500:
        record["stop_reason"] = "server_error"
    elif status is None or status < 200 or status >= 300:
        record["stop_reason"] = "http_error"
    else:
        record["stop_reason"] = None
    if record["stop_reason"] is None and (
        message is None or message.get("role") != "assistant"
    ):
        record["stop_reason"] = "invalid_response"
        record["invalid_response_detail"] = "successful HTTP response has no assistant message"
    return record


def _summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        grouped.setdefault(str(record["scenario"]), []).append(record)
    scenarios: dict[str, Any] = {}
    error_count = 0
    for scenario, items in grouped.items():
        successful = [
            item for item in items
            if item.get("stop_reason") is None
            and isinstance(item.get("http_status"), int)
            and 200 <= item["http_status"] < 300
        ]
        errors = len(items) - len(successful)
        error_count += errors
        wall = [float(item["wall_ms"]) for item in successful if isinstance(item.get("wall_ms"), (int, float))]
        completion = [
            int(item["completion_tokens"])
            for item in successful
            if isinstance(item.get("completion_tokens"), int) and not isinstance(item.get("completion_tokens"), bool)
        ]
        scenarios[scenario] = {
            "requests": len(items),
            "successful_requests": len(successful),
            "errors": errors,
            "wall_ms_median": statistics.median(wall) if wall else None,
            "completion_tokens_median": statistics.median(completion) if completion else None,
        }
    return {"record_type": "summary", "requests": len(records), "errors": error_count, "scenarios": scenarios}


def run_benchmark(
    *,
    endpoint: str,
    model: str,
    label: str,
    output: Path,
    mode: str = "all",
    repeats: int = DEFAULT_REPEATS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    draft_block_size: Optional[int] = None,
    thinking: bool = False,
    server_pid: Optional[int] = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
    memory_sampler: Callable[[Optional[int]], Optional[dict[str, Any]]] = _memory_snapshot,
    status_stream=None,
) -> dict[str, Any]:
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number")
    if mode not in {"all", "core", "short", "long", "decode", "cache"}:
        raise ValueError("mode must be all, core, short, long, decode, or cache")
    if draft_block_size is not None and (type(draft_block_size) is not int or not 1 <= draft_block_size <= 8):
        raise ValueError("draft block size must be an integer from 1 through 8")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if status_stream is None:
        status_stream = sys.stdout
    source_messages = _long_messages()
    records: list[dict[str, Any]] = []
    run_id = uuid.uuid4().hex
    try:
        with output.open("x", encoding="utf-8") as output_file:
            def perform(
                scenario: str,
                iteration: int,
                session_id: str,
                messages: Sequence[Mapping[str, Any]],
                *,
                max_tokens: int = DEFAULT_MAX_TOKENS,
                expected_content: Optional[str] = None,
            ) -> dict[str, Any]:
                record = request_once(
                    endpoint=endpoint,
                    model=model,
                    label=label,
                    scenario=scenario,
                    iteration=iteration,
                    session_id=session_id,
                    messages=messages,
                    timeout=timeout,
                    draft_block_size=draft_block_size,
                    max_tokens=max_tokens,
                    thinking=thinking,
                    expected_content=expected_content,
                    server_pid=server_pid,
                    opener=opener,
                    memory_sampler=memory_sampler,
                )
                record["run_id"] = run_id
                if scenario.startswith("long") or scenario.startswith("cache"):
                    prompt_text = "\n".join(str(message.get("content", "")) for message in messages)
                    record["prompt_token_estimate"] = approximate_tokens(prompt_text)
                    record["prompt_estimate_method"] = "UTF-8 bytes / 4; approximate, not tokenizer-counted"
                output_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                output_file.flush()
                records.append(record)
                print(
                    f"{len(records):02d} {scenario} #{iteration}: "
                    f"HTTP {record['http_status'] if record['http_status'] is not None else 'error'}, "
                    f"{record['wall_ms']:.1f} ms, outcome {record['stop_reason'] or 'ok'}",
                    file=status_stream,
                    flush=True,
                )
                if record["stop_reason"]:
                    raise BenchmarkRequestError(
                        f"{scenario} request stopped run ({record['stop_reason']}): "
                        f"HTTP {record['http_status']}; see {output}"
                    )
                return record

            warmup_session = uuid.uuid4().hex
            perform("warmup", 1, warmup_session, _short_messages(), expected_content="benchmark ready.")

            if mode in ("all", "core", "short"):
                for iteration in range(1, repeats + 1):
                    perform("short", iteration, uuid.uuid4().hex, _short_messages(), expected_content="benchmark ready.")

            if mode in ("all", "core", "long"):
                for iteration in range(1, repeats + 1):
                    perform("long", iteration, uuid.uuid4().hex, source_messages, expected_content="READY")

            if mode in ("all", "core", "decode"):
                for iteration in range(1, repeats + 1):
                    perform("decode", iteration, uuid.uuid4().hex, _decode_messages(), max_tokens=DEFAULT_MAX_TOKENS)

            if mode in ("all", "cache"):
                for iteration in range(1, repeats + 1):
                    cache_session = uuid.uuid4().hex
                    initial = perform("cache_initial", iteration, cache_session, source_messages, expected_content="READY")
                    assistant_message = initial.get("assistant_message")
                    if not isinstance(assistant_message, dict):
                        raise BenchmarkRequestError(f"cache seed response has no assistant message; see {output}")
                    if assistant_message.get("tool_calls"):
                        raise BenchmarkRequestError(f"cache seed unexpectedly returned tool calls; none were executed; see {output}")
                    appended = list(source_messages)
                    appended.append(assistant_message)
                    appended.append({
                        "role": "user",
                        "content": "Using the source above, reply with exactly: followup ready.",
                    })
                    perform("cache_append", iteration, cache_session, appended, expected_content="followup ready.")
                    # Identical message sequence in a fresh session is the cold control.
                    perform("cache_control", iteration, uuid.uuid4().hex, appended, expected_content="followup ready.")

            summary = _summary(records)
            summary.update(run_id=run_id, label=label, model=model, endpoint=endpoint)
            output_file.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")) + "\n")
            output_file.flush()
    except BenchmarkRequestError as error:
        summary = _summary(records)
        summary.update(run_id=run_id, label=label, model=model, endpoint=endpoint, stopped_early=True)
        summary["run_error"] = str(error)
        with output.open("a", encoding="utf-8") as output_file:
            output_file.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")) + "\n")
            output_file.flush()
        raise
    summary = _summary(records)
    summary.update(run_id=run_id, label=label, model=model, endpoint=endpoint)
    print("Summary (observational; wall time and completion tokens only):", file=status_stream)
    for scenario, metrics in summary["scenarios"].items():
        print(
            f"  {scenario}: n={metrics['requests']}, median wall="
            f"{metrics['wall_ms_median']} ms, median completion tokens={metrics['completion_tokens_median']}",
            file=status_stream,
        )
    print(f"JSONL: {output}", file=status_stream)
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="OpenAI-compatible chat completions URL")
    parser.add_argument("--model", required=True, help="server model identifier")
    parser.add_argument("--label", default="local", help="human-readable run label")
    parser.add_argument("--output", required=True, type=Path, help="new JSONL output file; existing files are preserved")
    parser.add_argument("--repeats", type=int, default=DEFAULT_REPEATS, help="independent short/long sessions (default: 3)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="per-request timeout in seconds (default: 300)")
    parser.add_argument("--draft-block-size", type=int, help="optional MTP draft block size (1..8)")
    parser.add_argument("--mode", choices=("all", "core", "short", "long", "decode", "cache"), default="all",
                        help="run selected cases; core runs short, long, and decode without cache cases; "
                             "use short for an exploratory probe; every mode includes one short warmup")
    parser.add_argument("--thinking", choices=("on", "off"), default="off",
                        help="set the server thinking control (default: off)")
    parser.add_argument("--server-pid", type=int, help="optional server PID for before/after RSS/system memory snapshots")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_benchmark(
            endpoint=args.endpoint,
            model=args.model,
            label=args.label,
            output=args.output,
            mode=args.mode,
            repeats=args.repeats,
            timeout=args.timeout,
            draft_block_size=args.draft_block_size,
            thinking=args.thinking == "on",
            server_pid=args.server_pid,
        )
    except (BenchmarkRequestError, OSError, ValueError) as error:
        print(f"benchmark stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
