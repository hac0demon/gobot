#!/usr/bin/env python3
"""Measure an OpenAI-compatible embeddings endpoint with bounded synthetic inputs.

This opt-in runner only sends embedding requests. It never starts or controls a
server. Each request and raw response is flushed to JSONL as it completes.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence


DEFAULT_ENDPOINT = "http://127.0.0.1:11434/v1/embeddings"
DEFAULT_MODEL = "unclemusclez/jina-embeddings-v2-base-code"
DEFAULT_TIMEOUT_SECONDS = 300.0
DEFAULT_EXPECTED_DIMENSIONS = 768
MAX_MEDIUM_BYTES = 2048
INVARIANCE_COSINE_MIN = 0.99999
INVARIANCE_MAX_ABS_DISTANCE = 1e-3
UNIT_NORM_TOLERANCE = 1e-3


class EmbeddingBenchmarkError(RuntimeError):
    """A request or response failed; the run has already recorded the failure."""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _memory_snapshot(server_pid: Optional[int]) -> Optional[dict[str, Any]]:
    if server_pid is None:
        return None
    try:
        import psutil
    except ImportError as error:
        return {"error": f"{type(error).__name__}: {error}"}
    try:
        process = psutil.Process(server_pid)
        return {
            "server_rss_bytes": process.memory_info().rss,
            "system_available_bytes": psutil.virtual_memory().available,
            "swap_used_bytes": psutil.swap_memory().used,
        }
    except (OSError, ValueError, psutil.Error) as error:
        return {"error": f"{type(error).__name__}: {error}"}


def _inputs() -> dict[str, str]:
    short = "A syntax-aware editor indexes symbols and preserves source locations."
    paragraph = (
        "A local code search service reads source files, identifies declarations, and returns "
        "ranked matches with stable file paths and line numbers. Its index is rebuilt from "
        "ordinary text fixtures. Queries are measured independently so repeated calls can be "
        "compared without changing the input or the server configuration. "
    )
    medium = (paragraph * 64).encode("utf-8")[:MAX_MEDIUM_BYTES].decode("utf-8", errors="ignore")
    # Ensure the medium fixture ends on a complete UTF-8 codepoint and remains deterministic.
    while medium and len(medium.encode("utf-8")) > MAX_MEDIUM_BYTES:
        medium = medium[:-1]
    return {"short": short, "medium": medium}


def _cosine(left: Sequence[float], right: Sequence[float]) -> Optional[float]:
    if len(left) != len(right) or not left:
        return None
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return None
    return dot / (left_norm * right_norm)


def _vector_metrics(vector: Any) -> dict[str, Any]:
    if not isinstance(vector, list):
        return {"valid": False, "error": "embedding must be an array"}
    valid = all(type(value) in (int, float) and math.isfinite(value) for value in vector)
    if not valid:
        return {"valid": False, "error": "embedding contains non-finite or non-numeric values"}
    values = [float(value) for value in vector]
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0:
        return {"valid": False, "error": "embedding has zero norm"}
    return {
        "valid": bool(values),
        "dimensions": len(values),
        "finite": True,
        "norm": norm,
        "unit_norm_match": abs(norm - 1.0) <= UNIT_NORM_TOLERANCE,
        "vector": values,
    }


def _extract_vectors(
    decoded: Any,
    *,
    expected_count: Optional[int] = None,
    expected_dimensions: Optional[int] = DEFAULT_EXPECTED_DIMENSIONS,
) -> tuple[list[dict[str, Any]], Optional[str]]:
    if not isinstance(decoded, Mapping):
        return [], "response must be a JSON object"
    data = decoded.get("data")
    if not isinstance(data, list) or not data:
        return [], "response data must be a non-empty array"
    if expected_count is not None and len(data) != expected_count:
        return [], f"response vector count {len(data)} does not match input count {expected_count}"
    indexed: list[tuple[int, dict[str, Any]]] = []
    for position, item in enumerate(data):
        if not isinstance(item, Mapping) or not isinstance(item.get("embedding"), list):
            return [], f"data[{position}] has no embedding array"
        index = item.get("index", position)
        if type(index) is not int or index < 0:
            return [], f"data[{position}] has invalid index"
        metrics = _vector_metrics(item["embedding"])
        if not metrics["valid"]:
            return [], f"data[{position}] {metrics['error']}"
        if expected_dimensions is not None and metrics["dimensions"] != expected_dimensions:
            return [], (
                f"data[{position}] has {metrics['dimensions']} dimensions; "
                f"expected {expected_dimensions}"
            )
        indexed.append((index, metrics))
    indices = [index for index, _ in indexed]
    if len(set(indices)) != len(indices):
        return [], "response contains duplicate embedding indexes"
    indexed.sort(key=lambda pair: pair[0])
    if [index for index, _ in indexed] != list(range(len(indexed))):
        return [], "response embedding indexes are not contiguous from zero"
    return [metrics for _, metrics in indexed], None


def request_once(
    *,
    endpoint: str,
    model: str,
    label: str,
    scenario: str,
    iteration: int,
    inputs: Sequence[str],
    input_kinds: Sequence[str],
    timeout: float,
    expected_dimensions: Optional[int] = DEFAULT_EXPECTED_DIMENSIONS,
    opener: Callable[..., Any] = urllib.request.urlopen,
    memory_sampler: Callable[[Optional[int]], Optional[dict[str, Any]]] = _memory_snapshot,
    server_pid: Optional[int] = None,
) -> dict[str, Any]:
    if expected_dimensions is not None and (type(expected_dimensions) is not int or expected_dimensions < 1):
        raise ValueError("expected dimensions must be a positive integer or None")
    payload_input: str | list[str] = inputs[0] if len(inputs) == 1 else list(inputs)
    payload = {"model": model, "input": payload_input}
    request_id = uuid.uuid4().hex
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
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
            response_headers = {str(key).lower(): str(value) for key, value in response.headers.items()}
            raw_bytes = response.read()
    except urllib.error.HTTPError as error:
        status = error.code
        response_headers = {str(key).lower(): str(value) for key, value in error.headers.items()} if error.headers else {}
        raw_bytes = error.read()
    except Exception as error:
        transport_error = f"{type(error).__name__}: {error}"
    elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
    completed_at = _utc_now()
    memory_after = memory_sampler(server_pid)
    raw_response = raw_bytes.decode("utf-8", errors="replace")
    try:
        decoded: Any = json.loads(raw_response)
    except (json.JSONDecodeError, TypeError):
        decoded = None
    vectors, vector_error = _extract_vectors(
        decoded, expected_count=len(inputs), expected_dimensions=expected_dimensions,
    )
    error_value = decoded.get("error") if isinstance(decoded, Mapping) else None
    response_error = None
    if error_value is not None:
        response_error = error_value if isinstance(error_value, str) else json.dumps(error_value, ensure_ascii=False)
    stop_reason = None
    if transport_error:
        stop_reason = "transport_error"
    elif status is None or status < 200 or status >= 300:
        stop_reason = "http_error"
    elif response_error:
        stop_reason = "response_error"
    elif vector_error:
        stop_reason = "invalid_response"
    usage = decoded.get("usage") if isinstance(decoded, Mapping) else None
    if not isinstance(usage, Mapping):
        usage = None
    return {
        "record_type": "request",
        "request_id": request_id,
        "label": label,
        "scenario": scenario,
        "iteration": iteration,
        "model": model,
        "endpoint": endpoint,
        "started_at": started_at,
        "completed_at": completed_at,
        "wall_ms": elapsed_ms,
        "http_status": status,
        "response_headers": response_headers,
        "transport_error": transport_error,
        "response_error": response_error,
        "stop_reason": stop_reason,
        "usage": dict(usage) if usage is not None else None,
        "input_count": len(inputs),
        "expected_dimensions": expected_dimensions,
        "input_kinds": list(input_kinds),
        "input_bytes": [len(value.encode("utf-8")) for value in inputs],
        "vectors": vectors,
        "vector_error": vector_error,
        "memory_before": memory_before,
        "memory_after": memory_after,
        "request": payload,
        "raw_response": raw_response,
    }


def _summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    successful = [record for record in records if record.get("stop_reason") is None]
    scenarios: dict[str, Any] = {}
    for scenario in dict.fromkeys(str(record["scenario"]) for record in records):
        rows = [record for record in records if record.get("scenario") == scenario]
        good = [record for record in rows if record.get("stop_reason") is None]
        wall = [record["wall_ms"] for record in good if isinstance(record.get("wall_ms"), (int, float))]
        scenarios[scenario] = {
            "requests": len(rows),
            "errors": len(rows) - len(good),
            "wall_ms_median": statistics.median(wall) if wall else None,
            "wall_ms_min": min(wall) if wall else None,
            "wall_ms_max": max(wall) if wall else None,
            "input_tokens": [
                record.get("usage", {}).get("prompt_tokens")
                for record in good if isinstance(record.get("usage"), Mapping)
            ],
            "total_tokens": [
                record.get("usage", {}).get("total_tokens")
                for record in good if isinstance(record.get("usage"), Mapping)
            ],
        }
    return {"record_type": "summary", "requests": len(records), "errors": len(records) - len(successful), "scenarios": scenarios}


def _comparisons(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compare batch outputs against same-input standalone vectors by iteration."""
    standalone: dict[tuple[int, str], Sequence[float]] = {}
    first_standalone: dict[str, tuple[int, Sequence[float]]] = {}
    for record in records:
        if record.get("scenario") not in ("short_single", "medium_single") or record.get("stop_reason"):
            continue
        vectors = record.get("vectors")
        kinds = record.get("input_kinds")
        if isinstance(vectors, list) and len(vectors) == 1 and isinstance(kinds, list) and len(kinds) == 1:
            vector = vectors[0].get("vector") if isinstance(vectors[0], Mapping) else None
            if isinstance(vector, list):
                standalone[(record["iteration"], kinds[0])] = vector
                first_standalone.setdefault(kinds[0], (record["iteration"], vector))
    results: list[dict[str, Any]] = []
    for record in records:
        if record.get("scenario") not in ("batch8_equal", "batch8_mixed", "batch32_short") or record.get("stop_reason"):
            continue
        vectors = record.get("vectors")
        kinds = record.get("input_kinds")
        if not isinstance(vectors, list) or not isinstance(kinds, list):
            continue
        for index, (entry, kind) in enumerate(zip(vectors, kinds)):
            vector = entry.get("vector") if isinstance(entry, Mapping) else None
            reference_iteration = record["iteration"]
            reference = standalone.get((reference_iteration, kind))
            if reference is None and kind in first_standalone:
                reference_iteration, reference = first_standalone[kind]
            if not isinstance(vector, list) or not isinstance(reference, Sequence):
                continue
            if len(vector) != len(reference):
                results.append({"scenario": record["scenario"], "iteration": record["iteration"], "index": index,
                                "input_kind": kind, "reference_iteration": reference_iteration,
                                "dimensions_match": False, "cosine_similarity": None,
                                "max_abs_distance": None, "invariance_tolerance": {
                                    "cosine_min": INVARIANCE_COSINE_MIN,
                                    "max_abs_distance_max": INVARIANCE_MAX_ABS_DISTANCE,
                                }, "invariance_match": False})
                continue
            distances = [abs(float(a) - float(b)) for a, b in zip(reference, vector)]
            cosine = _cosine(reference, vector)
            results.append({
                "scenario": record["scenario"],
                "iteration": record["iteration"],
                "index": index,
                "input_kind": kind,
                "reference_iteration": reference_iteration,
                "dimensions_match": True,
                "cosine_similarity": cosine,
                "max_abs_distance": max(distances, default=0.0),
                "invariance_tolerance": {
                    "cosine_min": INVARIANCE_COSINE_MIN,
                    "max_abs_distance_max": INVARIANCE_MAX_ABS_DISTANCE,
                },
                "invariance_match": (
                    cosine is not None
                    and cosine >= INVARIANCE_COSINE_MIN
                    and max(distances, default=0.0) <= INVARIANCE_MAX_ABS_DISTANCE
                ),
            })
    return results


def run_benchmark(
    *,
    endpoint: str = DEFAULT_ENDPOINT,
    model: str = DEFAULT_MODEL,
    label: str = "local",
    output: Path,
    repeats: int = 3,
    batch_repeats: int = 5,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
    expected_dimensions: Optional[int] = DEFAULT_EXPECTED_DIMENSIONS,
    server_pid: Optional[int] = None,
    opener: Callable[..., Any] = urllib.request.urlopen,
    memory_sampler: Callable[[Optional[int]], Optional[dict[str, Any]]] = _memory_snapshot,
    status_stream=None,
) -> dict[str, Any]:
    if repeats < 1 or batch_repeats < 1:
        raise ValueError("repeats and batch-repeats must be at least 1")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a positive finite number")
    if expected_dimensions is not None and (type(expected_dimensions) is not int or expected_dimensions < 1):
        raise ValueError("expected dimensions must be a positive integer or None")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if status_stream is None:
        status_stream = sys.stdout
    fixtures = _inputs()
    mixed_kinds = ["short", "medium", "short", "medium", "medium", "short", "medium", "short"]
    mixed = [fixtures[kind] for kind in mixed_kinds]
    scenarios = (
        ("warmup", 1, [fixtures["short"]], ["short"]),
        ("short_single", repeats, [fixtures["short"]], ["short"]),
        ("medium_single", repeats, [fixtures["medium"]], ["medium"]),
        ("batch8_equal", batch_repeats, [fixtures["short"]] * 8, ["short"] * 8),
        ("batch8_mixed", batch_repeats, mixed, mixed_kinds),
        ("batch32_short", batch_repeats, [fixtures["short"]] * 32, ["short"] * 32),
    )
    records: list[dict[str, Any]] = []
    run_id = uuid.uuid4().hex
    try:
        with output.open("x", encoding="utf-8") as output_file:
            for scenario, count, inputs, kinds in scenarios:
                for iteration in range(1, count + 1):
                    record = request_once(
                        endpoint=endpoint, model=model, label=label, scenario=scenario,
                        iteration=iteration, inputs=inputs, input_kinds=kinds,
                        timeout=timeout, expected_dimensions=expected_dimensions,
                        opener=opener, memory_sampler=memory_sampler,
                        server_pid=server_pid,
                    )
                    record["run_id"] = run_id
                    output_file.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
                    output_file.flush()
                    records.append(record)
                    print(
                        f"{len(records):02d} {scenario} #{iteration}: HTTP "
                        f"{record['http_status'] if record['http_status'] is not None else 'error'}, "
                        f"{record['wall_ms']:.1f} ms, outcome {record['stop_reason'] or 'ok'}",
                        file=status_stream, flush=True,
                    )
                    if record["stop_reason"]:
                        raise EmbeddingBenchmarkError(
                            f"{scenario} request stopped run ({record['stop_reason']}): see {output}"
                        )
            summary = _summary(records)
            summary.update({
                "run_id": run_id, "label": label, "model": model, "endpoint": endpoint,
                "repeats": repeats, "batch_repeats": batch_repeats,
                "comparisons": _comparisons(records),
            })
            output_file.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")) + "\n")
            output_file.flush()
    except EmbeddingBenchmarkError as error:
        summary = _summary(records)
        summary.update({"run_id": run_id, "label": label, "model": model, "endpoint": endpoint,
                        "stopped_early": True, "run_error": str(error), "comparisons": _comparisons(records)})
        with output.open("a", encoding="utf-8") as output_file:
            output_file.write(json.dumps(summary, ensure_ascii=False, separators=(",", ":")) + "\n")
            output_file.flush()
        raise
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="embeddings endpoint (default: local port 11434)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="embedding model identifier")
    parser.add_argument("--label", default="local", help="human-readable run label")
    parser.add_argument("--output", required=True, type=Path, help="new JSONL output file; existing files are preserved")
    parser.add_argument("--repeats", type=int, default=3, help="warmup and standalone repeat count (default: 3)")
    parser.add_argument("--batch-repeats", type=int, default=5, help="batch repeat count (default: 5)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_SECONDS, help="per-request timeout in seconds")
    parser.add_argument("--expected-dimensions", type=int, default=DEFAULT_EXPECTED_DIMENSIONS,
                        help="required embedding width (default: 768)")
    parser.add_argument("--server-pid", type=int, help="optional server PID for RSS/system memory snapshots")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run_benchmark(endpoint=args.endpoint, model=args.model, label=args.label, output=args.output,
                      repeats=args.repeats, batch_repeats=args.batch_repeats, timeout=args.timeout,
                      expected_dimensions=args.expected_dimensions, server_pid=args.server_pid)
    except (EmbeddingBenchmarkError, OSError, ValueError) as error:
        print(f"embedding benchmark stopped: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
