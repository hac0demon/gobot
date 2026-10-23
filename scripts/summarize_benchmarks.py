#!/usr/bin/env python3
"""Summarize generation and embedding benchmark JSONL without server requests."""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence


DIAGNOSTIC_ONLY_FILES = {
    "baseline-gemma26-probe.jsonl": "single exploratory probe; not part of repeated-run medians",
    "invalid-model-probe.jsonl": "accidental short alias resolved to an unsupported model and returned HTTP 400; retained as a diagnostic request",
    "updated-gemma26-draft1.jsonl": "initial block-size-1 run reported invalid/truncated; retain for diagnosis only",
    "updated-gemma26-draft1-fresh.jsonl": "short validation probe only; not a draft-size decode sweep",
    "updated-mellum.jsonl": "timing data retained for diagnosis; memory samples used the wrong server PID",
    "updated-embeddings-no-gc.jsonl": "embedding timings retained for diagnosis; memory samples used the wrong server PID; use updated-embeddings-no-gc-valid.jsonl",
}


PENDING_RUNS: list[str] = []


EMBEDDING_CONFIGS = {
    "baseline-embeddings.jsonl": {
        "role": "baseline server embedding behavior",
        "status": "primary comparison",
        "configuration": "baseline server settings",
    },
    "updated-embeddings.jsonl": {
        "role": "updated server default embedding behavior",
        "status": "primary comparison",
        "configuration": "default cleanup settings",
    },
    "updated-embeddings-no-cleanup.jsonl": {
        "role": "updated server cleanup configuration comparison",
        "status": "primary configuration comparison",
        "configuration": "GOBOT_EMBEDDING_GC_COLLECT=0 and GOBOT_EMBEDDING_CLEAR_METAL_CACHE=0",
    },
    "updated-embeddings-no-gc-valid.jsonl": {
        "role": "updated server GC configuration comparison",
        "status": "primary configuration comparison",
        "configuration": "GOBOT_EMBEDDING_GC_COLLECT=0; GOBOT_EMBEDDING_CLEAR_METAL_CACHE default=1",
    },
    "updated-embeddings-no-clear.jsonl": {
        "role": "updated server cache-clearing configuration comparison",
        "status": "primary configuration comparison",
        "configuration": "GOBOT_EMBEDDING_CLEAR_METAL_CACHE=0; GOBOT_EMBEDDING_GC_COLLECT default=1",
    },
    "updated-embeddings-no-gc.jsonl": {
        "role": "updated server GC configuration diagnostic",
        "status": "diagnostic only",
        "configuration": "GOBOT_EMBEDDING_GC_COLLECT=0; memory samples used the wrong server PID",
    },
}


RUN_OVERRIDES = {
    "baseline-gemma31.jsonl": {
        "collection_state": "core_measurements_complete_fullsuite_intentionally_stopped",
        "note": "Warmup plus short, long, and decode core cases completed (10 records); cache trials were intentionally stopped because this model configuration does not support them. The raw JSONL has no runner summary row.",
    },
}


IMPLEMENTATION_COMMITS = {
    "embedding_benchmark_runner": "e5e451f540fca74340b99c508141bfdb204608a7",
    "embedding_request_semantics": "fde72f1f85b81aae10db0e9833de257b3f8977e2",
    "mellum_cache_offset_correction": "3101c422bbcb57d1d6cd77a742fa64a1f7060fdc",
    "gemma31_core_benchmark_mode": "859924a84edfa560edfb1dd0f8b82759bbdbe5ea",
}


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    rows: list[dict[str, Any]] = []
    malformed_lines = 0
    opener = gzip.open if path.name.endswith(".jsonl.gz") else open
    with opener(path, mode="rt", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed_lines += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
            else:
                malformed_lines += 1
    return rows, malformed_lines


def _numeric(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def _stats(values: Sequence[Any]) -> dict[str, Any]:
    numbers = [number for value in values if (number := _numeric(value)) is not None]
    if not numbers:
        return {"n": 0, "median": None, "min": None, "max": None}
    return {
        "n": len(numbers),
        "median": statistics.median(numbers),
        "min": min(numbers),
        "max": max(numbers),
    }


def _walk_key_values(value: Any, key_names: set[str]) -> list[Any]:
    found: list[Any] = []
    if isinstance(value, Mapping):
        for key, child in value.items():
            if str(key).lower() in key_names:
                found.append(child)
            if isinstance(child, (Mapping, list)):
                found.extend(_walk_key_values(child, key_names))
    elif isinstance(value, list):
        for child in value:
            if isinstance(child, (Mapping, list)):
                found.extend(_walk_key_values(child, key_names))
    return found


def _first_metric(record: Mapping[str, Any], names: set[str]) -> Any:
    for source in (record.get("cache_metadata"), record.get("response")):
        values = _walk_key_values(source, names)
        if values:
            return values[0]
    return None


def _numeric_paths(value: Any, prefix: str = "") -> dict[str, float]:
    found: dict[str, float] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else str(key)
            number = _numeric(child)
            if number is not None:
                found[path] = number
            elif isinstance(child, (Mapping, list)):
                found.update(_numeric_paths(child, path))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            if isinstance(child, (Mapping, list)):
                found.update(_numeric_paths(child, f"{prefix}[{index}]"))
    return found


def _metadata_numeric_stats(records: Sequence[Mapping[str, Any]], field: str) -> dict[str, Any]:
    values_by_path: dict[str, list[float]] = {}
    for record in records:
        for path, value in _numeric_paths(record.get(field)).items():
            values_by_path.setdefault(path, []).append(value)
    return {path: _stats(values) for path, values in sorted(values_by_path.items())}


def _valid_http(record: Mapping[str, Any]) -> bool:
    status = record.get("http_status")
    return (
        record.get("stop_reason") is None
        and isinstance(status, int)
        and not isinstance(status, bool)
        and 200 <= status < 300
    )


def _scenario_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    valid = [record for record in records if _valid_http(record)]
    failed = [record for record in records if not _valid_http(record)]
    expected = [record.get("expected_content_exact_match") for record in valid]
    known_expected = [result for result in expected if isinstance(result, bool)]

    usage = [record.get("usage") for record in valid]
    prompt_tokens = [
        _walk_key_values(item, {"prompt_tokens"})[0]
        for item in usage if _walk_key_values(item, {"prompt_tokens"})
    ]
    completion_tokens = [
        record.get("completion_tokens")
        for record in valid if record.get("completion_tokens") is not None
    ]
    cached_tokens = [
        value for record in valid
        if (value := _first_metric(record, {"cached_tokens", "cache_hit_tokens"})) is not None
    ]
    cache_hits = [
        value for record in valid
        if (value := _first_metric(record, {"cache_hit"})) is not None
    ]
    cache_statuses = [
        str(value) for record in valid
        if (value := _first_metric(record, {"cache_status"})) is not None
    ]

    def memory_values(when: str, field: str) -> list[Any]:
        values = []
        for record in valid:
            sample = record.get(f"memory_{when}")
            if isinstance(sample, Mapping) and sample.get(field) is not None:
                values.append(sample[field])
        return values

    tool_count_values = [record.get("generated_tool_call_count") for record in records]
    return {
        "requests": len(records),
        "valid_http_responses": len(valid),
        "request_errors": len(failed),
        "stop_reasons": dict(sorted(Counter(str(record.get("stop_reason") or "none") for record in records).items())),
        "functional_output": {
            "expected_checks": len(known_expected),
            "exact_matches": sum(known_expected),
            "mismatches": len(known_expected) - sum(known_expected),
            "exact_match_rate": (sum(known_expected) / len(known_expected)) if known_expected else None,
            "unconstrained_outputs": len(valid) - len(known_expected),
            "tool_call_responses": sum(bool(record.get("generated_tool_calls")) for record in records),
            "tool_call_count": _stats(tool_count_values),
        },
        "metrics_on_valid_http_responses": {
            "wall_ms": _stats([record.get("wall_ms") for record in valid]),
            "prompt_tokens": _stats(prompt_tokens),
            "completion_tokens": _stats(completion_tokens),
            "cached_tokens": _stats(cached_tokens),
            "cache_hit_true_count": sum(value is True or value == 1 for value in cache_hits),
            "cache_hit_observations": len(cache_hits),
            "cache_status_counts": dict(sorted(Counter(cache_statuses).items())),
            "native_timing_fields": _metadata_numeric_stats(valid, "server_timings_raw"),
            "speculation_fields": _metadata_numeric_stats(valid, "speculation_metadata"),
            "reasoning_chars": _stats([record.get("reasoning_chars") for record in valid]),
        },
        "memory_os_rss_before_after_bytes": {
            "before": _stats(memory_values("before", "server_rss_bytes")),
            "after": _stats(memory_values("after", "server_rss_bytes")),
            "system_available_before": _stats(memory_values("before", "system_available_bytes")),
            "system_available_after": _stats(memory_values("after", "system_available_bytes")),
            "swap_used_before": _stats(memory_values("before", "swap_used_bytes")),
            "swap_used_after": _stats(memory_values("after", "swap_used_bytes")),
            "native_highwater_bytes": None,
            "note": "OS RSS is a before/after sample, not peak/native Metal highwater.",
        },
    }


def _embedding_scenario_summary(
    records: Sequence[Mapping[str, Any]],
    comparisons: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    valid_http = [record for record in records if _valid_http(record)]
    vectors = [
        vector
        for record in records
        for vector in (record.get("vectors") if isinstance(record.get("vectors"), list) else [])
        if isinstance(vector, Mapping)
    ]
    expected_output_count = sum(
        int(record.get("input_count", 0))
        for record in records
        if isinstance(record.get("input_count"), int) and not isinstance(record.get("input_count"), bool)
    )
    returned_vector_count = sum(
        len(record.get("vectors")) for record in records if isinstance(record.get("vectors"), list)
    )
    count_match_responses = sum(
        isinstance(record.get("vectors"), list)
        and isinstance(record.get("input_count"), int)
        and len(record["vectors"]) == record["input_count"]
        for record in records
    )
    expected_dimensions = next(
        (record.get("expected_dimensions") for record in records if record.get("expected_dimensions") is not None),
        None,
    )
    dimension_counts = Counter(
        str(vector.get("dimensions"))
        for vector in vectors
        if isinstance(vector.get("dimensions"), int)
    )
    finite_vectors = [vector for vector in vectors if vector.get("finite") is True]
    unit_norm_observations = [vector.get("unit_norm_match") for vector in finite_vectors if isinstance(vector.get("unit_norm_match"), bool)]
    cosine_values = [comparison.get("cosine_similarity") for comparison in comparisons]
    distance_values = [comparison.get("max_abs_distance") for comparison in comparisons]
    return {
        "requests": len(records),
        "valid_http_responses": len(valid_http),
        "request_errors": len(records) - len(valid_http),
        "stop_reasons": dict(sorted(Counter(str(record.get("stop_reason") or "none") for record in records).items())),
        "wall_ms": _stats([record.get("wall_ms") for record in valid_http]),
        "usage": {
            "input_tokens": _stats([
                record.get("usage", {}).get("prompt_tokens")
                for record in valid_http if isinstance(record.get("usage"), Mapping)
            ]),
            "total_tokens": _stats([
                record.get("usage", {}).get("total_tokens")
                for record in valid_http if isinstance(record.get("usage"), Mapping)
            ]),
        },
        "vector_correctness": {
            "expected_output_vector_count": expected_output_count,
            "returned_vector_count": returned_vector_count,
            "response_count_matches": count_match_responses,
            "response_count_mismatches": len(records) - count_match_responses,
            "expected_dimensions": expected_dimensions,
            "dimension_counts": dict(sorted(dimension_counts.items())),
            "finite_vectors": len(finite_vectors),
            "invalid_or_missing_vectors": max(0, expected_output_count - len(finite_vectors)),
            "extra_vectors": max(0, returned_vector_count - expected_output_count),
            "vector_validation_error_responses": sum(bool(record.get("vector_error")) for record in records),
        },
        "norm": {
            "observed": _stats([vector.get("norm") for vector in finite_vectors]),
            "unit_norm_tolerance": 1e-3,
            "within_unit_norm_tolerance": sum(value is True for value in unit_norm_observations),
            "unit_norm_observations": len(unit_norm_observations),
        },
        "batch_vs_single_invariance": {
            "observations": len(comparisons),
            "cosine_similarity": _stats(cosine_values),
            "max_abs_distance": _stats(distance_values),
            "within_reported_tolerance": sum(comparison.get("invariance_match") is True for comparison in comparisons),
            "failed_reported_tolerance": sum(comparison.get("invariance_match") is False for comparison in comparisons),
            "tolerance": (
                comparisons[0].get("invariance_tolerance")
                if comparisons and isinstance(comparisons[0].get("invariance_tolerance"), Mapping)
                else None
            ),
        },
        "memory_os_rss_before_after_bytes": {
            "before": _stats([
                record.get("memory_before", {}).get("server_rss_bytes")
                for record in valid_http if isinstance(record.get("memory_before"), Mapping)
            ]),
            "after": _stats([
                record.get("memory_after", {}).get("server_rss_bytes")
                for record in valid_http if isinstance(record.get("memory_after"), Mapping)
            ]),
            "note": "OS RSS is sampled before and after each request, not peak or native Metal highwater.",
        },
        "system_memory_before_after_bytes": {
            "available_before": _stats([
                record.get("memory_before", {}).get("system_available_bytes")
                for record in valid_http if isinstance(record.get("memory_before"), Mapping)
            ]),
            "available_after": _stats([
                record.get("memory_after", {}).get("system_available_bytes")
                for record in valid_http if isinstance(record.get("memory_after"), Mapping)
            ]),
            "swap_used_before": _stats([
                record.get("memory_before", {}).get("swap_used_bytes")
                for record in valid_http if isinstance(record.get("memory_before"), Mapping)
            ]),
            "swap_used_after": _stats([
                record.get("memory_after", {}).get("swap_used_bytes")
                for record in valid_http if isinstance(record.get("memory_after"), Mapping)
            ]),
            "note": "System available memory and swap are before/after observations and may reflect other loaded models or processes; they are not per-request allocation attribution.",
        },
    }


def _is_embedding_run(request_records: Sequence[Mapping[str, Any]]) -> bool:
    return any("vectors" in record or "input_count" in record for record in request_records)


def _embedding_input_items(record: Mapping[str, Any]) -> list[tuple[str, Any, Sequence[float]]]:
    request = record.get("request")
    source = request.get("input") if isinstance(request, Mapping) else None
    inputs = [source] if isinstance(source, str) else source if isinstance(source, list) else []
    kinds = record.get("input_kinds")
    vectors = record.get("vectors")
    if not isinstance(kinds, list) or not isinstance(vectors, list):
        return []
    result = []
    for index, (text, kind, vector) in enumerate(zip(inputs, kinds, vectors)):
        values = vector.get("vector") if isinstance(vector, Mapping) else None
        if isinstance(text, str) and isinstance(kind, str) and isinstance(values, list):
            result.append((kind, text, values))
    return result


def _embedding_cross_configuration_pairs(
    runs: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[dict[str, Any]]:
    config_pairs = (
        ("baseline-embeddings.jsonl", "updated-embeddings.jsonl"),
        ("updated-embeddings.jsonl", "updated-embeddings-no-cleanup.jsonl"),
        ("updated-embeddings.jsonl", "updated-embeddings-no-gc-valid.jsonl"),
        ("updated-embeddings.jsonl", "updated-embeddings-no-clear.jsonl"),
    )
    paired = []
    for left_name, right_name in config_pairs:
        left_records = runs.get(left_name)
        right_records = runs.get(right_name)
        if left_records is None or right_records is None:
            continue

        def indexed(records: Sequence[Mapping[str, Any]]) -> dict[tuple[str, Any, int, str, str], Sequence[float]]:
            result = {}
            for record in records:
                scenario = record.get("scenario")
                iteration = record.get("iteration")
                for index, (kind, text, vector) in enumerate(_embedding_input_items(record)):
                    result[(str(scenario), iteration, index, kind, text)] = vector
            return result

        left = indexed(left_records)
        right = indexed(right_records)
        observations = []
        for key in sorted(set(left) & set(right), key=lambda item: (item[0], str(item[1]), item[2], item[3], item[4])):
            left_vector = left[key]
            right_vector = right[key]
            if len(left_vector) != len(right_vector):
                observations.append({"scenario": key[0], "iteration": key[1], "index": key[2],
                                     "input_kind": key[3], "dimensions_match": False,
                                     "cosine_similarity": None, "max_abs_distance": None,
                                     "exact_vector_match": False})
                continue
            dot = sum(float(a) * float(b) for a, b in zip(left_vector, right_vector))
            norm_left = math.sqrt(sum(float(value) * float(value) for value in left_vector))
            norm_right = math.sqrt(sum(float(value) * float(value) for value in right_vector))
            cosine = dot / (norm_left * norm_right) if norm_left and norm_right else None
            max_distance = max((abs(float(a) - float(b)) for a, b in zip(left_vector, right_vector)), default=0.0)
            observations.append({
                "scenario": key[0], "iteration": key[1], "index": key[2],
                "input_kind": key[3], "dimensions_match": True,
                "cosine_similarity": cosine, "max_abs_distance": max_distance,
                "exact_vector_match": list(left_vector) == list(right_vector),
            })
        paired.append({
            "left_configuration": left_name,
            "right_configuration": right_name,
            "identical_input_observations": len(observations),
            "dimension_matches": sum(item["dimensions_match"] for item in observations),
            "exact_vector_matches": sum(item["exact_vector_match"] for item in observations),
            "cosine_similarity": _stats([item["cosine_similarity"] for item in observations]),
            "max_abs_distance": _stats([item["max_abs_distance"] for item in observations]),
            "observations": observations,
        })
    return paired


def _messages(record: Mapping[str, Any]) -> Any:
    request = record.get("request")
    messages = request.get("messages") if isinstance(request, Mapping) else None
    return messages if isinstance(messages, list) else None


def _cache_pairs(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    appends = {record.get("iteration"): record for record in records if record.get("scenario") == "cache_append"}
    controls = {record.get("iteration"): record for record in records if record.get("scenario") == "cache_control"}
    pairs = []
    for iteration in sorted(set(appends) & set(controls), key=lambda item: str(item)):
        append = appends[iteration]
        control = controls[iteration]
        append_cache = append.get("cache_metadata")
        control_cache = control.get("cache_metadata")
        append_output = append.get("assistant_content")
        control_output = control.get("assistant_content")
        append_messages = _messages(append)
        control_messages = _messages(control)
        pairs.append({
            "iteration": iteration,
            "messages_identical": (
                append_messages == control_messages
                if append_messages is not None and control_messages is not None
                else None
            ),
            "sessions_distinct": append.get("session_id") != control.get("session_id"),
            "assistant_output_equal": (
                append_output == control_output
                if isinstance(append_output, str) and isinstance(control_output, str)
                else None
            ),
            "append_exact_match": append.get("expected_content_exact_match"),
            "control_exact_match": control.get("expected_content_exact_match"),
            "append_cached_tokens": _first_metric(append, {"cached_tokens", "cache_hit_tokens"}),
            "control_cached_tokens": _first_metric(control, {"cached_tokens", "cache_hit_tokens"}),
            "append_cache_status": _first_metric(append, {"cache_status"}),
            "control_cache_status": _first_metric(control, {"cache_status"}),
            "append_cache_metadata_present": bool(append_cache),
            "control_cache_metadata_present": bool(control_cache),
        })
    return pairs


def build_report(input_dir: Path) -> dict[str, Any]:
    input_dir = Path(input_dir)
    run_reports: dict[str, Any] = {}
    collected_requests = 0
    has_incomplete = False
    embedding_request_records: dict[str, list[Mapping[str, Any]]] = {}
    source_files: dict[str, Path] = {path.name: path for path in input_dir.glob("*.jsonl")}
    compressed_files = {path.name[:-3]: path for path in input_dir.glob("*.jsonl.gz")}
    duplicates = sorted(set(source_files) & set(compressed_files))
    if duplicates:
        raise ValueError("both plain and compressed benchmark files exist for: " + ", ".join(duplicates))
    source_files.update(compressed_files)
    for logical_name, path in sorted(source_files.items()):
        rows, malformed_lines = _read_jsonl(path)
        request_rows = [row for row in rows if row.get("record_type") == "request"]
        summary_rows = [row for row in rows if row.get("record_type") == "summary"]
        collected_requests += len(request_rows)
        file_complete = bool(summary_rows) and malformed_lines == 0
        scenario_records: dict[str, list[Mapping[str, Any]]] = {}
        for row in request_rows:
            scenario_records.setdefault(str(row.get("scenario", "unknown")), []).append(row)
        embedding_run = _is_embedding_run(request_rows)
        run_override = RUN_OVERRIDES.get(logical_name)
        diagnostic_only = logical_name in DIAGNOSTIC_ONLY_FILES
        if not file_complete and not diagnostic_only and not run_override:
            has_incomplete = True
        collection_state = "complete" if file_complete else "in_progress_or_partial"
        if run_override:
            collection_state = run_override["collection_state"]
        run_summary = {
            "label": request_rows[0].get("label") if request_rows else None,
            "model": request_rows[0].get("model") if request_rows else None,
            "schema": "embeddings" if embedding_run else "chat_completions",
            "collection_state": collection_state,
            "logical_filename": logical_name,
            "source_filename": path.name,
            "request_count": len(request_rows),
            "malformed_lines": malformed_lines,
            "diagnostic_only": diagnostic_only,
            "diagnostic_reason": DIAGNOSTIC_ONLY_FILES.get(logical_name),
            "manifest": EMBEDDING_CONFIGS.get(logical_name) if embedding_run else None,
            "collection_note": run_override.get("note") if run_override else None,
            "warmup": None,
            "scenarios": {},
            "cache_append_vs_fresh_control": _cache_pairs(request_rows),
            "server_summary_record": summary_rows[-1] if summary_rows else None,
        }
        if embedding_run:
            embedding_request_records[logical_name] = request_rows
            embedding_comparisons = summary_rows[-1].get("comparisons", []) if summary_rows else []
            if not isinstance(embedding_comparisons, list):
                embedding_comparisons = []
            embedding_comparisons = [item for item in embedding_comparisons if isinstance(item, Mapping)]
            warmup_rows = scenario_records.pop("warmup", [])
            warmup_comparisons = [item for item in embedding_comparisons if item.get("scenario") == "warmup"]
            run_summary["warmup"] = _embedding_scenario_summary(warmup_rows, warmup_comparisons)
            run_summary["scenarios"] = {
                scenario: _embedding_scenario_summary(
                    records,
                    [item for item in embedding_comparisons if item.get("scenario") == scenario],
                )
                for scenario, records in sorted(scenario_records.items())
            }
            run_summary["vector_comparisons"] = {
                "observations": len(embedding_comparisons),
                "cosine_similarity": _stats([item.get("cosine_similarity") for item in embedding_comparisons]),
                "max_abs_distance": _stats([item.get("max_abs_distance") for item in embedding_comparisons]),
                "within_reported_tolerance": sum(item.get("invariance_match") is True for item in embedding_comparisons),
                "failed_reported_tolerance": sum(item.get("invariance_match") is False for item in embedding_comparisons),
            }
        else:
            run_summary["warmup"] = _scenario_summary(scenario_records.pop("warmup", []))
            run_summary["scenarios"] = {
                scenario: _scenario_summary(records)
                for scenario, records in sorted(scenario_records.items())
            }
        run_reports[logical_name] = run_summary

    expected = {
        "baseline-gemma26.jsonl",
        "updated-gemma26.jsonl",
        "baseline-mellum.jsonl",
        "updated-mellum-default.jsonl",
        "baseline-gemma31.jsonl",
        "updated-gemma31.jsonl",
    }
    missing_expected = sorted(expected - set(run_reports))
    if missing_expected or PENDING_RUNS:
        has_incomplete = True
    return {
        "report_version": 1,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "collection_status": "in_progress" if has_incomplete else "complete",
        "input_directory": str(input_dir),
        "request_count": collected_requests,
        "pending_run_notes": list(PENDING_RUNS),
        "missing_expected_files": missing_expected,
        "environment": _optional_json(input_dir / "environment.json"),
        "current_server": _optional_json(input_dir / "current_server.json"),
        "run_provenance": _optional_json(input_dir / "runs.json"),
        "benchmark_manifest": {
            "implementation_commits": dict(IMPLEMENTATION_COMMITS),
            "embedding_configurations": dict(EMBEDDING_CONFIGS),
            "recorded_updated_server_commit": (
                (_optional_json(input_dir / "environment.json") or {}).get("updated_commit")
            ),
            "commit_scope_note": "JSONL request rows do not capture the server executable commit per request. environment.json records the initial updated server snapshot; later config runs must not be assigned a more specific process commit without separate evidence.",
            "data_exceptions": {
                "baseline-gemma31.jsonl": RUN_OVERRIDES["baseline-gemma31.jsonl"],
                "updated-embeddings-no-gc.jsonl": DIAGNOSTIC_ONLY_FILES["updated-embeddings-no-gc.jsonl"],
                "updated-mellum.jsonl": DIAGNOSTIC_ONLY_FILES["updated-mellum.jsonl"],
            },
            "embedding_same_input_configuration_pairs": _embedding_cross_configuration_pairs(embedding_request_records),
        },
        "interpretation": {
            "wall_and_token_statistics": "Per-scenario median/min/max use valid 2xx responses; HTTP/transport/invalid responses are counted as errors and excluded.",
            "functional_outputs": "Exact-output matches and tool-call responses are reported separately from latency statistics.",
            "warmups": "Warmup requests are reported separately and excluded from scenario metrics.",
            "memory": "OS process RSS is sampled before/after only. Native Metal highwater is not inferred from RSS.",
            "partial_files": "JSONL without a final summary row, or with malformed lines, is marked partial/in progress.",
            "embedding_vectors": "Embedding JSONL is summarized as vectors, dimensions, norms, token usage, and batch-vs-single cosine/max-distance comparisons; it is never interpreted as chat output or tool calls.",
            "embedding_pairs": "Cross-configuration vector comparisons only pair identical input text, scenario, iteration, and batch index. They report measured cosine and absolute distance; no direction-error claim is made absent such evidence.",
        },
        "runs": run_reports,
    }


def _optional_json(path: Path) -> Optional[dict[str, Any]]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("benchmarks/2026-10-22-m1-max"))
    parser.add_argument("--output", type=Path, help="summary JSON path (default: INPUT/summary.json)")
    args = parser.parse_args(argv)
    output = args.output or (args.input / "summary.json")
    try:
        report = build_report(args.input)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"could not summarize benchmark data: {error}", file=sys.stderr)
        return 2
    print(f"Wrote {output} ({report['request_count']} requests; {report['collection_status']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
