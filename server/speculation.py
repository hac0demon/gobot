"""Small, dependency-light helpers for speculative decoding configuration/stats."""

from __future__ import annotations

import importlib
import math
from numbers import Real
from typing import Any, Optional


DEFAULT_DRAFT_BLOCK_SIZE = 4
MIN_DRAFT_BLOCK_SIZE = 1
MAX_DRAFT_BLOCK_SIZE = 8


def resolve_draft_block_size(value: Any = None, *, default: int = DEFAULT_DRAFT_BLOCK_SIZE) -> int:
    """Resolve an optional requested block size, rejecting values outside 1..8."""
    requested = default if value is None else value
    if type(requested) is not int or not MIN_DRAFT_BLOCK_SIZE <= requested <= MAX_DRAFT_BLOCK_SIZE:
        raise ValueError(
            f"draft block size must be an integer from {MIN_DRAFT_BLOCK_SIZE} "
            f"through {MAX_DRAFT_BLOCK_SIZE}"
        )
    return requested


def _native_stats_helpers():
    """Load MLX-VLM's real counters only when a caller requests speculation stats."""
    try:
        module = importlib.import_module("mlx_vlm.speculative.utils")
    except ImportError:
        return None, None
    snapshot = getattr(module, "speculative_stats_snapshot", None)
    since = getattr(module, "speculative_stats_since", None)
    if not callable(snapshot) or not callable(since):
        return None, None
    return snapshot, since


def snapshot_speculation_stats(drafter: Any) -> Optional[tuple]:
    """Capture the installed MLX-VLM native MTP counters, or return None if unavailable."""
    snapshot_fn, _ = _native_stats_helpers()
    if snapshot_fn is None or drafter is None:
        return None
    try:
        snapshot = snapshot_fn(drafter)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return None
    if not isinstance(snapshot, (tuple, list)) or len(snapshot) != 3:
        return None
    if not _valid_counter_snapshot(snapshot):
        return None
    return tuple(snapshot)


def speculation_stats_since(drafter: Any, snapshot: Any) -> dict[str, Optional[float | int]]:
    """Return validated per-request native counters; unavailable data stays null."""
    result: dict[str, Optional[float | int]] = {
        "rounds": None,
        "accepted": None,
        "drafted": None,
        "acceptance_rate": None,
    }
    if drafter is None or snapshot is None:
        return result
    _, since_fn = _native_stats_helpers()
    if since_fn is None:
        return result
    try:
        counters = since_fn(drafter, snapshot)
    except (AttributeError, TypeError, ValueError, OverflowError):
        return result
    if not isinstance(counters, (tuple, list)) or len(counters) != 3:
        return result
    rounds, accepted, drafted = counters
    if not _valid_delta(rounds, accepted, drafted):
        return result
    result.update(rounds=int(rounds), accepted=int(accepted), drafted=int(drafted))
    if drafted > 0:
        result["acceptance_rate"] = float(accepted) / float(drafted)
    return result


def _valid_counter_snapshot(values: Any) -> bool:
    rounds, accepted, drafted = values
    return (
        _finite_number(rounds)
        and _finite_number(accepted)
        and _finite_number(drafted)
        and rounds >= 0
        and accepted >= 0
        and drafted >= 0
        and accepted <= drafted
        and float(rounds).is_integer()
        and float(drafted).is_integer()
    )


def _valid_delta(rounds: Any, accepted: Any, drafted: Any) -> bool:
    return (
        _finite_number(rounds)
        and _finite_number(accepted)
        and _finite_number(drafted)
        and rounds > 0
        and accepted >= 0
        and drafted >= 0
        and accepted <= drafted
        and float(rounds).is_integer()
        and float(accepted).is_integer()
        and float(drafted).is_integer()
    )


def _finite_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(float(value))
