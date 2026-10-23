"""Parser for Qwen's explicit native XML-like tool-call format.

This module is intentionally standalone so server adapters and protocol tests
can use it without loading MLX or the FastAPI server.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import bisect
import json
import math
import re
import uuid
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class QwenParsedAssistant:
    content: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    reasoning: Optional[str] = None
    finish_reason: str = "stop"
    errors: List[str] = field(default_factory=list)


_TOOL_OPEN = "<tool_call>"
_TOOL_CLOSE = "</tool_call>"
_FUNCTION_CLOSE = "</function>"
_PARAMETER_CLOSE = "</parameter>"
_REASONING_CHANNEL_RE = re.compile(
    r"<\|channel\|>(?:thought|analysis|reasoning)(?=\s|$)", re.IGNORECASE
)
_OLD_REASONING_CHANNEL_RE = re.compile(
    r"<\|channel>(?:thought|analysis|reasoning)(?=\s|$)", re.IGNORECASE
)


def parse_qwen_output(
    text: str, schemas: Optional[Mapping[str, Any]] = None
) -> QwenParsedAssistant:
    """Parse complete Qwen calls; malformed or protected markup stays visible.

    ``schemas`` maps function names to parameter schemas, OpenAI function
    definitions, or tool definitions. Without a schema, scalar values remain
    strings while valid objects and arrays are retained as structured JSON.
    """
    schemas = schemas or {}
    opaque_calls: List[Tuple[int, int]] = []
    calls: List[Dict[str, Any]] = []
    errors: List[str] = []
    visible: List[str] = []
    pos = 0

    while pos < len(text):
        start = text.find(_TOOL_OPEN, pos)
        if start < 0:
            visible.append(text[pos:])
            break
        scan_text = _mask_ranges(text, opaque_calls)
        protected = _protected_ranges(scan_text)
        protected_starts = [range_start for range_start, _ in protected]
        if _is_protected(start, protected, protected_starts) or _is_example_prefix(scan_text, start):
            marker_end = start + len(_TOOL_OPEN)
            visible.append(text[pos:marker_end])
            pos = marker_end
            continue

        visible.append(text[pos:start])
        body_start = start + len(_TOOL_OPEN)
        close_at = text.find(_TOOL_CLOSE, body_start)
        if close_at < 0:
            visible.append(text[start:])
            errors.append("incomplete Qwen tool call")
            break

        block_end = close_at + len(_TOOL_CLOSE)
        parsed = _parse_function(text[body_start:close_at], schemas)
        if parsed is None:
            visible.append(text[start:block_end])
            errors.append("malformed or ambiguous Qwen tool call")
        else:
            calls.append(parsed)
            opaque_calls.append((start, block_end))
        pos = block_end

    return QwenParsedAssistant(
        content="".join(visible).strip(),
        tool_calls=calls,
        finish_reason="tool_calls" if calls else "stop",
        errors=errors,
    )


def _parse_function(body: str, schemas: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    i = _skip_space(body, 0)
    prefix = "<function="
    if not body.startswith(prefix, i):
        return None
    name_start = i + len(prefix)
    name_end = body.find(">", name_start)
    if name_end <= name_start:
        return None
    name = body[name_start:name_end]
    if not _valid_name(name):
        return None
    i, ok = _consume_line_break(body, name_end + 1)
    if not ok:
        return None

    properties = _schema_properties(schemas.get(name))
    arguments: Dict[str, Any] = {}
    seen = set()

    while True:
        i = _skip_space(body, i)
        if body.startswith(_FUNCTION_CLOSE, i):
            i += len(_FUNCTION_CLOSE)
            if _skip_space(body, i) != len(body):
                return None
            encoded = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
            return {
                "id": "call_" + uuid.uuid4().hex,
                "type": "function",
                "function": {"name": name, "arguments": encoded},
            }

        prefix = "<parameter="
        if not body.startswith(prefix, i):
            return None
        parameter_start = i + len(prefix)
        parameter_end = body.find(">", parameter_start)
        if parameter_end <= parameter_start:
            return None
        parameter = body[parameter_start:parameter_end]
        if not _valid_name(parameter) or parameter in seen:
            return None
        seen.add(parameter)
        i, ok = _consume_line_break(body, parameter_end + 1)
        if not ok:
            return None

        value_end = body.find(_PARAMETER_CLOSE, i)
        if value_end < 0:
            return None
        raw_value = body[i:value_end]
        if any(
            marker in raw_value
            for marker in ("<parameter=", "<function=", _FUNCTION_CLOSE, _TOOL_OPEN)
        ):
            return None
        value = _remove_framing_line_break(raw_value)
        parsed, ok = _typed_value(value, _schema_types(properties.get(parameter)))
        if not ok:
            return None
        arguments[parameter] = parsed

        i = value_end + len(_PARAMETER_CLOSE)
        if i < len(body) and not _is_space(body[i]) and not body.startswith(_FUNCTION_CLOSE, i) and not body.startswith("<parameter=", i):
            return None


def _schema_properties(raw: Any) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        return {}
    root: Mapping[str, Any] = raw
    function = root.get("function")
    if isinstance(function, Mapping):
        root = function
    parameters = root.get("parameters")
    if isinstance(parameters, Mapping):
        root = parameters
    properties = root.get("properties")
    return properties if isinstance(properties, Mapping) else {}


def _schema_types(raw: Any, depth: int = 0) -> List[str]:
    if depth > 128 or not isinstance(raw, Mapping):
        return []
    names: List[str] = []
    schema_type = raw.get("type")
    if isinstance(schema_type, str):
        names.append(schema_type)
    elif isinstance(schema_type, Sequence) and not isinstance(schema_type, (str, bytes)):
        names.extend(item for item in schema_type if isinstance(item, str))
    for key in ("oneOf", "anyOf"):
        alternatives = raw.get(key, ())
        if isinstance(alternatives, Sequence) and not isinstance(alternatives, (str, bytes)):
            for alternative in alternatives:
                names.extend(_schema_types(alternative, depth + 1))
    return list(dict.fromkeys(names))


def _typed_value(value: str, schema_types: Sequence[str]) -> Tuple[Any, bool]:
    stripped = value.strip()
    has_string = "string" in schema_types
    has_null = "null" in schema_types
    if (has_string and not (stripped == "null" and has_null)) or list(schema_types) == ["string"]:
        return value, True
    if not schema_types and not stripped.startswith(("{", "[")):
        return value, True
    if not stripped:
        return None, False

    decoded, valid = _strict_json_value(stripped)
    if not valid:
        return None, False
    if not schema_types:
        return decoded, isinstance(decoded, (dict, list))
    for schema_type in schema_types:
        if _matches_type(decoded, stripped, schema_type):
            return decoded, True
    return None, False


def _matches_type(value: Any, raw: str, schema_type: str) -> bool:
    if schema_type == "object":
        return isinstance(value, dict)
    if schema_type == "array":
        return isinstance(value, list)
    if schema_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool) and re.fullmatch(r"-?(?:0|[1-9][0-9]*)", raw) is not None
    if schema_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if schema_type == "boolean":
        return type(value) is bool
    if schema_type == "null":
        return value is None and raw == "null"
    return False


def _strict_json_value(raw: str) -> Tuple[Any, bool]:
    if not _within_nesting_limit(raw):
        return None, False

    def object_no_duplicates(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate object key")
            result[key] = value
        return result

    def reject_constant(_value: str) -> None:
        raise ValueError("non-standard JSON constant")

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("non-finite JSON number")
        return number

    try:
        value = json.loads(
            raw,
            object_pairs_hook=object_no_duplicates,
            parse_constant=reject_constant,
            parse_float=finite_float,
        )
        # Keep serialization canonical even if a future decoder path admits a
        # non-finite number nested in a container.
        json.dumps(value, allow_nan=False)
        return value, True
    except (json.JSONDecodeError, ValueError, RecursionError):
        return None, False


def _within_nesting_limit(raw: str, limit: int = 128) -> bool:
    depth = 0
    in_string = False
    escaped = False
    for char in raw:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
            if depth > limit:
                return False
        elif char in "]}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0 and not in_string


def _mask_ranges(text: str, ranges: Sequence[Tuple[int, int]]) -> str:
    if not ranges:
        return text
    chars = list(text)
    for start, end in ranges:
        for index in range(start, end):
            if chars[index] not in "\r\n":
                chars[index] = " "
    return "".join(chars)


def _protected_ranges(text: str) -> List[Tuple[int, int]]:
    ranges: List[Tuple[int, int]] = []
    in_fence = False
    in_inline = False
    markdown_start = -1
    i = 0
    while i < len(text):
        fence = text[i : i + 3]
        if not in_inline and fence in ("```", "~~~"):
            if in_fence:
                ranges.append((markdown_start, i + 3))
                markdown_start = -1
            else:
                markdown_start = i
            in_fence = not in_fence
            i += 3
            continue
        if not in_fence and text[i] == "`" and (i == 0 or text[i - 1] != "\\"):
            if in_inline:
                ranges.append((markdown_start, i + 1))
                markdown_start = -1
            else:
                markdown_start = i
            in_inline = not in_inline
        i += 1
    if markdown_start >= 0:
        ranges.append((markdown_start, len(text)))

    for match in re.finditer(r"<think>", text):
        close = text.find("</think>", match.end())
        ranges.append((match.start(), len(text) if close < 0 else close + len("</think>")))

    for pattern, close_marker in ((_REASONING_CHANNEL_RE, "<|channel|>"), (_OLD_REASONING_CHANNEL_RE, "<channel|>")):
        for match in pattern.finditer(text):
            close = text.find(close_marker, match.end())
            ranges.append((match.start(), len(text) if close < 0 else close + len(close_marker)))

    merged: List[Tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _is_protected(pos: int, ranges: Sequence[Tuple[int, int]], starts: Sequence[int]) -> bool:
    index = bisect.bisect_right(starts, pos) - 1
    return index >= 0 and pos < ranges[index][1]


def _is_example_prefix(text: str, pos: int) -> bool:
    line_start = text.rfind("\n", 0, pos) + 1
    current = text[line_start:pos].lower()
    if "example" in current or "for instance" in current:
        return True
    previous_end = line_start - 1
    if previous_end < 0:
        return False
    previous_start = text.rfind("\n", 0, previous_end) + 1
    previous = text[previous_start:previous_end].lower()
    return "example" in previous or "for instance" in previous


def _valid_name(value: str) -> bool:
    if not value:
        return False
    first = value[0]
    if not (first == "_" or first.isalpha()):
        return False
    return all(char in "_.:-" or char.isalpha() or char.isdigit() for char in value[1:])


def _skip_space(text: str, pos: int) -> int:
    while pos < len(text) and _is_space(text[pos]):
        pos += 1
    return pos


def _is_space(char: str) -> bool:
    return char in " \t\r\n"


def _consume_line_break(text: str, pos: int) -> Tuple[int, bool]:
    if text.startswith("\r\n", pos):
        return pos + 2, True
    if pos < len(text) and text[pos] in "\r\n":
        return pos + 1, True
    return pos, False


def _remove_framing_line_break(value: str) -> str:
    if value.endswith("\r\n"):
        return value[:-2]
    if value.endswith(("\n", "\r")):
        return value[:-1]
    return value
