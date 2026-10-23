"""Pure request/response protocol helpers for the local inference server."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ParsedAssistant:
    content: str
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    reasoning: Optional[str] = None
    finish_reason: str = "stop"
    errors: List[str] = field(default_factory=list)


def normalize_messages(messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], bool]:
    """Keep protocol fields intact while converting string content for mlx-vlm."""
    result = []
    has_image = False
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("each message must be an object")
        role = message.get("role")
        if not isinstance(role, str) or not role.strip():
            raise ValueError("each message must include a non-empty role")
        normalized = dict(message)
        content = message.get("content", "")
        if isinstance(content, str):
            normalized["content"] = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            if any(not isinstance(part, dict) for part in content):
                raise ValueError("message content parts must be objects")
            normalized["content"] = list(content)
            has_image = has_image or any(
                isinstance(part, dict) and part.get("type") in ("image", "image_url")
                for part in content
            )
        elif content is None:
            normalized["content"] = []
        else:
            raise ValueError("message content must be a string, array, or null")
        result.append(normalized)
    return result, has_image


def template_messages(messages: List[Dict[str, Any]], family: str) -> List[Dict[str, Any]]:
    """Adapt known template argument types while retaining protocol metadata."""
    if not family.lower().startswith("gemma"):
        return messages
    result = []
    for message in messages:
        copied = dict(message)
        calls = message.get("tool_calls")
        if isinstance(calls, list):
            normalized_calls = []
            for call in calls:
                copied_call = dict(call) if isinstance(call, dict) else call
                if isinstance(copied_call, dict) and isinstance(copied_call.get("function"), dict):
                    function = dict(copied_call["function"])
                    arguments = function.get("arguments", "{}")
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("Gemma tool call arguments must decode to an object")
                    function["arguments"] = arguments
                    copied_call["function"] = function
                normalized_calls.append(copied_call)
            copied["tool_calls"] = normalized_calls
        result.append(copied)
    return result


class _NativeValueParser:
    """Parser for Gemma's constrained object syntax; never evaluates code."""
    def __init__(self, source: str):
        self.source = source
        self.i = 0

    def parse(self) -> Any:
        value = self.value()
        self.ws()
        if self.i != len(self.source):
            raise ValueError("trailing characters")
        return value

    def ws(self) -> None:
        while self.i < len(self.source) and self.source[self.i].isspace():
            self.i += 1

    def value(self) -> Any:
        self.ws()
        if self.i >= len(self.source):
            raise ValueError("missing value")
        if self.source.startswith('<|"|>', self.i):
            return self.string()
        ch = self.source[self.i]
        if ch == "{": return self.object()
        if ch == "[": return self.array()
        if ch in "'\"": return self.string()
        for literal, value in (("true", True), ("false", False), ("null", None)):
            if self.source.startswith(literal, self.i):
                self.i += len(literal)
                return value
        match = re.match(r"-?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?", self.source[self.i:])
        if match:
            raw = match.group(0)
            self.i += len(raw)
            return float(raw) if any(c in raw for c in ".eE") else int(raw)
        raise ValueError("unsupported value")

    def string(self) -> str:
        marker = '<|"|>'
        if self.source.startswith(marker, self.i):
            self.i += len(marker)
            end = self.source.find(marker, self.i)
            if end < 0:
                raise ValueError("unterminated Gemma string marker")
            value = self.source[self.i:end]
            self.i = end + len(marker)
            return value
        quote = self.source[self.i]
        start = self.i
        self.i += 1
        escaped = False
        while self.i < len(self.source):
            ch = self.source[self.i]
            self.i += 1
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == quote:
                raw = self.source[start:self.i]
                if quote == '"':
                    return json.loads(raw)
                # Decode the small string escape set without Python evaluation or
                # unicode_escape's corruption of non-ASCII characters.
                body = raw[1:-1]
                out = []
                j = 0
                escapes = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f",
                           "\\": "\\", "'": "'", '"': '"', "/": "/"}
                while j < len(body):
                    if body[j] != "\\":
                        out.append(body[j])
                        j += 1
                        continue
                    j += 1
                    if j >= len(body):
                        raise ValueError("invalid string escape")
                    escape = body[j]
                    if escape == "u":
                        digits = body[j + 1:j + 5]
                        if len(digits) != 4:
                            raise ValueError("invalid unicode escape")
                        out.append(chr(int(digits, 16)))
                        j += 5
                    elif escape in escapes:
                        out.append(escapes[escape])
                        j += 1
                    else:
                        raise ValueError("unsupported string escape")
                return "".join(out)
        raise ValueError("unterminated string")

    def key(self) -> str:
        self.ws()
        if self.source.startswith('<|"|>', self.i):
            return self.string()
        if self.i < len(self.source) and self.source[self.i] in "'\"":
            return self.string()
        match = re.match(r"[A-Za-z_$][\w$.-]*", self.source[self.i:])
        if not match:
            raise ValueError("invalid object key")
        self.i += len(match.group(0))
        return match.group(0)

    def object(self) -> Dict[str, Any]:
        self.i += 1
        out = {}
        self.ws()
        if self.i < len(self.source) and self.source[self.i] == "}":
            self.i += 1
            return out
        while True:
            key = self.key()
            self.ws()
            if self.i >= len(self.source) or self.source[self.i] != ":":
                raise ValueError("expected colon")
            self.i += 1
            out[key] = self.value()
            self.ws()
            if self.i < len(self.source) and self.source[self.i] == "}":
                self.i += 1
                return out
            if self.i >= len(self.source) or self.source[self.i] != ",":
                raise ValueError("expected comma")
            self.i += 1

    def array(self) -> List[Any]:
        self.i += 1
        out = []
        self.ws()
        if self.i < len(self.source) and self.source[self.i] == "]":
            self.i += 1
            return out
        while True:
            out.append(self.value())
            self.ws()
            if self.i < len(self.source) and self.source[self.i] == "]":
                self.i += 1
                return out
            if self.i >= len(self.source) or self.source[self.i] != ",":
                raise ValueError("expected comma")
            self.i += 1


def _balanced_object_end(text: str, start: int) -> Optional[int]:
    depth = 0
    quote = None
    gemma_string = False
    escaped = False
    i = start
    while i < len(text):
        if text.startswith('<|"|>', i):
            gemma_string = not gemma_string
            i += len('<|"|>')
            continue
        if gemma_string:
            i += 1
            continue
        ch = text[i]
        if quote:
            if escaped: escaped = False
            elif ch == "\\": escaped = True
            elif ch == quote: quote = None
            i += 1
            continue
        if ch in "'\"": quote = ch
        elif ch == "{": depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0: return i + 1
        i += 1
    return None


def _tool_call(name: str, arguments: Any, call_id: Optional[str] = None) -> Dict[str, Any]:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("tool name is missing")
    if not isinstance(arguments, dict):
        raise ValueError("tool arguments must be an object")
    return {"id": call_id or "call_" + uuid.uuid4().hex, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))}}


def _parse_call_object(raw: str) -> Dict[str, Any]:
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("tool call must be an object")
    fn = data.get("function")
    if isinstance(fn, dict):
        name = fn.get("name")
        if "arguments" not in fn and "arguments" not in data:
            raise ValueError("tool arguments are missing")
        args = fn.get("arguments", data.get("arguments"))
        call_id = data.get("id")
    else:
        name = data.get("name") or data.get("function")
        if "arguments" not in data and "parameters" not in data:
            raise ValueError("tool arguments are missing")
        args = data.get("arguments", data.get("parameters"))
        call_id = data.get("id")
    if isinstance(args, str):
        args = json.loads(args)
    return _tool_call(name, args, call_id)


def parse_model_output(text: str, family: str = "generic", max_tokens: Optional[int] = None,
                       generated_tokens: Optional[int] = None,
                       finish_reason: Optional[str] = None) -> ParsedAssistant:
    """Parse complete Gemma/Mellum/Hermes calls; malformed calls stay visible as errors."""
    calls: List[Dict[str, Any]] = []
    errors: List[str] = []
    consumed_spans = []
    reasoning_parts = []
    native = family.lower().startswith("gemma")
    gemma_start = re.compile(r"<\|tool_call>\s*call:(?:gobot:)?([\w.:-]+)\s*")
    cursor = 0
    while cursor < len(text):
        # Skip fenced and inline Markdown code before considering protocol tokens.
        if text.startswith("```", cursor):
            close = text.find("```", cursor + 3)
            cursor = len(text) if close < 0 else close + 3
            continue
        if text[cursor] == "`":
            tick_count = len(text[cursor:]) - len(text[cursor:].lstrip("`"))
            delimiter = "`" * tick_count
            close = text.find(delimiter, cursor + tick_count)
            cursor = len(text) if close < 0 else close + tick_count
            continue

        # Consume reasoning regions before tool markers. A tool-like example in
        # reasoning is never considered a call; markers inside a call argument
        # are protected because the call payload is consumed as one region below.
        reason_match = None
        for pattern in (
            r"<\|channel>thought\s*([\s\S]*?)\s*<channel\|>",
            r"<think>([\s\S]*?)</think>",
            r"<\|channel\|>analysis\s*([\s\S]*?)(?=<\|channel\||$)",
        ):
            reason_match = re.match(pattern, text[cursor:])
            if reason_match:
                break
        if reason_match:
            end = cursor + reason_match.end()
            consumed_spans.append((cursor, end))
            if reason_match.group(1).strip():
                reasoning_parts.append(reason_match.group(1).strip())
            cursor = end
            continue

        # Channel labels outside reasoning are protocol controls only when
        # they occur at top level. Markdown examples and tool payload strings
        # are skipped/consumed before reaching this branch.
        channel_match = re.match(r"<\|channel\|>[^\s]+\s*", text[cursor:])
        if channel_match:
            end = cursor + channel_match.end()
            consumed_spans.append((cursor, end))
            cursor = end
            continue

        if native and text.startswith("<|tool_call>", cursor):
            match = gemma_start.match(text, cursor)
            if not match:
                errors.append("incomplete Gemma tool call")
                cursor = len(text)
                continue
            brace = match.end()
            if brace >= len(text) or text[brace] != "{":
                errors.append("Gemma tool call arguments must start immediately with an object")
                cursor = len(text)
                continue
            object_end = _balanced_object_end(text, brace)
            close = re.match(r"\s*<tool_call\|>", text[object_end:] if object_end is not None else "")
            if object_end is None or close is None:
                errors.append("incomplete Gemma tool call payload")
                cursor = object_end or len(text)
                continue
            span_end = object_end + close.end()
            try:
                args = _NativeValueParser(text[brace:object_end]).parse()
                calls.append(_tool_call(match.group(1).split(":")[-1], args))
                consumed_spans.append((cursor, span_end))
            except (ValueError, TypeError) as exc:
                errors.append("invalid Gemma tool arguments: " + str(exc))
            cursor = span_end
            continue

        if text.startswith("<tool_call>", cursor):
            body_start = cursor + len("<tool_call>")
            while body_start < len(text) and text[body_start].isspace():
                body_start += 1
            object_end = _balanced_object_end(text, body_start) if body_start < len(text) and text[body_start] == "{" else None
            close = re.match(r"\s*</tool_call>", text[object_end:] if object_end is not None else "")
            if object_end is None or close is None:
                errors.append("incomplete tagged tool call")
                cursor = object_end or len(text)
                continue
            span_end = object_end + close.end()
            try:
                calls.append(_parse_call_object(text[body_start:object_end]))
                consumed_spans.append((cursor, span_end))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                errors.append("invalid tagged tool call: " + str(exc))
            cursor = span_end
            continue
        cursor += 1

    # Remove accepted calls and reasoning in one offset-safe pass. Invalid calls
    # and code examples remain visible in the returned content.
    cleaned_parts = []
    cursor = 0
    for start, end in sorted(consumed_spans):
        if start < cursor:
            continue
        cleaned_parts.append(text[cursor:start])
        cursor = end
    cleaned_parts.append(text[cursor:])
    cleaned = "".join(cleaned_parts)
    cleaned = cleaned.strip()
    reason = "\n".join(part for part in reasoning_parts if part) or None
    finish = "tool_calls" if calls else "stop"
    if not calls and finish_reason in ("stop", "length"):
        finish = finish_reason
    elif not calls and max_tokens is not None and generated_tokens is not None and generated_tokens >= max_tokens:
        finish = "length"
    return ParsedAssistant(cleaned, calls, reason, finish, errors)


def model_capabilities(config: Dict[str, Any]) -> Dict[str, Any]:
    """Expose declared backend/model features; absent optimizations stay disabled."""
    speculation = config.get("speculation")
    if speculation is None:
        speculation = config.get("draft_kind", "dflash" if config.get("draft_model") else "none")
    return {
        "family": config.get("family", "unknown"),
        "backend": config.get("backend", "mlx_vlm"),
        "vision": bool(config.get("vision", False)),
        "tool_call_parser": config.get("tool_call_parser", "generic"),
        "speculation_configured": speculation,
        "prompt_cache": bool(config.get("prompt_cache", False)),
    }


def thinking_enabled(value: Any, default: Optional[bool] = None) -> Optional[bool]:
    """Normalize common API thinking controls to a template enable flag."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, dict):
        if isinstance(value.get("enabled"), bool):
            return value["enabled"]
        mode = value.get("type") or value.get("mode")
        if isinstance(mode, str):
            value = mode
        elif isinstance(value.get("budget_tokens"), (int, float)) and value["budget_tokens"] > 0:
            return True
        else:
            return default
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("off", "false", "disabled", "none", "0"):
            return False
        if normalized in ("on", "true", "enabled", "high", "medium", "low", "1"):
            return True
    return default
