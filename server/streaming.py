"""Bounded handoff and conservative protocol gating for generation streams."""
from __future__ import annotations

import asyncio
import queue
import re
import threading
from typing import Any, Callable, Optional


class ChannelClosed(Exception):
    """Raised by the async consumer after close and after queued items drain."""


class BoundedTokenChannel:
    """Thread-safe bounded producer channel that stops waiting on cancellation."""

    def __init__(self, capacity: int = 16):
        self._queue: queue.Queue[Any] = queue.Queue(maxsize=max(1, capacity))
        self._closed = threading.Event()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._wakeup: Optional[asyncio.Event] = None

    def bind_asyncio(self, loop: asyncio.AbstractEventLoop) -> None:
        """Attach a loop-owned wakeup before starting the producer thread."""
        self._loop = loop
        self._wakeup = asyncio.Event()
        if self._closed.is_set() or not self._queue.empty():
            self._wakeup.set()

    def _signal_async_consumer(self) -> None:
        loop, wakeup = self._loop, self._wakeup
        if loop is None or wakeup is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(wakeup.set)
        except RuntimeError:
            # The HTTP stream may have been torn down while a native producer
            # was finishing its final callback.
            pass

    def close(self) -> None:
        self._closed.set()
        self._signal_async_consumer()

    def put(self, value: Any, cancelled: Optional[Callable[[], bool]] = None) -> bool:
        while not self._closed.is_set() and (cancelled is None or not cancelled()):
            try:
                self._queue.put(value, timeout=0.05)
                self._signal_async_consumer()
                return True
            except queue.Full:
                continue
        return False

    def get(self, timeout: float = 0.1) -> Any:
        return self._queue.get(timeout=timeout)

    def get_nowait(self) -> Any:
        return self._queue.get_nowait()

    async def get_async(self) -> Any:
        """Wait without occupying a thread, draining FIFO items before close."""
        if self._wakeup is None:
            raise RuntimeError("async token channel must be bound before use")
        while True:
            try:
                return self._queue.get_nowait()
            except queue.Empty:
                pass
            if self._closed.is_set():
                raise ChannelClosed

            # Clear then recheck to avoid losing a producer notification that
            # races with Event.clear(). A later put will set the event again.
            self._wakeup.clear()
            try:
                return self._queue.get_nowait()
            except queue.Empty:
                pass
            if self._closed.is_set():
                raise ChannelClosed
            await self._wakeup.wait()

    def empty(self) -> bool:
        return self._queue.empty()


class IncrementalProtocolFilter:
    """Incrementally expose plain text while withholding protocol regions.

    Recognized reasoning is buffered separately until its close marker. Tool
    syntax stays opaque until canonical final parsing validates it. Markdown
    code is emitted literally and protects protocol-looking examples.
    """

    _tool_openers = ("<|tool_call>", "<tool_call>")

    def __init__(self, family: str = "generic", reasoning_prefilled: bool = False):
        self.family = (family or "generic").lower()
        self.pending = ""
        self.mode = "plain"
        self.reason_close = ""
        self.preserve_reason_close = False
        self.reasoning = ""
        self.emitted = ""
        self.emitted_reasoning = ""
        self.visible_started = False
        self.trailing = ""
        self.code_delimiter = ""
        self.code_fenced = False
        self.opaque = False
        self.reason_openers = ("<think>", "<|channel>thought", "<|channel|>analysis")
        if self.family.startswith("qwen"):
            self.reason_openers += ("<|channel|>thought", "<|channel|>reasoning")
        self.prefix_markers = self.reason_openers + self._tool_openers + ("<|channel",)
        if reasoning_prefilled and self.family.startswith("gemma"):
            self.mode = "reasoning"
            self.reason_close = "<channel|>"
        elif reasoning_prefilled and self.family.startswith("qwen"):
            self.mode = "reasoning"
            self.reason_close = "</think>"

    def _visible(self, text: str, final: bool = False) -> str:
        if not text:
            return ""
        if not self.visible_started:
            text = text.lstrip()
            if not text:
                return ""
            self.visible_started = True
        text = self.trailing + text
        self.trailing = ""
        if not final:
            stripped = text.rstrip()
            self.trailing = text[len(stripped):]
            text = stripped
        self.emitted += text
        return text

    @staticmethod
    def _prefix_of_any(value: str, markers) -> bool:
        return any(marker.startswith(value) for marker in markers)

    @staticmethod
    def _markdown_opening(text: str, pos: int, fence_line: bool) -> tuple[str, int, bool] | None:
        char = text[pos]
        if char == "`":
            end = pos
            while end < len(text) and text[end] == "`":
                end += 1
            if end == len(text):
                return None  # the run may continue in the next model fragment
            count = end - pos
            return ("`" * count), count, count >= 3 and fence_line
        if char == "~" and text.startswith("~~~", pos):
            end = pos + 3
            while end < len(text) and text[end] == "~":
                end += 1
            if end == len(text):
                return None  # wait until the complete delimiter run is known
            if not fence_line:
                return None
            return ("~" * (end - pos)), end - pos, True
        return None

    def _is_fence_line_start(self, pos: int) -> bool:
        prior = self.emitted + self.trailing + self.pending[:pos]
        line = prior.rsplit("\n", 1)[-1]
        return len(line) <= 3 and not line.strip(" ")

    @staticmethod
    def _markdown_close(text: str, delimiter: str, fenced: bool) -> tuple[int, int] | None:
        char, width = delimiter[0], len(delimiter)
        if not fenced:
            pos = 0
            while pos < len(text):
                if text[pos] != char:
                    pos += 1
                    continue
                end = pos
                while end < len(text) and text[end] == char:
                    end += 1
                if end - pos == width:
                    return pos, end
                pos = end
            return None
        line = 0
        while line < len(text):
            line_end = text.find("\n", line)
            next_line = len(text) if line_end < 0 else line_end + 1
            # An incomplete final line may still receive more delimiter bytes.
            if line_end < 0 and next_line == len(text) and not text.endswith("\n"):
                pass
            pos = line
            while pos < next_line and pos - line < 3 and text[pos] == " ":
                pos += 1
            end = pos
            while end < next_line and text[end] == char:
                end += 1
            if end - pos >= width and text[end:next_line].strip(" \t\r\n") == "":
                if line_end < 0 and not text.endswith("\n"):
                    return None
                return line, next_line
            line = next_line
        return None

    @staticmethod
    def _suffix_prefix_length(text: str, marker: str) -> int:
        for length in range(min(len(text), len(marker)), 0, -1):
            if marker.startswith(text[-length:]):
                return length
        return 0

    def _reason_opening(self) -> tuple[str, str] | None:
        if self.pending.startswith("<think>"):
            return "<think>", "</think>"
        if self.pending.startswith("<|channel"):
            match = re.match(r"<\|channel(\|?)>([^\s<>]+)\s+", self.pending, re.IGNORECASE)
            if match is None:
                return None
            delimiter, label = match.group(1), match.group(2).lower()
            if label not in ("thought", "analysis", "reasoning"):
                return None
            if delimiter:
                if label == "analysis" or (self.family.startswith("qwen") and label in ("thought", "reasoning")):
                    return match.group(0), "<|channel|>"
                return None
            if label == "thought":
                return match.group(0), "<channel|>"
        return None

    def push(self, fragment: str) -> dict[str, str]:
        if self.opaque:
            return {"content": "", "reasoning": ""}
        self.pending += fragment or ""
        content_parts = []
        reasoning_parts = []
        while self.pending and not self.opaque:
            if self.mode == "reasoning":
                close = self.pending.find(self.reason_close)
                if close < 0:
                    keep = self._suffix_prefix_length(self.pending, self.reason_close)
                    body_end = len(self.pending) - keep
                    self.reasoning += self.pending[:body_end]
                    self.pending = self.pending[body_end:]
                    break
                self.reasoning += self.pending[:close]
                if self.preserve_reason_close:
                    self.pending = self.pending[close:]
                else:
                    self.pending = self.pending[close + len(self.reason_close):]
                reasoning = self.reasoning.strip()
                if reasoning:
                    reasoning_parts.append(reasoning)
                    self.emitted_reasoning += ("\n" if self.emitted_reasoning else "") + reasoning
                self.reasoning = ""
                self.mode = "plain"
                self.reason_close = ""
                self.preserve_reason_close = False
                continue

            if self.code_delimiter:
                close = self._markdown_close(self.pending, self.code_delimiter, self.code_fenced)
                if close is None:
                    if self.code_fenced:
                        # Keep the final partial line so a split closing fence is
                        # recognized only after its run and trailing whitespace arrive.
                        body_end = self.pending.rfind("\n") + 1
                    else:
                        run_start = len(self.pending)
                        while run_start > 0 and self.pending[run_start - 1] == self.code_delimiter[0]:
                            run_start -= 1
                        body_end = run_start
                    safe = self._visible(self.pending[:body_end], final=True)
                    if safe:
                        content_parts.append(safe)
                    self.pending = self.pending[body_end:]
                    break
                _, boundary = close
                safe = self._visible(self.pending[:boundary], final=True)
                if safe:
                    content_parts.append(safe)
                self.pending = self.pending[boundary:]
                self.code_delimiter = ""
                self.code_fenced = False
                continue

            # Walk every byte of plain text so a markdown opener before an
            # angle marker protects the whole code span, even in one fragment.
            markdown_pos = -1
            for i, char in enumerate(self.pending):
                if char == "`":
                    markdown_pos = i
                    break
                if char == "~" and self._is_fence_line_start(i):
                    run_end = i
                    while run_end < len(self.pending) and self.pending[run_end] == "~":
                        run_end += 1
                    if run_end - i >= 3 or run_end == len(self.pending):
                        markdown_pos = i
                        break
            marker_pos = self.pending.find("<")
            if markdown_pos >= 0 and (marker_pos < 0 or markdown_pos <= marker_pos):
                opening = self._markdown_opening(
                    self.pending, markdown_pos, self._is_fence_line_start(markdown_pos)
                )
                if opening is None:
                    safe = self._visible(self.pending[:markdown_pos])
                    if safe:
                        content_parts.append(safe)
                    self.pending = self.pending[markdown_pos:]
                    break
                delimiter, width, fenced = opening
                safe = self._visible(self.pending[:markdown_pos + width], final=True)
                if safe:
                    content_parts.append(safe)
                self.pending = self.pending[markdown_pos + width:]
                self.code_delimiter = delimiter
                self.code_fenced = fenced
                continue

            if marker_pos > 0:
                safe = self._visible(self.pending[:marker_pos])
                if safe:
                    content_parts.append(safe)
                self.pending = self.pending[marker_pos:]
                continue

            if marker_pos == 0:
                opening = self._reason_opening()
                if opening is not None:
                    marker, close = opening
                    self.pending = self.pending[len(marker):]
                    self.mode = "reasoning"
                    self.reason_close = close
                    self.preserve_reason_close = close == "<|channel|>"
                    continue
                if self.pending.startswith(self._tool_openers):
                    self.opaque = True
                    self.pending = ""
                    break
                if self.pending.startswith("<|channel"):
                    channel_start = re.match(r"<\|channel(?:\|)?>(.*)", self.pending, re.IGNORECASE)
                    channel = re.match(r"<\|channel(?:\|)?>([^\s<>]+)\s+", self.pending, re.IGNORECASE)
                    if channel:
                        self.pending = self.pending[channel.end():]
                        continue
                    if channel_start and not re.search(r"\s", channel_start.group(1)):
                        break
                if self._prefix_of_any(self.pending, self.prefix_markers) or self.pending == "<|channel":
                    break
                close = self.pending.find(">")
                if close < 0:
                    break
                safe = self._visible(self.pending[:close + 1])
                if safe:
                    content_parts.append(safe)
                self.pending = self.pending[close + 1:]
                continue

            # Nothing special is present. Keep final whitespace until the
            # canonical parser determines whether it is outer whitespace.
            safe = self._visible(self.pending)
            if safe:
                content_parts.append(safe)
            self.pending = self.trailing
            self.trailing = ""
            break

        return {"content": "".join(content_parts), "reasoning": "\n".join(reasoning_parts)}

    def finish(self, canonical_text: str, canonical_reasoning: str = "") -> dict[str, str]:
        """Return canonical suffixes or fail if already-shown text disagrees."""
        if not canonical_text.startswith(self.emitted):
            raise ValueError("streamed content disagrees with canonical protocol parsing")
        suffix = canonical_text[len(self.emitted):]
        if not canonical_reasoning.startswith(self.emitted_reasoning):
            raise ValueError("streamed reasoning disagrees with canonical protocol parsing")
        reasoning = canonical_reasoning[len(self.emitted_reasoning):]
        self.emitted += suffix
        self.emitted_reasoning += reasoning
        return {"content": suffix, "reasoning": reasoning}
