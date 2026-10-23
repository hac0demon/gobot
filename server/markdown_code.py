"""Small Markdown code-span scanner shared by protocol parsers."""
from __future__ import annotations

from typing import List, Tuple


def _line_end(text: str, start: int) -> int:
    end = text.find("\n", start)
    return len(text) if end < 0 else end + 1


def code_end(text: str, start: int) -> int | None:
    if start < 0 or start >= len(text) or text[start] not in "`~":
        return None
    char = text[start]
    end = start
    while end < len(text) and text[end] == char:
        end += 1
    run = end - start
    if char == "~" and run < 3:
        return None
    line_start = text.rfind("\n", 0, start) + 1
    indent = 0
    while line_start + indent < start and text[line_start + indent] == " ":
        indent += 1
    fenced = run >= 3 and indent <= 3 and text[line_start:start].strip(" ") == ""
    if fenced:
        opener_line_end = _line_end(text, end)
        if char == "`" and "`" in text[end:opener_line_end]:
            return None
        line = opener_line_end
        while line < len(text):
            next_line = _line_end(text, line)
            pos = line
            while pos < next_line and pos - line < 3 and text[pos] == " ":
                pos += 1
            close_end = pos
            while close_end < next_line and text[close_end] == char:
                close_end += 1
            if close_end - pos >= run and text[close_end:next_line].strip(" \t\r\n") == "":
                return next_line
            line = next_line
        return len(text)
    if char == "~" or (start > 0 and text[start - 1] == "\\"):
        return None
    pos = end
    while pos < len(text):
        if text[pos] != "`":
            pos += 1
            continue
        close_end = pos
        while close_end < len(text) and text[close_end] == "`":
            close_end += 1
        if close_end - pos == run:
            return close_end
        pos = close_end
    return None


def code_ranges(text: str) -> List[Tuple[int, int]]:
    ranges = []
    pos = 0
    while pos < len(text):
        if text[pos] not in "`~":
            pos += 1
            continue
        end = code_end(text, pos)
        if end is None:
            pos += 1
        else:
            ranges.append((pos, end))
            pos = end
    return ranges
