package agent

import "strings"

// markdownCodeEnd reports the end of a code span or fenced block beginning at
// start. Fenced blocks close only on a line with a delimiter run at least as
// long as the opener; inline runs close only on an exact-length match.
func markdownCodeEnd(text string, start int) (int, bool) {
	if start < 0 || start >= len(text) {
		return 0, false
	}
	char := text[start]
	if char != '`' && char != '~' {
		return 0, false
	}
	end := start
	for end < len(text) && text[end] == char {
		end++
	}
	if char == '~' && end-start < 3 {
		return 0, false
	}

	lineStart := strings.LastIndex(text[:start], "\n") + 1
	indent := 0
	for i := lineStart; i < start && text[i] == ' '; i++ {
		indent++
	}
	fenced := end-start >= 3 && indent <= 3 && strings.Trim(text[lineStart:start], " ") == ""
	if fenced {
		if char == '`' && strings.ContainsRune(text[end:lineEnd(text, end)], '`') {
			return 0, false
		}
		for line := lineEnd(text, end); line < len(text); {
			next := lineEnd(text, line)
			p := line
			for p < next && p-line < 3 && text[p] == ' ' {
				p++
			}
			q := p
			for q < next && text[q] == char {
				q++
			}
			if q-p >= end-start && strings.Trim(text[q:next], " \t\r\n") == "" {
				return next, true
			}
			line = next
		}
		return len(text), true
	}

	if char == '~' || start > 0 && text[start-1] == '\\' {
		return 0, false
	}
	run := end - start
	for i := end; i < len(text); {
		if text[i] != '`' {
			i++
			continue
		}
		q := i
		for q < len(text) && text[q] == '`' {
			q++
		}
		if q-i == run {
			return q, true
		}
		i = q
	}
	return 0, false
}

func lineEnd(text string, start int) int {
	if i := strings.IndexByte(text[start:], '\n'); i >= 0 {
		return start + i + 1
	}
	return len(text)
}

func markdownCodeSpanAt(text string, pos int) (int, bool) {
	for i := 0; i < len(text) && i <= pos; {
		if text[i] != '`' && text[i] != '~' {
			i++
			continue
		}
		end, ok := markdownCodeEnd(text, i)
		if ok {
			if pos < end || pos == len(text) && end == len(text) {
				return end, true
			}
			i = end
			continue
		}
		q := i + 1
		for q < len(text) && text[q] == text[i] {
			q++
		}
		i = q
	}
	return 0, false
}
