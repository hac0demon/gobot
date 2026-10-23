package agent

import "strings"

// ExtractModelReasoningContent moves explicit reasoning channels into the
// separate Message.ReasoningContent field before display or tool parsing.
func ExtractModelReasoningContent(content string) (display, reasoning string) {
	var visible, thoughts strings.Builder
	for i := 0; i < len(content); {
		if end, ok := markdownCodeEnd(content, i); ok {
			visible.WriteString(content[i:end])
			i = end
			continue
		}
		if end, ok := opaqueProtocolBlockEnd(content, i); ok {
			visible.WriteString(content[i:end])
			i = end
			continue
		}
		closeTag, openLen := reasoningOpener(content[i:])
		if openLen > 0 {
			end := strings.Index(content[i+openLen:], closeTag)
			thoughtEnd := len(content)
			next := len(content)
			if end >= 0 {
				thoughtEnd = i + openLen + end
				next = thoughtEnd + len(closeTag)
			}
			if thoughts.Len() > 0 {
				thoughts.WriteByte('\n')
			}
			thoughts.WriteString(strings.TrimSpace(content[i+openLen : thoughtEnd]))
			i = next
			continue
		}
		visible.WriteByte(content[i])
		i++
	}
	return strings.TrimSpace(visible.String()), strings.TrimSpace(thoughts.String())
}

// Keep protocol payloads opaque while extracting reasoning. Tool arguments can
// contain literal reasoning markers, including in malformed blocks.
func opaqueProtocolBlockEnd(content string, start int) (int, bool) {
	for _, pair := range [][2]string{
		{"<|tool_call>", "<tool_call|>"},
		{"<|tool_call|>", "<|tool_call|>"},
		{"<tool_call>", "</tool_call>"},
	} {
		if !strings.HasPrefix(content[start:], pair[0]) {
			continue
		}
		if end := strings.Index(content[start+len(pair[0]):], pair[1]); end >= 0 {
			return start + len(pair[0]) + end + len(pair[1]), true
		}
		return len(content), true
	}
	return 0, false
}

func reasoningOpener(text string) (closeTag string, openLen int) {
	for _, candidate := range []struct{ marker, close string }{
		{"<|channel>thought", "<channel|>"},
		{"<|channel|>thought", "<|channel|>"},
		{"<|channel|>analysis", "<|channel|>"},
		{"<|channel|>reasoning", "<|channel|>"},
		{"<think>", "</think>"},
	} {
		if strings.HasPrefix(text, candidate.marker) {
			length := len(candidate.marker)
			tail := text[length:]
			if candidate.marker == "<think>" || tail == "" || strings.HasPrefix(tail, candidate.close) || contentSpace(tail[0]) || tail[0] == '\r' {
				return candidate.close, length
			}
		}
	}
	return "", 0
}

func contentSpace(c byte) bool { return c == ' ' || c == '\n' || c == '\t' }
