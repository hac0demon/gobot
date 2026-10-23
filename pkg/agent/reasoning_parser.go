package agent

import "strings"

// ExtractModelReasoningContent moves explicit reasoning channels into the
// separate Message.ReasoningContent field before display or tool parsing.
func ExtractModelReasoningContent(content string) (display, reasoning string) {
	var visible, thoughts strings.Builder
	for i := 0; i < len(content); {
		if strings.HasPrefix(content[i:], "~~~") {
			visible.WriteString("~~~")
			i += 3
			for i < len(content) && !strings.HasPrefix(content[i:], "~~~") {
				visible.WriteByte(content[i])
				i++
			}
			if i < len(content) {
				visible.WriteString("~~~")
				i += 3
			}
			continue
		}
		if strings.HasPrefix(content[i:], "```") {
			visible.WriteString("```")
			i += 3
			for i < len(content) && !strings.HasPrefix(content[i:], "```") {
				visible.WriteByte(content[i])
				i++
			}
			if i < len(content) {
				visible.WriteString("```")
				i += 3
			}
			continue
		}
		if content[i] == '`' {
			end := strings.IndexByte(content[i+1:], '`')
			if end >= 0 {
				end += i + 1
				visible.WriteString(content[i : end+1])
				i = end + 1
				continue
			}
		}
		closeTag, openLen := "", 0
		switch {
		case strings.HasPrefix(content[i:], "<|channel>thought"):
			closeTag, openLen = "<channel|>", len("<|channel>thought")
		case strings.HasPrefix(content[i:], "<|channel|>thought"):
			closeTag, openLen = "<|channel|>", len("<|channel|>thought")
		case strings.HasPrefix(content[i:], "<|channel|>analysis"):
			closeTag, openLen = "<|channel|>", len("<|channel|>analysis")
		case strings.HasPrefix(content[i:], "<think>"):
			closeTag, openLen = "</think>", len("<think>")
		}
		if openLen > 0 {
			end := strings.Index(content[i+openLen:], closeTag)
			if end >= 0 {
				if thoughts.Len() > 0 {
					thoughts.WriteByte('\n')
				}
				thoughts.WriteString(strings.TrimSpace(content[i+openLen : i+openLen+end]))
				i += openLen + end + len(closeTag)
				continue
			}
		}
		visible.WriteByte(content[i])
		i++
	}
	return strings.TrimSpace(visible.String()), strings.TrimSpace(thoughts.String())
}
