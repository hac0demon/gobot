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
