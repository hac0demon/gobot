package main

import (
	"errors"
	"fmt"
	"os/exec"
	"runtime"
	"strings"
	"unicode/utf8"

	"gobot/pkg/types"
)

func lastAssistantAnswer(messages []types.Message) (string, error) {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "assistant" && len(messages[i].ToolCalls) == 0 && strings.TrimSpace(messages[i].Content) != "" {
			return messages[i].Content, nil
		}
	}
	return "", errors.New("there is no assistant answer to copy")
}

func lastFencedCodeBlock(text string) (string, error) {
	lines := strings.SplitAfter(text, "\n")
	var latest string
	found := false
	for i := 0; i < len(lines); i++ {
		fenceChar, fenceLen, ok := parseFenceLine(lines[i], false, 0)
		if !ok {
			continue
		}
		start := i + 1
		for j := start; j < len(lines); j++ {
			trimmed := strings.TrimLeft(lines[j], " \t\r\n")
			first, _ := utf8.DecodeRuneInString(trimmed)
			if _, _, closing := parseFenceLine(lines[j], true, fenceLen); closing && first == fenceChar {
				latest = strings.Join(lines[start:j], "")
				found = true
				i = j
				break
			}
		}
	}
	if !found {
		return "", errors.New("the last assistant answer has no fenced code block")
	}
	return latest, nil
}

func parseFenceLine(line string, closing bool, minimum int) (rune, int, bool) {
	line = strings.TrimSuffix(strings.TrimSuffix(line, "\n"), "\r")
	spaces := 0
	for spaces < len(line) && line[spaces] == ' ' && spaces < 4 {
		spaces++
	}
	if spaces > 3 || spaces >= len(line) {
		return 0, 0, false
	}
	fenceChar, _ := utf8.DecodeRuneInString(line[spaces:])
	if fenceChar != '`' && fenceChar != '~' {
		return 0, 0, false
	}
	length := 0
	for spaces+length < len(line) && rune(line[spaces+length]) == fenceChar {
		length++
	}
	if length < 3 || length < minimum {
		return 0, 0, false
	}
	rest := line[spaces+length:]
	if closing {
		if strings.TrimSpace(rest) != "" {
			return 0, 0, false
		}
	} else if fenceChar == '`' && strings.ContainsRune(rest, '`') {
		return 0, 0, false
	}
	return fenceChar, length, true
}

func copyToClipboard(text string) error {
	if runtime.GOOS != "darwin" {
		return errors.New("/copy is available on macOS (pbcopy required)")
	}
	return copyToClipboardWith("pbcopy", text)
}

func copyToClipboardWith(binary, text string) error {
	cmd := exec.Command(binary)
	cmd.Stdin = strings.NewReader(text)
	if output, err := cmd.CombinedOutput(); err != nil {
		return fmt.Errorf("clipboard command failed: %w: %s", err, strings.TrimSpace(string(output)))
	}
	return nil
}
