package main

import (
	"errors"
	"strings"
	"unicode"
	"unicode/utf8"

	"golang.org/x/term"
)

// parseCommandArgs supports quoted paths and arguments without invoking a shell.
func parseCommandArgs(command string) ([]string, error) {
	var args []string
	var token strings.Builder
	var quote rune
	escaped, started := false, false
	for _, r := range command {
		if escaped {
			token.WriteRune(r)
			escaped, started = false, true
			continue
		}
		if r == '\\' && quote != '\'' {
			escaped = true
			started = true
			continue
		}
		if quote != 0 {
			if r == quote {
				quote = 0
			} else {
				token.WriteRune(r)
			}
			started = true
			continue
		}
		if r == '\'' || r == '"' {
			quote, started = r, true
			continue
		}
		if r == ' ' || r == '\t' || r == '\n' {
			if started {
				args = append(args, token.String())
				token.Reset()
				started = false
			}
			continue
		}
		token.WriteRune(r)
		started = true
	}
	if escaped || quote != 0 {
		return nil, errors.New("unterminated quote or escape")
	}
	if started {
		args = append(args, token.String())
	}
	return args, nil
}

func commandArgument(input string, commandView string) string {
	leading := len(input) - len(strings.TrimLeftFunc(input, unicode.IsSpace))
	parts := strings.Fields(commandView)
	if len(parts) == 0 {
		return ""
	}
	index := leading + len(parts[0])
	if index >= len(input) {
		return ""
	}
	separator, size := utf8.DecodeRuneInString(input[index:])
	if !unicode.IsSpace(separator) {
		return ""
	}
	return input[index+size:]
}

func isTerminalFD(fd int) bool { return term.IsTerminal(fd) }
