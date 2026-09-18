package main

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"regexp"
	"strings"
	"time"

	"gobot/pkg/agent"
	"gobot/pkg/types"

	"golang.org/x/term"
)

// Direct CLI operation pattern matcher (Git, FS inspection, Test Runners, Formatters/Linter)
var directCLIPattern = regexp.MustCompile(
	`(?i)^(git\b|ls\b|cat\b|head\b|tail\b|pwd\b|tree\b|find\b|grep\b|rg\b|ag\b|` +
		`go\s+(test|fmt|vet|build|run|mod)\b|` +
		`npm\s+(test|run|build)\b|yarn\s+(test|build)\b|pnpm\s+(test|build)\b|` +
		`pytest\b|cargo\s+(test|fmt|check|build)\b|bazel\s+(test|build)\b|` +
		`prettier\b|black\b|eslint\b|golangci-lint\b).*`,
)

var lastCtrlCTime time.Time

func enableBracketedPaste() {
	fmt.Print("\x1b[?2004h")
	os.Stdout.Sync() // Ensure escape sequence is sent to iTerm2 immediately
}

func disableBracketedPaste() {
	fmt.Print("\x1b[?2004l")
	os.Stdout.Sync()
}

func readInput(reader *bufio.Reader, security *agent.SecurityGuard) (string, error) {
	fd := int(os.Stdin.Fd())
	if !term.IsTerminal(fd) {
		line, err := reader.ReadString('\n')
		return strings.TrimSpace(line), err
	}

	// 1. Enable bracketed paste on stdout for this input session
	enableBracketedPaste()
	defer disableBracketedPaste()

	// 2. Set terminal to raw mode
	oldState, err := term.MakeRaw(fd)
	if err != nil {
		line, err := reader.ReadString('\n')
		return strings.TrimSpace(line), err
	}
	defer term.Restore(fd, oldState)

	var buf []byte
	inputBuf := make([]byte, 8192)
	inPaste := false

	for {
		n, err := os.Stdin.Read(inputBuf)
		if err != nil || n == 0 {
			break
		}

		i := 0
		for i < n {
			remaining := inputBuf[i:n]

			// Lookahead: read extra bytes if escape sequence is truncated at buffer end
			if remaining[0] == 27 && len(remaining) < 6 {
				extraBuf := make([]byte, 6-len(remaining))
				nExtra, _ := os.Stdin.Read(extraBuf)
				if nExtra > 0 {
					inputBuf = append(inputBuf[:n], extraBuf[:nExtra]...)
					n += nExtra
					remaining = inputBuf[i:n]
				}
			}

			// Shift-Tab sequence (\x1b[Z) -> Cycle Security Mode
			if bytes.HasPrefix(remaining, []byte("\x1b[Z")) {
				security.CycleMode()
				mode := security.GetMode()
				fmt.Printf("\r\033[K%s > %s", mode.Emoji(), string(buf))
				i += 3
				continue
			}

			// Bracketed Paste Start (\x1b[200~)
			if bytes.HasPrefix(remaining, []byte("\x1b[200~")) {
				inPaste = true
				i += 6
				continue
			}

			// Bracketed Paste End (\x1b[201~)
			if bytes.HasPrefix(remaining, []byte("\x1b[201~")) {
				inPaste = false
				i += 6
				continue
			}

			b := remaining[0]
			i++

			// Handle Enter/Newline
			if b == '\r' || b == '\n' {
				if inPaste {
					buf = append(buf, '\n')
					fmt.Print("\r\n  ") // Visual indentation for pasted newlines
					continue
				}
				fmt.Print("\r\n")
				term.Restore(fd, oldState)
				return strings.TrimSpace(string(buf)), nil
			}

			// Backspace / Delete
			if b == 127 || b == 8 {
				if len(buf) > 0 {
					buf = buf[:len(buf)-1]
					fmt.Print("\b \b")
				}
				continue
			}

			// Ctrl+C (Interrupt)
			if b == 3 {
				if time.Since(lastCtrlCTime) < 2*time.Second {
					term.Restore(fd, oldState)
					return "exit", nil
				}
				lastCtrlCTime = time.Now()

				mode := security.GetMode()
				fmt.Printf("\r\n\033[33m💡 Press Ctrl+C again within 2s to exit\033[0m\r\n%s > %s", mode.Emoji(), string(buf))
				continue
			}

			// Ctrl+D (EOF)
			if b == 4 {
				term.Restore(fd, oldState)
				return "exit", nil
			}

			// Printable ASCII characters or Tab
			if b >= 32 || b == '\t' {
				buf = append(buf, b)
				os.Stdout.Write([]byte{b})
			}
		}
	}

	return strings.TrimSpace(string(buf)), nil
}

func tryDirectExecution(input string, security *agent.SecurityGuard) bool {
	trimmed := strings.TrimSpace(input)
	if !directCLIPattern.MatchString(trimmed) {
		return false
	}

	isDangerous := strings.HasPrefix(trimmed, "rm ") ||
		strings.Contains(trimmed, "> /") ||
		strings.Contains(trimmed, "&& rm")

	authorized, reason := security.AuthorizeExecution("run_terminal_command", isDangerous, trimmed)
	if !authorized {
		fmt.Printf("\033[31m❌ Direct execution denied: %s\033[0m\n", reason)
		return true
	}

	fmt.Printf("\033[35m⚡ Direct Shell Execution (Bypassing LLM): %s\033[0m\n\n", trimmed)

	ctx, cancel := context.WithTimeout(context.Background(), 7*time.Minute)
	defer cancel()

	cmd := exec.CommandContext(ctx, "sh", "-c", trimmed)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Stdin = os.Stdin

	err := cmd.Run()
	if err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			fmt.Printf("\n\033[31m❌ Command timed out after 3 minutes\033[0m\n")
		} else {
			fmt.Printf("\n\033[31m❌ Command exited with status error: %v\033[0m\n", err)
		}
	}

	return true
}

func estimateContextTokens(messages []types.Message) (int, float64) {
	totalChars := 0
	for _, m := range messages {
		totalChars += len(m.Role) + len(m.Content)
	}
	approxTokens := int(float64(totalChars) / 3.8)
	return approxTokens, float64(approxTokens)
}

func startSpinner(phrase string, emoji string, messages []types.Message, maxContextLength int) func() {
	tokensUsed, _ := estimateContextTokens(messages)
	pct := 0.0
	if maxContextLength > 0 {
		pct = (float64(tokensUsed) / float64(maxContextLength)) * 100.0
	}

	contextStr := fmt.Sprintf("[%d / %d tokens (%.0f%%)]", tokensUsed, maxContextLength, pct)

	done := make(chan struct{})
	go func() {
		frames := []string{"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"}
		i := 0
		for {
			select {
			case <-done:
				return
			default:
				fmt.Printf("\r\033[K%s \033[36m%s\033[0m %s... \033[90m%s\033[0m",
					emoji, frames[i%len(frames)], phrase, contextStr)
				time.Sleep(80 * time.Millisecond)
				i++
			}
		}
	}()

	return func() {
		close(done)
		fmt.Print("\r\033[K")
	}
}
