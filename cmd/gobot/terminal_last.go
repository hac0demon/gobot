package main

import (
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"regexp"
	"strings"

	"gobot/pkg/agent"
	"gobot/pkg/types"
)

var artifactIDPattern = regexp.MustCompile(`\n\n\[Output truncated: [0-9]+ bytes total\. Full output saved as artifact "([A-Za-z0-9_-]+)"\.\]$`)

// maxLastToolResultBytes bounds the in-memory read used by lastToolResult so a
// large artifact cannot be loaded fully into memory. The streaming display path
// (showLastToolResult) is bounded by the pager/terminal instead.
const maxLastToolResultBytes = 16 << 20

func openLastToolResult(messages []types.Message, sessionDir string) (io.ReadCloser, error) {
	for i := len(messages) - 1; i >= 0; i-- {
		msg := messages[i]
		if msg.Role != "tool" {
			continue
		}
		if match := artifactIDPattern.FindStringSubmatch(msg.Content); match != nil {
			store, err := agent.NewArtifactStore(sessionDir)
			if err != nil {
				return nil, fmt.Errorf("full tool output artifact is unavailable: %w", err)
			}
			file, _, err := store.Open(match[1])
			if err != nil {
				return nil, fmt.Errorf("full tool output artifact %q is unavailable: %w", match[1], err)
			}
			return file, nil
		}
		if strings.Contains(msg.Content, "[Output truncated:") {
			return nil, errors.New("full tool output is unavailable; artifact storage failed when the result was created")
		}
		return io.NopCloser(strings.NewReader(msg.Content)), nil
	}
	return nil, errors.New("there is no tool result to display")
}

func lastToolResult(messages []types.Message, sessionDir string) (string, error) {
	reader, err := openLastToolResult(messages, sessionDir)
	if err != nil {
		return "", err
	}
	defer reader.Close()
	data, err := io.ReadAll(io.LimitReader(reader, maxLastToolResultBytes))
	if err != nil {
		return "", err
	}
	// Detect whether content remains beyond the cap without loading it.
	extra := make([]byte, 1)
	if n, _ := reader.Read(extra); n > 0 {
		return string(data) + fmt.Sprintf("\n\n[Truncated: showing the first %d bytes of the tool result.]", maxLastToolResultBytes), nil
	}
	return string(data), nil
}

func showLastToolResult(messages []types.Message, sessionDir string, stdout io.Writer, pager string, tty bool) error {
	reader, err := openLastToolResult(messages, sessionDir)
	if err != nil {
		return err
	}
	defer reader.Close()
	if !tty {
		_, err = io.Copy(stdout, reader)
		return err
	}
	if strings.TrimSpace(pager) == "" {
		pager = "less -R -F -X"
	}
	argv, err := parseCommandArgs(pager)
	if err != nil || len(argv) == 0 {
		_, writeErr := io.Copy(stdout, reader)
		if writeErr != nil {
			return writeErr
		}
		if err != nil {
			return fmt.Errorf("pager command unavailable; printed full output: %w", err)
		}
		return nil
	}
	path, err := exec.LookPath(argv[0])
	if err != nil {
		_, writeErr := io.Copy(stdout, reader)
		if writeErr != nil {
			return writeErr
		}
		return nil
	}
	cmd := exec.Command(path, argv[1:]...)
	cmd.Stdin = reader
	cmd.Stdout, cmd.Stderr = stdout, os.Stderr
	return cmd.Run()
}
