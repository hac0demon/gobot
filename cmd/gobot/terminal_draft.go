package main

import (
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
)

// editDraft opens current input in the user's configured editor. The input is
// returned as a draft for review; callers must never submit it automatically.
func editDraft(current string) (string, error) {
	command := os.Getenv("VISUAL")
	if strings.TrimSpace(command) == "" {
		command = os.Getenv("EDITOR")
	}
	if strings.TrimSpace(command) == "" {
		return current, fmt.Errorf("set VISUAL or EDITOR to use /edit")
	}
	argv, err := parseCommandArgs(command)
	if err != nil || len(argv) == 0 {
		if err == nil {
			err = fmt.Errorf("editor command is empty")
		}
		return current, fmt.Errorf("parse editor command: %w", err)
	}
	return editDraftWith(argv, current, os.Stdin, os.Stdout, os.Stderr)
}

func editDraftWith(argv []string, current string, stdin io.Reader, stdout, stderr io.Writer) (string, error) {
	tmp, err := os.CreateTemp("", "gobot-edit-*.txt")
	if err != nil {
		return current, fmt.Errorf("create private editor file: %w", err)
	}
	path := tmp.Name()
	defer os.Remove(path)
	if err := tmp.Chmod(0600); err != nil {
		tmp.Close()
		return current, fmt.Errorf("secure editor file: %w", err)
	}
	if _, err := io.WriteString(tmp, current); err != nil {
		tmp.Close()
		return current, fmt.Errorf("write editor file: %w", err)
	}
	if err := tmp.Close(); err != nil {
		return current, fmt.Errorf("close editor file: %w", err)
	}
	args := append(append([]string(nil), argv[1:]...), path)
	cmd := exec.Command(argv[0], args...)
	cmd.Stdin, cmd.Stdout, cmd.Stderr = stdin, stdout, stderr
	if err := cmd.Run(); err != nil {
		return current, fmt.Errorf("editor failed: %w", err)
	}
	updated, err := os.ReadFile(path)
	if err != nil {
		return current, fmt.Errorf("read editor file: %w", err)
	}
	return string(updated), nil
}
