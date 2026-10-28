package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os/exec"
	"strings"
	"time"
)

type RunTerminalCommandTool struct{ Sandbox *ShellSandbox }

func (t *RunTerminalCommandTool) Name() string {
	return "run_terminal_command"
}

func (t *RunTerminalCommandTool) IsDangerous() bool {
	return true
}

func (t *RunTerminalCommandTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Execute shell commands (go test, git status, go build). DO NOT use to write code files or run heredocs (cat << EOF)—use code_editor instead.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{"type": "string", "description": "The exact shell command to execute."},
				},
				"required": []string{"command"},
			},
		},
	}
}

func (t *RunTerminalCommandTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Command string `json:"command"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}

	timeout := 60 * time.Second
	cmdLower := strings.ToLower(args.Command)
	if strings.Contains(cmdLower, "bazel") || strings.Contains(cmdLower, "go build") || strings.Contains(cmdLower, "make") || strings.Contains(cmdLower, "npm") {
		timeout = 300 * time.Second
	}

	cmdCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	var cmd *exec.Cmd
	var err error
	if t.Sandbox != nil {
		cmd, err = t.Sandbox.Command(cmdCtx, "/bin/sh", "-c", args.Command)
		if err != nil {
			return "", err
		}
		defer t.Sandbox.CleanupCommand(cmd)
	} else {
		cmd = exec.CommandContext(cmdCtx, "sh", "-c", args.Command)
	}
	var stdout, stderr bytes.Buffer
	cmd.Stdout = &stdout
	cmd.Stderr = &stderr

	err = cmd.Run()
	var results []string
	if stdout.Len() > 0 {
		results = append(results, strings.TrimSpace(stdout.String()))
	}
	if stderr.Len() > 0 {
		results = append(results, fmt.Sprintf("[stderr]\n%s", strings.TrimSpace(stderr.String())))
	}
	output := strings.Join(results, "\n")
	if ctxErr := cmdCtx.Err(); ctxErr != nil {
		return output, fmt.Errorf("command context ended: %w", ctxErr)
	}
	if err != nil {
		return output, fmt.Errorf("command failed: %w", err)
	}
	if len(results) == 0 {
		return "Command executed successfully with no output.", nil
	}
	return output, nil
}
