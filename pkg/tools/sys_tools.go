package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

// --- 1. File System Advanced Inspector Tool ---
type FileSystemTool struct{}

func (t *FileSystemTool) Name() string      { return "file_system" }
func (t *FileSystemTool) IsDangerous() bool { return false }

func (t *FileSystemTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Advanced multi-filter file system explorer (filtered by size, time, pattern, type).",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"path":            map[string]any{"type": "string", "description": "Target path.", "default": "."},
					"name_pattern":    map[string]any{"type": "string", "description": "Filename pattern snippet or glob."},
					"min_size_kb":     map[string]any{"type": "integer", "description": "Min file size in KB."},
					"max_size_kb":     map[string]any{"type": "integer", "description": "Max file size in KB."},
					"modified_within": map[string]any{"type": "string", "description": "Time window (e.g. '24h', '1h', '30m')."},
					"file_type":       map[string]any{"type": "string", "description": "Filter type: 'f' (files) or 'd' (directories)."},
				},
			},
		},
	}
}

func (t *FileSystemTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Path           string `json:"path"`
		NamePattern    string `json:"name_pattern"`
		MinSizeKB      int64  `json:"min_size_kb"`
		MaxSizeKB      int64  `json:"max_size_kb"`
		ModifiedWithin string `json:"modified_within"`
		FileType       string `json:"file_type"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", err
	}

	if args.Path == "" {
		args.Path = "."
	}

	var duration time.Duration
	if args.ModifiedWithin != "" {
		var err error
		duration, err = time.ParseDuration(args.ModifiedWithin)
		if err != nil {
			return fmt.Sprintf("Invalid duration format '%s' (use 24h, 1h, 30m): %v", args.ModifiedWithin, err), nil
		}
	}

	var matches []string
	now := time.Now()

	filepath.WalkDir(args.Path, func(p string, d os.DirEntry, err error) error {
		if err != nil || len(matches) >= 100 {
			return nil
		}

		info, err := d.Info()
		if err != nil {
			return nil
		}

		if args.FileType == "f" && d.IsDir() {
			return nil
		}
		if args.FileType == "d" && !d.IsDir() {
			return nil
		}

		if args.NamePattern != "" && !strings.Contains(d.Name(), args.NamePattern) {
			return nil
		}

		if !d.IsDir() {
			sizeKB := info.Size() / 1024
			if args.MinSizeKB > 0 && sizeKB < args.MinSizeKB {
				return nil
			}
			if args.MaxSizeKB > 0 && sizeKB > args.MaxSizeKB {
				return nil
			}
		}

		if duration > 0 && now.Sub(info.ModTime()) > duration {
			return nil
		}

		matches = append(matches, fmt.Sprintf("%s (%d KB, modified %s ago)", p, info.Size()/1024, now.Sub(info.ModTime()).Round(time.Second)))
		return nil
	})

	if len(matches) == 0 {
		return "No matching file system items found.", nil
	}
	return strings.Join(matches, "\n"), nil
}

// --- 2. Shell Exec Tool (Dangerous) ---
type ShellExecTool struct{ Sandbox *ShellSandbox }

func (t *ShellExecTool) Name() string      { return "shell_exec" }
func (t *ShellExecTool) IsDangerous() bool { return true }

func (t *ShellExecTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Execute a bash script command. Requires authorization unless in DANGEROUS_MODE.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"command": map[string]any{"type": "string", "description": "The exact bash command to execute."},
				},
				"required": []string{"command"},
			},
		},
	}
}

func (t *ShellExecTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Command string `json:"command"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", err
	}

	cmdCtx, cancel := context.WithTimeout(ctx, 60*time.Second)
	defer cancel()

	var cmd *exec.Cmd
	var err error
	if t.Sandbox != nil {
		cmd, err = t.Sandbox.Command(cmdCtx, "/bin/bash", "-c", args.Command)
		if err != nil {
			return "", err
		}
		defer t.Sandbox.CleanupCommand(cmd)
	} else {
		cmd = exec.CommandContext(cmdCtx, "bash", "-c", args.Command)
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
	if err != nil && len(results) == 0 {
		return fmt.Sprintf("Command error: %v", err), nil
	}
	if len(results) == 0 {
		return "Shell command completed with no output.", nil
	}
	return strings.Join(results, "\n"), nil
}

// --- 3. Journalctl Logs Tool ---
type JournalTool struct{}

func (t *JournalTool) Name() string      { return "journal" }
func (t *JournalTool) IsDangerous() bool { return false }

func (t *JournalTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Analyze system logs via journalctl.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"unit":     map[string]any{"type": "string", "description": "Systemd service unit name (e.g., 'docker', 'nginx')."},
					"lines":    map[string]any{"type": "integer", "description": "Number of recent lines to retrieve.", "default": 50},
					"since":    map[string]any{"type": "string", "description": "Time window (e.g. '1 hour ago', '10 min ago')."},
					"priority": map[string]any{"type": "string", "description": "Priority filter (e.g. 'err', 'warning', 'info')."},
				},
			},
		},
	}
}

func (t *JournalTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	if _, err := exec.LookPath("journalctl"); err != nil {
		return "Error: 'journalctl' binary is not present on this operating system.", nil
	}

	var args struct {
		Unit     string `json:"unit"`
		Lines    int    `json:"lines"`
		Since    string `json:"since"`
		Priority string `json:"priority"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", err
	}

	if args.Lines <= 0 {
		args.Lines = 50
	}

	cmdArgs := []string{"-n", fmt.Sprintf("%d", args.Lines), "--no-pager"}
	if args.Unit != "" {
		cmdArgs = append(cmdArgs, "-u", args.Unit)
	}
	if args.Since != "" {
		cmdArgs = append(cmdArgs, "--since", args.Since)
	}
	if args.Priority != "" {
		cmdArgs = append(cmdArgs, "-p", args.Priority)
	}

	cmd := exec.CommandContext(ctx, "journalctl", cmdArgs...)
	out, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Sprintf("journalctl error: %s (%v)", string(out), err), nil
	}

	res := strings.TrimSpace(string(out))
	if res == "" {
		return "No matching journal log records found.", nil
	}
	return res, nil
}
