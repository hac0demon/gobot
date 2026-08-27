package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os/exec"
	"strings"
)

// RegisterGitTools adds all Git-related tools to the registry
func RegisterGitTools(r *Registry) {
	r.Register(&GitStatusTool{})
	r.Register(&GitDiffTool{})
	r.Register(&GitCommitTool{})
	r.Register(&GitLogTool{})
}

// -----------------------------------------------------------------------------
// GitStatusTool
// -----------------------------------------------------------------------------
type GitStatusTool struct{}

func (t *GitStatusTool) Name() string {
	return "git_status"
}
func (t *GitStatusTool) IsDangerous() bool { return false }

func (t *GitStatusTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Get short working tree status (untracked, modified, staged files).",
			Parameters:  json.RawMessage(`{"type": "object", "properties": {}}`),
		},
	}
}

func (t *GitStatusTool) Execute(ctx context.Context, args json.RawMessage) (string, error) {
	out, err := exec.CommandContext(ctx, "git", "status", "--short").CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("git status failed: %v: %s", err, string(out))
	}
	if len(out) == 0 {
		return "Working tree clean.", nil
	}
	return string(out), nil
}

// -----------------------------------------------------------------------------
// GitDiffTool
// -----------------------------------------------------------------------------
type GitDiffTool struct{}

func (t *GitDiffTool) Name() string {
	return "git_diff"
}
func (t *GitDiffTool) IsDangerous() bool { return false }

func (t *GitDiffTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Get line-by-line diffs of unstaged or staged changes.",
			Parameters: json.RawMessage(`{
		"type": "object",
		"properties": {
		    "staged": {"type": "boolean", "description": "If true, inspect staged changes (--cached)"},
		    "file": {"type": "string", "description": "Optional file path to limit diff output"}
		}
	    }`),
		},
	}
}

func (t *GitDiffTool) Execute(ctx context.Context, args json.RawMessage) (string, error) {
	var params struct {
		Staged bool   `json:"staged"`
		File   string `json:"file"`
	}
	_ = json.Unmarshal(args, &params)

	cmdArgs := []string{"diff"}
	if params.Staged {
		cmdArgs = append(cmdArgs, "--cached")
	}
	if params.File != "" {
		cmdArgs = append(cmdArgs, "--", params.File)
	}

	out, err := exec.CommandContext(ctx, "git", cmdArgs...).CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("git diff failed: %v: %s", err, string(out))
	}

	res := string(out)
	if len(res) == 0 {
		return "No changes detected.", nil
	}

	if len(res) > 4000 {
		return res[:4000] + "\n\n... [Diff truncated due to length] ...", nil
	}
	return res, nil
}

// -----------------------------------------------------------------------------
// GitCommitTool
// -----------------------------------------------------------------------------
type GitCommitTool struct{}

func (t *GitCommitTool) Name() string {
	return "git_commit"
}
func (t *GitCommitTool) IsDangerous() bool { return false }

func (t *GitCommitTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Stage and commit workspace changes with a specified message.",
			Parameters: json.RawMessage(`{
		"type": "object",
		"properties": {
		    "message": {"type": "string", "description": "Commit message"},
		    "all": {"type": "boolean", "description": "Stage all modified files before commit (-a)"}
		},
		"required": ["message"]
	    }`),
		},
	}
}

func (t *GitCommitTool) Execute(ctx context.Context, args json.RawMessage) (string, error) {
	var params struct {
		Message string `json:"message"`
		All     bool   `json:"all"`
	}
	if err := json.Unmarshal(args, &params); err != nil || strings.TrimSpace(params.Message) == "" {
		return "", fmt.Errorf("commit message is required")
	}

	cmdArgs := []string{"commit"}
	if params.All {
		cmdArgs = append(cmdArgs, "-a")
	}
	cmdArgs = append(cmdArgs, "-m", params.Message)

	out, err := exec.CommandContext(ctx, "git", cmdArgs...).CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("git commit failed: %v: %s", err, string(out))
	}
	return string(out), nil
}

// -----------------------------------------------------------------------------
// GitLogTool
// -----------------------------------------------------------------------------
type GitLogTool struct{}

func (t *GitLogTool) Name() string {
	return "git_log"
}
func (t *GitLogTool) IsDangerous() bool { return false }

func (t *GitLogTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Get recent commit history.",
			Parameters: json.RawMessage(`{
		"type": "object",
		"properties": {
		    "count": {"type": "integer", "description": "Number of commits to retrieve (default 5)"}
		}
	    }`),
		},
	}
}

func (t *GitLogTool) Execute(ctx context.Context, args json.RawMessage) (string, error) {
	var params struct {
		Count int `json:"count"`
	}
	_ = json.Unmarshal(args, &params)
	if params.Count <= 0 {
		params.Count = 5
	}

	out, err := exec.CommandContext(ctx, "git", "log", fmt.Sprintf("-n%d", params.Count), "--oneline").CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("git log failed: %v: %s", err, string(out))
	}
	return string(out), nil
}
