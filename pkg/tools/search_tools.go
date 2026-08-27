package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
)

// --- Find Files Tool ---
type FindFilesTool struct{}

func (t *FindFilesTool) Name() string      { return "find_files" }
func (t *FindFilesTool) IsDangerous() bool { return false }

func (t *FindFilesTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Quickly search for files matching a pattern using 'fd' or Go walk fallback.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"pattern": map[string]any{"type": "string", "description": "Glob pattern or file substring."},
					"path":    map[string]any{"type": "string", "description": "Search root path.", "default": "."},
				},
				"required": []string{"pattern"},
			},
		},
	}
}

func (t *FindFilesTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Pattern string `json:"pattern"`
		Path    string `json:"path"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if args.Path == "" {
		args.Path = "."
	}

	binary := ""
	if _, err := exec.LookPath("fd"); err == nil {
		binary = "fd"
	} else if _, err := exec.LookPath("fdfind"); err == nil {
		binary = "fdfind"
	}

	if binary != "" {
		cmd := exec.CommandContext(ctx, binary, args.Pattern, args.Path)
		out, err := cmd.Output()
		if err == nil && len(out) > 0 {
			return strings.TrimSpace(string(out)), nil
		}
	}

	var matches []string
	re, _ := regexp.Compile(args.Pattern)
	filepath.WalkDir(args.Path, func(p string, d os.DirEntry, err error) error {
		if err != nil || len(matches) >= 100 {
			return nil
		}
		if !d.IsDir() {
			if strings.Contains(d.Name(), args.Pattern) || (re != nil && re.MatchString(d.Name())) {
				matches = append(matches, p)
			}
		}
		return nil
	})

	if len(matches) == 0 {
		return "No files found.", nil
	}
	return strings.Join(matches, "\n"), nil
}

// --- Search Grep Tool ---
type SearchGrepTool struct{}

func (t *SearchGrepTool) Name() string      { return "search_grep" }
func (t *SearchGrepTool) IsDangerous() bool { return false }

func (t *SearchGrepTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Search for regex patterns across codebase files. ALWAYS specify 'path' to limit noise.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"pattern": map[string]any{"type": "string", "description": "Regex pattern or search string."},
					"path":    map[string]any{"type": "string", "description": "Target folder.", "default": "."},
				},
				"required": []string{"pattern"},
			},
		},
	}
}

func (t *SearchGrepTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Pattern string `json:"pattern"`
		Path    string `json:"path"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if args.Path == "" {
		args.Path = "."
	}

	if _, err := exec.LookPath("rg"); err == nil {
		cmd := exec.CommandContext(ctx, "rg", "--vimgrep", args.Pattern, args.Path)
		out, _ := cmd.Output()
		if len(out) > 0 {
			return strings.TrimSpace(string(out)), nil
		}
		return "No matches found.", nil
	}

	re, err := regexp.Compile(args.Pattern)
	if err != nil {
		return fmt.Sprintf("Invalid regex: %v", err), nil
	}

	var results []string
	filepath.WalkDir(args.Path, func(p string, d os.DirEntry, err error) error {
		if err != nil || len(results) >= 50 || d.IsDir() {
			return nil
		}
		data, err := os.ReadFile(p)
		if err != nil {
			return nil
		}
		lines := strings.Split(string(data), "\n")
		for idx, line := range lines {
			if re.MatchString(line) {
				results = append(results, fmt.Sprintf("%s:%d:%s", p, idx+1, strings.TrimSpace(line)))
				if len(results) >= 50 {
					break
				}
			}
		}
		return nil
	})

	if len(results) == 0 {
		return "No matches found.", nil
	}
	return strings.Join(results, "\n"), nil
}

// --- AST Search Tool ---
type ASTSearchTool struct{}

func (t *ASTSearchTool) Name() string      { return "ast_search" }
func (t *ASTSearchTool) IsDangerous() bool { return false }

func (t *ASTSearchTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Structural AST query targeting syntax structures using 'ast-grep'.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"pattern": map[string]any{"type": "string", "description": "AST match template."},
					"lang":    map[string]any{"type": "string", "description": "Target language (e.g., 'go', 'python')."},
				},
				"required": []string{"pattern"},
			},
		},
	}
}

func (t *ASTSearchTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Pattern string `json:"pattern"`
		Lang    string `json:"lang"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}

	if _, err := exec.LookPath("ast-grep"); err != nil {
		return "Error: 'ast-grep' is not installed.", nil
	}

	cmdArgs := []string{"run", "--pattern", args.Pattern}
	if args.Lang != "" {
		cmdArgs = append(cmdArgs, "--lang", args.Lang)
	}

	cmd := exec.CommandContext(ctx, "ast-grep", cmdArgs...)
	out, _ := cmd.CombinedOutput()
	res := strings.TrimSpace(string(out))
	if res != "" {
		return res, nil
	}
	return "No AST matches found.", nil
}

// --- Fuzzy Find Tool ---
type FuzzyFindTool struct{}

func (t *FuzzyFindTool) Name() string      { return "fuzzy_find" }
func (t *FuzzyFindTool) IsDangerous() bool { return false }

func (t *FuzzyFindTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Fuzzy matches a query string against local workspace paths using 'fzf'.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query": map[string]any{"type": "string", "description": "Search keyword or path snippet."},
				},
				"required": []string{"query"},
			},
		},
	}
}

func (t *FuzzyFindTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Query string `json:"query"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}

	if _, err := exec.LookPath("fzf"); err == nil {
		findCmd := exec.CommandContext(ctx, "find", ".", "-type", "f")
		fzfCmd := exec.CommandContext(ctx, "fzf", "-f", args.Query)

		r, w := io.Pipe()
		findCmd.Stdout = w
		fzfCmd.Stdin = r

		var out bytes.Buffer
		fzfCmd.Stdout = &out

		_ = findCmd.Start()
		_ = fzfCmd.Start()
		_ = findCmd.Wait()
		_ = w.Close()
		_ = fzfCmd.Wait()

		res := strings.TrimSpace(out.String())
		if res != "" {
			return res, nil
		}
		return "No matches.", nil
	}

	var matches []string
	filepath.WalkDir(".", func(p string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() && strings.Contains(strings.ToLower(p), strings.ToLower(args.Query)) {
			matches = append(matches, p)
		}
		if len(matches) >= 15 {
			return filepath.SkipAll
		}
		return nil
	})

	if len(matches) == 0 {
		return "No fuzzy search matches.", nil
	}
	return strings.Join(matches, "\n"), nil
}
