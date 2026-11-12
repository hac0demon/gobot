package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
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
	// Sanitize raw arguments to fix unescaped newlines and quotes before unmarshaling
	sanitized := []byte(SanitizeJSONRawArgs(string(rawArgs)))

	if err := json.Unmarshal(sanitized, &args); err != nil {
		return "", fmt.Errorf("failed to parse find_files arguments: %w", err)
	}

	if args.Path == "" {
		args.Path = "."
	}

	pattern := strings.TrimSpace(args.Pattern)
	if pattern == "" {
		return "", errors.New("pattern argument cannot be empty")
	}

	binary := ""
	if _, err := exec.LookPath("fd"); err == nil {
		binary = "fd"
	} else if _, err := exec.LookPath("fdfind"); err == nil {
		binary = "fdfind"
	}

	if binary != "" {
		cmd := exec.CommandContext(ctx, binary, pattern, args.Path)
		out, err := cmd.Output()
		if err == nil && len(out) > 0 {
			return strings.TrimSpace(string(out)), nil
		}
	}

	var matches []string
	re, _ := regexp.Compile(pattern)
	_ = filepath.WalkDir(args.Path, func(p string, d os.DirEntry, err error) error {
		if err != nil || len(matches) >= 100 {
			return nil
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == "node_modules" || d.Name() == "vendor" {
				return filepath.SkipDir
			}
			return nil
		}
		if strings.Contains(d.Name(), pattern) || (re != nil && re.MatchString(d.Name())) {
			matches = append(matches, p)
		}
		return nil
	})

	if len(matches) > 0 {
		return strings.Join(matches, "\n"), nil
	}

	// --- FUZZY FALLBACK (Levenshtein Distance) ---
	var fuzzyMatches []string
	lowerPattern := strings.ToLower(pattern)
	maxDist := maxInt(2, len(pattern)/4)

	_ = filepath.WalkDir(args.Path, func(p string, d os.DirEntry, err error) error {
		if err != nil || len(fuzzyMatches) >= 20 {
			return nil
		}
		if d.IsDir() {
			if d.Name() == ".git" || d.Name() == "node_modules" || d.Name() == "vendor" {
				return filepath.SkipDir
			}
			return nil
		}

		lowerName := strings.ToLower(d.Name())
		dist := levenshteinDistance(lowerName, lowerPattern)
		if dist <= maxDist {
			fuzzyMatches = append(fuzzyMatches, p)
		}
		return nil
	})

	if len(fuzzyMatches) > 0 {
		return fmt.Sprintf("No exact matches found for '%s'. Close matching files found in workspace:\n%s",
			pattern, strings.Join(fuzzyMatches, "\n")), nil
	}

	return "No files found.", nil
}

func levenshteinDistance(s1, s2 string) int {
	r1, r2 := []rune(s1), []rune(s2)
	l1, l2 := len(r1), len(r2)
	if l1 == 0 {
		return l2
	}
	if l2 == 0 {
		return l1
	}

	column := make([]int, l1+1)
	for i := 0; i <= l1; i++ {
		column[i] = i
	}

	for j := 1; j <= l2; j++ {
		column[0] = j
		lastDiagonal := j - 1
		for i := 1; i <= l1; i++ {
			oldColumn := column[i]
			cost := 0
			if r1[i-1] != r2[j-1] {
				cost = 1
			}
			column[i] = minInt(column[i]+1, column[i-1]+1, lastDiagonal+cost)
			lastDiagonal = oldColumn
		}
	}
	return column[l1]
}

func minInt(a, b, c int) int {
	if a < b {
		if a < c {
			return a
		}
		return c
	}
	if b < c {
		return b
	}
	return c
}

func maxInt(a, b int) int {
	if a > b {
		return a
	}
	return b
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
		out, cmdErr := cmd.Output()
		if len(out) > 0 {
			return strings.TrimSpace(string(out)), nil
		}
		// rg exits 1 for "no matches" (a legitimate empty result) and 2 for a
		// real error such as an invalid pattern or unreadable path.
		if cmdErr != nil {
			var ee *exec.ExitError
			if errors.As(cmdErr, &ee) && ee.ExitCode() == 1 {
				return "No matches found.", nil
			}
			return "", fmt.Errorf("search_grep failed: %w", cmdErr)
		}
		return "No matches found.", nil
	}

	re, err := regexp.Compile(args.Pattern)
	if err != nil {
		return "", fmt.Errorf("invalid regex: %w", err)
	}

	var results []string
	filepath.WalkDir(args.Path, func(p string, d os.DirEntry, err error) error {
		if err != nil || len(results) >= 50 || d.IsDir() {
			return nil
		}
		data, _, err := readBoundedFile(p, maxFileReadBytes)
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
		var fzfErr bytes.Buffer
		fzfCmd.Stdout = &out
		fzfCmd.Stderr = &fzfErr

		if err := findCmd.Start(); err != nil {
			_ = w.Close()
			return "", fmt.Errorf("fuzzy_find failed to start 'find': %w", err)
		}
		if err := fzfCmd.Start(); err != nil {
			_ = w.Close()
			_ = findCmd.Wait()
			return "", fmt.Errorf("fuzzy_find failed to start 'fzf': %w", err)
		}
		findErr := findCmd.Wait()
		_ = w.Close()
		fzfWaitErr := fzfCmd.Wait()

		res := strings.TrimSpace(out.String())
		if res != "" {
			return res, nil
		}
		// fzf filter mode exits 1 for "no match" (a legitimate empty result) and
		// 2 for a real error. Surface genuine process failures instead of
		// reporting them as an empty success.
		if fzfWaitErr != nil {
			var ee *exec.ExitError
			if errors.As(fzfWaitErr, &ee) && ee.ExitCode() == 1 {
				return "No matches.", nil
			}
			return "", fmt.Errorf("fuzzy_find failed: %s (%w)", strings.TrimSpace(fzfErr.String()), fzfWaitErr)
		}
		if findErr != nil {
			return "", fmt.Errorf("fuzzy_find file listing failed: %w", findErr)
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
