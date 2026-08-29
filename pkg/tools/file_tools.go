package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// --- Read File Tool ---
type ReadLocalFileTool struct{}

func (t *ReadLocalFileTool) Name() string      { return "read_local_file" }
func (t *ReadLocalFileTool) IsDangerous() bool { return false }

func (t *ReadLocalFileTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Reads and returns the complete plain-text context of a local file.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"filepath": map[string]any{"type": "string", "description": "Relative or absolute file path."},
				},
				"required": []string{"filepath"},
			},
		},
	}
}

func (t *ReadLocalFileTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Path string `json:"path"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}

	cleanPath := filepath.Clean(args.Path)
	data, err := os.ReadFile(cleanPath)
	if err != nil {
		if os.IsNotExist(err) {
			dir := filepath.Dir(cleanPath)
			targetName := strings.ToLower(filepath.Base(cleanPath))

			// Scan directory for similar file names
			var suggestions []string
			if entries, readErr := os.ReadDir(dir); readErr == nil {
				for _, entry := range entries {
					name := entry.Name()
					lowerName := strings.ToLower(name)
					// Match substring or common typo length
					if strings.Contains(lowerName, "command") || strings.Contains(lowerName, targetName[:min(3, len(targetName))]) {
						suggestions = append(suggestions, filepath.Join(dir, name))
					}
				}
			}

			if len(suggestions) > 0 {
				return fmt.Sprintf("Error: File '%s' not found. Did you mean one of these?\n - %s",
					cleanPath, strings.Join(suggestions, "\n - ")), nil
			}
			return fmt.Sprintf("Error: File '%s' does not exist.", cleanPath), nil
		}
		return "", err
	}

	return string(data), nil
}

func min(a, b int) int {
	if a < b {
		return a
	}
	return b
}

// --- Modify File Regex Tool ---
type ModifyFileRegexTool struct{}

func (t *ModifyFileRegexTool) Name() string      { return "modify_file_regex" }
func (t *ModifyFileRegexTool) IsDangerous() bool { return true }

func (t *ModifyFileRegexTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Sed-like in-place file modifications using regex replacement.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"filepath":    map[string]any{"type": "string", "description": "Target file path."},
					"pattern":     map[string]any{"type": "string", "description": "Regex pattern to match."},
					"replacement": map[string]any{"type": "string", "description": "Substitution string."},
				},
				"required": []string{"filepath", "pattern", "replacement"},
			},
		},
	}
}

func (t *ModifyFileRegexTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Filepath    string `json:"filepath"`
		Pattern     string `json:"pattern"`
		Replacement string `json:"replacement"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}

	data, err := os.ReadFile(args.Filepath)
	if err != nil {
		return fmt.Sprintf("Error reading file: %v", err), nil
	}

	re, err := regexp.Compile(args.Pattern)
	if err != nil {
		return fmt.Sprintf("Invalid regex pattern: %v", err), nil
	}

	if !re.Match(data) {
		return "No matching patterns found; file remained unaltered.", nil
	}

	updated := re.ReplaceAllString(string(data), args.Replacement)
	if err := os.WriteFile(args.Filepath, []byte(updated), 0644); err != nil {
		return fmt.Sprintf("Failed writing updates: %v", err), nil
	}

	return fmt.Sprintf("Success! Applied regex substitution in '%s'.", args.Filepath), nil
}

type ReadFilesBatchTool struct{}

func (t *ReadFilesBatchTool) Name() string      { return "read_files_batch" }
func (t *ReadFilesBatchTool) IsDangerous() bool { return false }

func (t *ReadFilesBatchTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Read multiple local files simultaneously in a single turn.",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"filepaths":{"type":"array","items":{"type":"string"}}},"required":["filepaths"]}`),
		},
	}
}

func (t *ReadFilesBatchTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Filepaths []string `json:"filepaths"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}

	var sb strings.Builder
	for _, fp := range args.Filepaths {
		data, err := os.ReadFile(fp)
		if err != nil {
			sb.WriteString(fmt.Sprintf("--- File: %s ---\nError reading file: %v\n\n", fp, err))
		} else {
			sb.WriteString(fmt.Sprintf("--- File: %s ---\n%s\n\n", fp, string(data)))
		}
	}
	return sb.String(), nil
}
