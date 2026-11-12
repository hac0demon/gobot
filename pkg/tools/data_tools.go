package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os/exec"
	"strings"
)

type ProcessDataQueryTool struct{}

func (t *ProcessDataQueryTool) Name() string      { return "process_data_query" }
func (t *ProcessDataQueryTool) IsDangerous() bool { return false }

func (t *ProcessDataQueryTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Extract fields from JSON/YAML files using 'jq' or 'yq' style filters.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"filepath": map[string]any{"type": "string", "description": "Path to target file."},
					"query":    map[string]any{"type": "string", "description": "Filter syntax string (e.g. '.name')."},
				},
				"required": []string{"filepath", "query"},
			},
		},
	}
}

func (t *ProcessDataQueryTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Filepath string `json:"filepath"`
		Query    string `json:"query"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}

	isYAML := strings.HasSuffix(args.Filepath, ".yaml") || strings.HasSuffix(args.Filepath, ".yml")
	binary := "jq"
	if isYAML {
		binary = "yq"
	}

	if _, err := exec.LookPath(binary); err == nil {
		cmd := exec.CommandContext(ctx, binary, args.Query, args.Filepath)
		out, err := cmd.CombinedOutput()
		if err != nil {
			return "", fmt.Errorf("%s query failed: %s (%w)", binary, strings.TrimSpace(string(out)), err)
		}
		if len(out) == 0 {
			return "No matching fields found.", nil
		}
		return strings.TrimSpace(string(out)), nil
	}

	data, truncated, err := readBoundedFile(args.Filepath, maxFileReadBytes)
	if err != nil {
		return "", fmt.Errorf("error reading file: %w", err)
	}
	if truncated {
		return "", fmt.Errorf("file '%s' exceeds %d bytes; install '%s' for large-file queries", args.Filepath, maxFileReadBytes, binary)
	}

	var jsonObj map[string]any
	if err := json.Unmarshal(data, &jsonObj); err != nil {
		return "", fmt.Errorf("fallback supports simple JSON objects; binary '%s' recommended: %w", binary, err)
	}

	out, err := json.MarshalIndent(jsonObj, "", "  ")
	if err != nil {
		return "", fmt.Errorf("failed to serialize JSON: %w", err)
	}
	return string(out), nil
}
