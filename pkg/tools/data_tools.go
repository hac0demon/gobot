package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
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
		if err == nil && len(out) > 0 {
			return strings.TrimSpace(string(out)), nil
		}
		return fmt.Sprintf("Query execution failed: %s", string(out)), nil
	}

	data, err := os.ReadFile(args.Filepath)
	if err != nil {
		return fmt.Sprintf("Error reading file: %v", err), nil
	}

	var jsonObj map[string]any
	if err := json.Unmarshal(data, &jsonObj); err != nil {
		return fmt.Sprintf("Fallback supports simple JSON. Binary '%s' recommended: %v", binary, err), nil
	}

	out, _ := json.MarshalIndent(jsonObj, "", "  ")
	return string(out), nil
}
