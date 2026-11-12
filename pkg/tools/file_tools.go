package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"gobot/pkg/rules"
	"os"
	"path/filepath"
	"strings"
)

// --- Read File Tool ---
type ReadLocalFileTool struct {
	RuleReg *rules.Registry
}

func NewReadLocalFileTool(ruleReg *rules.Registry) *ReadLocalFileTool {
	return &ReadLocalFileTool{
		RuleReg: ruleReg,
	}
}

func (t *ReadLocalFileTool) Name() string      { return "read_local_file" }
func (t *ReadLocalFileTool) IsDangerous() bool { return false }

func (t *ReadLocalFileTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Reads and returns the plain-text context of a local file, bounded to a fixed byte window.",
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

// ParseToolArgs robustly unmarshals JSON maps, array-wrapped maps, or string arrays
func ParseToolArgs(argsJSON string) map[string]interface{} {
	result := make(map[string]interface{})
	trimmed := strings.TrimSpace(argsJSON)
	if trimmed == "" {
		return result
	}

	// 1. Direct Map: {"path": "commandline.md"}
	if err := json.Unmarshal([]byte(trimmed), &result); err == nil {
		return result
	}

	// 2. Array Wrapped: [{"path": "commandline.md"}] or ["commandline.md"]
	var arr []interface{}
	if err := json.Unmarshal([]byte(trimmed), &arr); err == nil && len(arr) > 0 {
		if firstMap, ok := arr[0].(map[string]interface{}); ok {
			return firstMap
		}
		if firstStr, ok := arr[0].(string); ok {
			result["path"] = firstStr
			result["file"] = firstStr
			result["pattern"] = firstStr
			return result
		}
	}

	// 3. Raw String: "commandline.md"
	raw := strings.Trim(trimmed, "\"'\n\r\t ")
	result["path"] = raw
	result["file"] = raw
	result["pattern"] = raw
	return result
}

// extractPathFromMap resolves common file-path key aliases using the shared
// canonical argument-key table, plus the search-specific "namepattern" alias.
func extractPathFromMap(m map[string]interface{}) string {
	for k, v := range m {
		val, ok := v.(string)
		if !ok || val == "" {
			continue
		}
		norm := strings.ToLower(strings.ReplaceAll(k, "_", ""))
		if canonicalArgKey(k) == "path" || norm == "namepattern" {
			return val
		}
	}
	return ""
}

func (t *ReadLocalFileTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	// 1. Parse payload into flexible argument map using ParseToolArgs
	argsMap := ParseToolArgs(string(rawArgs))
	path := strings.TrimSpace(extractPathFromMap(argsMap))

	if path == "" || path == "." {
		return "", errors.New(`no valid file path provided; specify a path in arguments (e.g., {"path": "file.txt"})`)
	}

	cleanPath := filepath.Clean(path)
	data, truncated, err := readBoundedFile(cleanPath, maxFileReadBytes)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			dir := filepath.Dir(cleanPath)
			if dir == "" {
				dir = "."
			}
			targetBase := strings.ToLower(filepath.Base(cleanPath))

			var suggestions []string
			if entries, readErr := os.ReadDir(dir); readErr == nil {
				for _, entry := range entries {
					if entry.IsDir() {
						continue
					}
					lowerName := strings.ToLower(entry.Name())
					if len(targetBase) >= 4 && strings.Contains(lowerName, targetBase[:4]) {
						suggestions = append(suggestions, filepath.Join(dir, entry.Name()))
					}
				}
			}
			if len(suggestions) > 0 {
				return "", fmt.Errorf("file '%s' not found; did you mean one of these?\n - %s", cleanPath, strings.Join(suggestions, "\n - "))
			}
			return "", fmt.Errorf("file '%s' does not exist", cleanPath)
		}
		return "", fmt.Errorf("error reading file '%s': %w", cleanPath, err)
	}

	fileContent := string(data)
	if truncated {
		fileContent += fmt.Sprintf("\n... [read stopped at %d bytes; file is larger — read a narrower path or use read_tool_artifact]", maxFileReadBytes)
	}

	// 2. Inject On-Demand (JIT) Path-Scoped Rules if present
	if t.RuleReg != nil {
		if matchedRules := t.RuleReg.GetMatchingRules(cleanPath); matchedRules != "" {
			fileContent += matchedRules
		}
	}

	return fileContent, nil
}

type ReadFilesBatchTool struct{}

func (t *ReadFilesBatchTool) Name() string      { return "read_files_batch" }
func (t *ReadFilesBatchTool) IsDangerous() bool { return false }

func (t *ReadFilesBatchTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Read multiple local files simultaneously in a single turn. You MUST provide an array of filepaths, even for a single file.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"filepaths": {
						"type": "array",
						"items": { "type": "string" },
						"description": "List of file paths to read. MUST BE A VALID JSON ARRAY (e.g. [\"file1.txt\"]). NEVER PASS A RAW STRING."
					}
				},
				"required": ["filepaths"]
			}`),
		},
	}
}

func (t *ReadFilesBatchTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Filepaths []string `json:"filepaths"`
	}

	if err := json.Unmarshal(rawArgs, &args); err != nil {
		// Fallback: LLM sent a single string instead of an array ({"filepaths": "file.txt"})
		var singleArg struct {
			Filepaths string `json:"filepaths"`
		}
		if fallbackErr := json.Unmarshal(rawArgs, &singleArg); fallbackErr == nil && singleArg.Filepaths != "" {
			args.Filepaths = []string{singleArg.Filepaths}
		} else {
			return "", fmt.Errorf("invalid arguments: %w", err)
		}
	}

	if len(args.Filepaths) == 0 {
		return "", errors.New("no filepaths provided")
	}

	var sb strings.Builder
	var failures []string
	for _, fp := range args.Filepaths {
		cleanPath := strings.TrimSpace(fp)
		if cleanPath == "" {
			continue
		}
		data, truncated, err := readBoundedFile(cleanPath, maxFileReadBytes)
		if err != nil {
			failures = append(failures, fmt.Sprintf("%s: %v", cleanPath, err))
			continue
		}
		content := string(data)
		if truncated {
			content += fmt.Sprintf("\n... [read stopped at %d bytes; file is larger]", maxFileReadBytes)
		}
		sb.WriteString(fmt.Sprintf("--- File: %s ---\n```\n%s\n```\n\n", cleanPath, content))
	}

	body := strings.TrimSpace(sb.String())
	if len(failures) > 0 {
		if body == "" {
			return "", fmt.Errorf("all reads failed: %s", strings.Join(failures, "; "))
		}
		return body, fmt.Errorf("some files could not be read: %s", strings.Join(failures, "; "))
	}
	if body == "" {
		return "", errors.New("no valid filepaths provided")
	}
	return body, nil
}
