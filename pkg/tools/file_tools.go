package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"gobot/pkg/rules"
	"os"
	"path/filepath"
	"regexp"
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

// extractPathFromMap resolves common file-path key aliases case-insensitively
func extractPathFromMap(m map[string]interface{}) string {
	for k, v := range m {
		normKey := strings.ToLower(strings.ReplaceAll(k, "_", ""))
		if val, ok := v.(string); ok && val != "" {
			switch normKey {
			case "path", "file", "filepath", "filename", "target", "namepattern":
				return val
			}
		}
	}
	return ""
}

func (t *ReadLocalFileTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	// 1. Parse payload into flexible argument map using ParseToolArgs
	argsMap := ParseToolArgs(string(rawArgs))
	path := extractPathFromMap(argsMap)

	path = strings.TrimSpace(path)
	if path == "" || path == "." {
		return "Error: No valid file path provided. Specify a valid path in arguments (e.g., {\"path\": \"file.txt\"}).", nil
	}

	cleanPath := filepath.Clean(path)
	data, err := os.ReadFile(cleanPath)
	if err != nil {
		if os.IsNotExist(err) || strings.Contains(err.Error(), "no such file") {
			dir := filepath.Dir(cleanPath)
			if dir == "" {
				dir = "."
			}
			targetBase := strings.ToLower(filepath.Base(cleanPath))

			// Scan directory for close matches/typos
			var suggestions []string
			if entries, readErr := os.ReadDir(dir); readErr == nil {
				for _, entry := range entries {
					if entry.IsDir() {
						continue
					}
					name := entry.Name()
					lowerName := strings.ToLower(name)

					if strings.Contains(lowerName, "command") || strings.Contains(targetBase, "command") ||
						(len(targetBase) >= 4 && strings.Contains(lowerName, targetBase[:4])) {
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
		return fmt.Sprintf("Error reading file '%s': %v", cleanPath, err), nil
	}

	fileContent := string(data)

	// 2. Inject On-Demand (JIT) Path-Scoped Rules if present
	if t.RuleReg != nil {
		if matchedRules := t.RuleReg.GetMatchingRules(cleanPath); matchedRules != "" {
			fileContent += matchedRules
		}
	}

	return fileContent, nil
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
	// 1. Try standard unmarshal ([]string)
	var args struct {
		Filepaths []string `json:"filepaths"`
	}

	if err := json.Unmarshal(rawArgs, &args); err != nil {
		// 2. Fallback: LLM sent a single string instead of an array ({"filepaths": "file.txt"})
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
		return "Error: No filepaths provided.", nil
	}

	var sb strings.Builder
	for _, fp := range args.Filepaths {
		cleanPath := strings.TrimSpace(fp)
		if cleanPath == "" {
			continue
		}

		data, err := os.ReadFile(cleanPath)
		if err != nil {
			sb.WriteString(fmt.Sprintf("--- File: %s ---\nError reading file: %v\n\n", cleanPath, err))
		} else {
			content := string(data)
			// Truncate excessively massive individual files to prevent context explosion
			if len(content) > 16000 {
				content = content[:16000] + "\n... [File content truncated due to size limit] ..."
			}
			// Wrap in standard code blocks so the LLM parses it as code, not raw tokens
			sb.WriteString(fmt.Sprintf("--- File: %s ---\n```\n%s\n```\n\n", cleanPath, content))
		}
	}

	return strings.TrimSpace(sb.String()), nil
}
