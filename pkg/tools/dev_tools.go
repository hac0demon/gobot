package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

type CodeEditorTool struct{}

type BatchWriteFilesTool struct{}

type FilePayload struct {
	Filepath string `json:"filepath"`
	Content  string `json:"content"`
}

func (t *CodeEditorTool) Name() string      { return "code_editor" }
func (t *CodeEditorTool) IsDangerous() bool { return true }

func (t *CodeEditorTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Advanced code file editing (read range, full overwrite, or chunk replacement).",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"action": map[string]any{
						"type":        "string",
						"description": "Operation type: 'read', 'write', or 'replace_chunk'.",
						"enum":        []string{"read", "write", "replace_chunk"},
					},
					"filepath":     map[string]any{"type": "string", "description": "Target source file path."},
					"content":      map[string]any{"type": "string", "description": "Content for 'write' or replacement for 'replace_chunk'."},
					"target_chunk": map[string]any{"type": "string", "description": "Exact text chunk to replace when action is 'replace_chunk'."},
					"start_line":   map[string]any{"type": "integer", "description": "Start line number when action is 'read'."},
					"end_line":     map[string]any{"type": "integer", "description": "End line number when action is 'read'."},
				},
				"required": []string{"action", "filepath"},
			},
		},
	}
}

func (t *CodeEditorTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Action      string `json:"action"`
		Filepath    string `json:"filepath"`
		Content     string `json:"content"`
		TargetChunk string `json:"target_chunk"`
		StartLine   int    `json:"start_line"`
		EndLine     int    `json:"end_line"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", err
	}

	switch strings.ToLower(args.Action) {
	case "read":
		data, err := os.ReadFile(args.Filepath)
		if err != nil {
			return fmt.Sprintf("Error reading file: %v", err), nil
		}
		lines := strings.Split(string(data), "\n")
		if args.StartLine > 0 || args.EndLine > 0 {
			start := args.StartLine - 1
			if start < 0 {
				start = 0
			}
			end := args.EndLine
			if end <= 0 || end > len(lines) {
				end = len(lines)
			}
			if start >= len(lines) {
				return "Start line exceeds file length.", nil
			}
			return strings.Join(lines[start:end], "\n"), nil
		}
		return string(data), nil

	case "write":
		if err := os.WriteFile(args.Filepath, []byte(args.Content), 0644); err != nil {
			return fmt.Sprintf("Error writing file: %v", err), nil
		}
		return fmt.Sprintf("Successfully wrote %d bytes to '%s'.", len(args.Content), args.Filepath), nil

	case "replace_chunk":
		if args.TargetChunk == "" {
			return "Error: 'target_chunk' parameter is required for replace_chunk action.", nil
		}
		data, err := os.ReadFile(args.Filepath)
		if err != nil {
			return fmt.Sprintf("Error reading file: %v", err), nil
		}
		fileStr := string(data)
		if !strings.Contains(fileStr, args.TargetChunk) {
			return "Error: Specified 'target_chunk' was not found in file.", nil
		}
		updated := strings.Replace(fileStr, args.TargetChunk, args.Content, 1)
		if err := os.WriteFile(args.Filepath, []byte(updated), 0644); err != nil {
			return fmt.Sprintf("Error updating file: %v", err), nil
		}
		return fmt.Sprintf("Successfully replaced target chunk inside '%s'.", args.Filepath), nil

	default:
		return fmt.Sprintf("Unknown code_editor action '%s'.", args.Action), nil
	}
}

func (t *BatchWriteFilesTool) Name() string      { return "batch_write_files" }
func (t *BatchWriteFilesTool) IsDangerous() bool { return true }

func (t *BatchWriteFilesTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Create or overwrite multiple files in a single turn.",
			Parameters: json.RawMessage(`{
				"type": "object",
				"properties": {
					"files": {
						"type": "array",
						"items": {
							"type": "object",
							"properties": {
								"filepath": {"type": "string"},
								"content": {"type": "string"}
							},
							"required": ["filepath", "content"]
						}
					}
				},
				"required": ["files"]
			}`),
		},
	}
}

// SanitizeJSONRawArgs cleans Gemma pseudo-tokens, unquoted keys, raw newlines, and unescaped quotes inside code content
func SanitizeJSONRawArgs(input string) string {
	// 1. Replace Gemma 4 token markers
	s := strings.ReplaceAll(input, `<|"|>`, `"`)

	// 2. Ensure unquoted JSON keys are quoted (e.g. filepath:, content:, files:)
	keyRegex := regexp.MustCompile(`([{,]\s*)([a-zA-Z0-9_]+)\s*:`)
	s = keyRegex.ReplaceAllString(s, `$1"$2":`)

	var buf bytes.Buffer
	buf.Grow(len(s))

	inString := false
	escaped := false

	for i := 0; i < len(s); i++ {
		b := s[i]

		if inString {
			if escaped {
				escaped = false
				buf.WriteByte(b)
			} else if b == '\\' {
				escaped = true
				buf.WriteByte(b)
			} else if b == '"' {
				// Look ahead to verify if quote structurally closes the string or is internal unescaped code
				isClosing := false
				for j := i + 1; j < len(s); j++ {
					next := s[j]
					if next == ' ' || next == '\t' || next == '\n' || next == '\r' {
						continue
					}
					if next == ',' || next == '}' || next == ']' || next == ':' {
						isClosing = true
					}
					break
				}

				if isClosing {
					inString = false
					buf.WriteByte(b)
				} else {
					buf.WriteString(`\"`)
				}
			} else if b == '\n' {
				buf.WriteString(`\n`)
			} else if b == '\r' {
				buf.WriteString(`\r`)
			} else if b == '\t' {
				buf.WriteString(`\t`)
			} else {
				buf.WriteByte(b)
			}
		} else {
			if b == '"' {
				inString = true
			}
			buf.WriteByte(b)
		}
	}

	return buf.String()
}

// ParseBatchWriteArgs extracts files flexibly across wrapper, array, and single-object payloads
func ParseBatchWriteArgs(rawArgs json.RawMessage) ([]FilePayload, error) {
	sanitized := []byte(SanitizeJSONRawArgs(string(rawArgs)))

	// 1. Standard: {"files": [{"filepath": "...", "content": "..."}]}
	var wrapper struct {
		Files []FilePayload `json:"files"`
	}
	if err := json.Unmarshal(sanitized, &wrapper); err == nil && len(wrapper.Files) > 0 {
		return wrapper.Files, nil
	}

	// 2. Array-wrapped object: [{"files": [...]}]
	var arrWrapper []struct {
		Files []FilePayload `json:"files"`
	}
	if err := json.Unmarshal(sanitized, &arrWrapper); err == nil && len(arrWrapper) > 0 && len(arrWrapper[0].Files) > 0 {
		return arrWrapper[0].Files, nil
	}

	// 3. Direct array: [{"filepath": "...", "content": "..."}]
	var directArr []FilePayload
	if err := json.Unmarshal(sanitized, &directArr); err == nil && len(directArr) > 0 {
		return directArr, nil
	}

	// 4. Single payload: {"filepath": "...", "content": "..."}
	var single FilePayload
	if err := json.Unmarshal(sanitized, &single); err == nil && (single.Filepath != "") {
		return []FilePayload{single}, nil
	}

	return nil, fmt.Errorf("invalid or unparseable batch_write_files JSON payload")
}

func (t *BatchWriteFilesTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	files, err := ParseBatchWriteArgs(rawArgs)
	if err != nil {
		return "", fmt.Errorf("failed to parse batch_write_files args: %w", err)
	}

	var results []string
	for _, f := range files {
		targetPath := f.Filepath
		if targetPath == "" {
			continue
		}

		_ = os.MkdirAll(filepath.Dir(targetPath), 0755)
		if err := os.WriteFile(targetPath, []byte(f.Content), 0644); err != nil {
			results = append(results, fmt.Sprintf("❌ %s: %v", targetPath, err))
		} else {
			results = append(results, fmt.Sprintf("✔ %s (%d bytes)", targetPath, len(f.Content)))
		}
	}

	if len(results) == 0 {
		return "Error: No valid file entries provided.", nil
	}

	return strings.Join(results, "\n"), nil
}
