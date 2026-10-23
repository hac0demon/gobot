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

	// Sanitize raw arguments to fix unescaped newlines and quotes before unmarshaling
	sanitized := []byte(SanitizeJSONRawArgs(string(rawArgs)))

	if err := json.Unmarshal(sanitized, &args); err != nil {
		return "", fmt.Errorf("failed to parse code_editor arguments: %w", err)
	}

	switch strings.ToLower(args.Action) {
	case "read":
		data, err := os.ReadFile(args.Filepath)
		if err != nil {
			return "", fmt.Errorf("error reading file: %w", err)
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
				return "", fmt.Errorf("start line %d exceeds file length of %d lines", args.StartLine, len(lines))
			}
			return strings.Join(lines[start:end], "\n"), nil
		}
		return string(data), nil

	case "write":
		if err := os.WriteFile(args.Filepath, []byte(args.Content), 0644); err != nil {
			return "", fmt.Errorf("error writing file: %w", err)
		}
		fmt.Printf("\033[32m✔ [code_editor] Overwrote '%s' (%d bytes)\033[0m\n", args.Filepath, len(args.Content))
		return fmt.Sprintf("Successfully wrote %d bytes to '%s'.", len(args.Content), args.Filepath), nil

	case "replace_chunk":
		if args.TargetChunk == "" {
			return "", fmt.Errorf("'target_chunk' parameter is required for replace_chunk action")
		}
		data, err := os.ReadFile(args.Filepath)
		if err != nil {
			return "", fmt.Errorf("error reading file: %w", err)
		}

		// Normalize line endings to prevent OS-level mismatch failures
		fileStr := strings.ReplaceAll(string(data), "\r\n", "\n")
		targetChunk := strings.ReplaceAll(args.TargetChunk, "\r\n", "\n")

		if !strings.Contains(fileStr, targetChunk) {
			return "", fmt.Errorf("specified 'target_chunk' was not found in '%s'. Ensure indentation, line breaks, and spacing match exactly", args.Filepath)
		}

		updated := strings.Replace(fileStr, targetChunk, args.Content, 1)
		if err := os.WriteFile(args.Filepath, []byte(updated), 0644); err != nil {
			return "", fmt.Errorf("error updating file: %w", err)
		}

		fmt.Printf("\033[32m✔ [code_editor] Replaced chunk in '%s'\033[0m\n", args.Filepath)
		return fmt.Sprintf("Successfully replaced target chunk inside '%s'.", args.Filepath), nil

	default:
		return "", fmt.Errorf("unknown code_editor action '%s'", args.Action)
	}
}

// RegexEditTool allows agents to perform regex-based substitutions in a file
type RegexEditTool struct{}

func (t *RegexEditTool) Name() string      { return "modify_file_regex" }
func (t *RegexEditTool) IsDangerous() bool { return true }

func (t *RegexEditTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Modify a file by replacing content that matches a regular expression. Use this when 'replace_chunk' in 'code_editor' fails due to whitespace mismatch.",
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"filepath": map[string]interface{}{
						"type":        "string",
						"description": "Path to the file to modify.",
					},
					"pattern": map[string]interface{}{
						"type":        "string",
						"description": "The regular expression to match. Note: JSON requires escaping backslashes (e.g. \\\\s+).",
					},
					"replacement": map[string]interface{}{
						"type":        "string",
						"description": "The string to replace the matched content with. Use $1, $2 for capture groups.",
					},
				},
				"required": []string{"filepath", "pattern", "replacement"},
			},
		},
	}
}

func (t *RegexEditTool) Execute(ctx context.Context, args json.RawMessage) (string, error) {
	var params struct {
		Filepath    string `json:"filepath"`
		Pattern     string `json:"pattern"`
		Replacement string `json:"replacement"`
	}

	if err := json.Unmarshal(args, &params); err != nil {
		return "", fmt.Errorf("invalid arguments: %v", err)
	}

	data, err := os.ReadFile(params.Filepath)
	if err != nil {
		return "", fmt.Errorf("failed to read file '%s': %v", params.Filepath, err)
	}

	re, err := regexp.Compile(params.Pattern)
	if err != nil {
		return "", fmt.Errorf("invalid regex pattern '%s': %v", params.Pattern, err)
	}

	content := string(data)
	if !re.MatchString(content) {
		return "", fmt.Errorf("regex pattern '%s' did not match any content in the file", params.Pattern)
	}

	newContent := re.ReplaceAllString(content, params.Replacement)

	if err := os.WriteFile(params.Filepath, []byte(newContent), 0644); err != nil {
		return "", fmt.Errorf("failed to write file '%s': %v", params.Filepath, err)
	}

	return fmt.Sprintf("Successfully modified file '%s' using regex pattern.", params.Filepath), nil
}

func (t *BatchWriteFilesTool) Name() string      { return "batch_write_files" }
func (t *BatchWriteFilesTool) IsDangerous() bool { return true }

type FileWriteTools struct{}

func (f *FileWriteTools) IsDangerous(toolName string) bool {
	return true // Both write operations require authorization
}

func (f *FileWriteTools) Definitions() []ToolDefinition {
	return []ToolDefinition{
		{
			Type: "function",
			Function: FunctionDef{
				Name:        "write_file",
				Description: "Write or overwrite a single file.",
				Parameters: json.RawMessage(`{
					"type": "object",
					"properties": {
						"path": {"type": "string"},
						"content": {"type": "string"}
					},
					"required": ["path", "content"]
				}`),
			},
		},
		{
			Type: "function",
			Function: FunctionDef{
				Name:        "batch_write_files",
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
		},
	}
}

// SanitizeJSONRawArgs cleans Gemma pseudo-tokens, unquoted keys, raw newlines, and unescaped quotes inside code content
func SanitizeJSONRawArgs(input string) string {
	// Valid JSON is canonical tool input. Never rewrite markers, quotes, or code
	// inside its string values; compatibility repair is only for invalid payloads.
	if json.Valid([]byte(input)) {
		return input
	}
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

// UnmarshalJSON normalizes key aliases ("path" -> "filepath", "text" -> "content")
func (f *FilePayload) UnmarshalJSON(data []byte) error {
	var raw map[string]interface{}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	for k, v := range raw {
		str, ok := v.(string)
		if !ok {
			continue
		}
		norm := strings.ToLower(strings.ReplaceAll(k, "_", ""))
		switch norm {
		case "filepath", "path", "filename", "file", "target":
			f.Filepath = str
		case "content", "text", "body", "code":
			f.Content = str
		}
	}
	return nil
}

func extractSingleFilePayload(raw string) (*FilePayload, []string) {
	var trace []string
	cleaned := strings.ReplaceAll(raw, `<|"|>`, `"`)
	cleaned = strings.TrimSpace(cleaned)

	trace = append(trace, fmt.Sprintf("Cleaned raw payload length: %d chars", len(cleaned)))

	// 1. Locate filepath / path property anywhere in the payload
	pathRegex := regexp.MustCompile(`(?i)"?(?:filepath|path|filename|target)"?\s*[:=]\s*["']?([^"'\r\n,}]+)["']?`)
	pathMatches := pathRegex.FindStringSubmatchIndex(cleaned)

	if len(pathMatches) < 4 {
		trace = append(trace, "❌ Path regex failed: could not locate filepath/path key pattern")
		return nil, trace
	}

	pathStart := pathMatches[0]
	pathEnd := pathMatches[1]
	pathVal := strings.TrimSpace(cleaned[pathMatches[2]:pathMatches[3]])
	pathVal = strings.Trim(pathVal, `"'`)

	if pathVal == "" {
		trace = append(trace, "❌ Path extraction failed: matched path key but value was empty")
		return nil, trace
	}

	trace = append(trace, fmt.Sprintf("✔ Extracted path: %q (bounds: %d..%d)", pathVal, pathStart, pathEnd))

	// 2. Extract script content relative to path location
	var content string
	contentKeyRegex := regexp.MustCompile(`(?i)"?(?:content|body|code|text)"?\s*[:=]\s*"?`)
	contentKeyMatches := contentKeyRegex.FindStringIndex(cleaned)

	if contentKeyMatches != nil {
		contentStart := contentKeyMatches[1]
		if contentStart < pathStart {
			content = cleaned[contentStart:pathStart]
		} else {
			content = cleaned[pathEnd:]
		}
	} else {
		// Keyless content layout: entire prefix before path parameter is script content
		if pathStart > 0 {
			content = cleaned[:pathStart]
		} else {
			content = cleaned[pathEnd:]
		}
	}

	// 3. Strip outer JSON structural brackets/commas
	content = strings.TrimSpace(content)
	content = regexp.MustCompile(`(?s)^[\{\["'\s:,]+`).ReplaceAllString(content, "")
	content = regexp.MustCompile(`(?s)[\}\]"'\s,]+$`).ReplaceAllString(content, "")

	// 4. Restore standard escape sequences
	content = strings.ReplaceAll(content, `\n`, "\n")
	content = strings.ReplaceAll(content, `\t`, "\t")
	content = strings.ReplaceAll(content, `\r`, "\r")
	content = strings.ReplaceAll(content, `\"`, `"`)
	content = strings.ReplaceAll(content, `\\`, `\`)

	trace = append(trace, fmt.Sprintf("✔ Processed content payload (%d chars)", len(content)))

	return &FilePayload{
		Filepath: pathVal,
		Content:  content,
	}, trace
}

func ParseBatchWriteArgs(rawArgs json.RawMessage) ([]FilePayload, error) {
	rawStr := string(rawArgs)
	var diagnostics []string

	// 1. Standard Unmarshal Attempts
	var wrapper struct {
		Files []FilePayload `json:"files"`
	}
	if err := json.Unmarshal(rawArgs, &wrapper); err == nil && len(wrapper.Files) > 0 {
		return wrapper.Files, nil
	}

	var single FilePayload
	if err := json.Unmarshal(rawArgs, &single); err == nil && single.Filepath != "" && strings.TrimSpace(single.Content) != "" {
		return []FilePayload{single}, nil
	}

	// 2. Fallback Structural Extraction with Debug Trace
	payload, traceLogs := extractSingleFilePayload(rawStr)
	if payload != nil && payload.Filepath != "" && strings.TrimSpace(payload.Content) != "" {
		return []FilePayload{*payload}, nil
	}

	diagnostics = append(diagnostics, "Fallback extractor trace:")
	for _, log := range traceLogs {
		diagnostics = append(diagnostics, "  └─ "+log)
	}

	payloadSnippet := rawStr
	if len(payloadSnippet) > 250 {
		payloadSnippet = payloadSnippet[:250] + "... [TRUNCATED]"
	}

	return nil, fmt.Errorf(
		"JSON parsing failed across all strategies\n"+
			"  ┌─ Payload Snippet: %s\n"+
			"  └─ Diagnostic Failures:\n     • %s",
		payloadSnippet,
		strings.Join(diagnostics, "\n     • "),
	)
}

func execute(ctx context.Context, files []FilePayload) (string, error) {

	var results []string
	var hasError bool

	for _, f := range files {
		targetPath := f.Filepath
		if targetPath == "" {
			continue
		}

		// Reject empty content payloads to prevent 0-byte file creation
		if strings.TrimSpace(f.Content) == "" {
			results = append(results, fmt.Sprintf("❌ %s: Error - 'content' argument is empty or missing. You must provide the full file contents in the 'content' field.", targetPath))
			hasError = true
			continue
		}

		_ = os.MkdirAll(filepath.Dir(targetPath), 0755)
		if err := os.WriteFile(targetPath, []byte(f.Content), 0644); err != nil {
			results = append(results, fmt.Sprintf("❌ %s: %v", targetPath, err))
			hasError = true
		} else {
			results = append(results, fmt.Sprintf("✔ %s (%d bytes)", targetPath, len(f.Content)))
		}
	}

	if len(results) == 0 {
		return "Error: No valid file entries provided.", nil
	}

	// If content was missing, inform the agent so it retries with complete arguments
	if hasError {
		return fmt.Sprintf("Tool Execution Warning:\n%s\n\nPlease re-run batch_write_files with non-empty content.", strings.Join(results, "\n")), nil
	}

	return strings.Join(results, "\n"), nil
}

func (f *FileWriteTools) ExecuteTool(ctx context.Context, toolName string, rawArgs json.RawMessage) (string, error) {
	switch toolName {
	case "write_file", "batch_write_files":
		files, err := ParseBatchWriteArgs(rawArgs)
		if err != nil {
			return "", fmt.Errorf("failed to parse %s arguments: %w", toolName, err)
		}
		return execute(ctx, files) // Fixed: Changed 'Execute' to 'executeWriteFiles'

	default:
		return "", fmt.Errorf("unknown tool name: %s", toolName)
	}
}
