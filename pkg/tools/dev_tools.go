package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
)

// CodeEditorTool edits files inside the workspace. An empty WorkspaceRoot
// resolves to the process working directory at execution time, matching the
// apply_patch workspace root used in interactive and headless runs.
type CodeEditorTool struct {
	WorkspaceRoot string
}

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
			Description: "Advanced code file editing (read range, full overwrite, or unique chunk replacement).",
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
					"target_chunk": map[string]any{"type": "string", "description": "Exact, unique text chunk to replace when action is 'replace_chunk'."},
					"start_line":   map[string]any{"type": "integer", "description": "Start line number when action is 'read'."},
					"end_line":     map[string]any{"type": "integer", "description": "End line number when action is 'read'."},
				},
				"required": []string{"action", "filepath"},
			},
		},
	}
}

func (t *CodeEditorTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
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
		// Bounded read: never dump an unbounded file into context. Reads are not
		// workspace-contained, but the returned body is capped and labelled.
		data, truncated, err := readBoundedFile(args.Filepath, maxFileReadBytes)
		if err != nil {
			return "", fmt.Errorf("error reading file: %w", err)
		}
		lines := strings.Split(string(data), "\n")
		if args.StartLine > 0 || args.EndLine > 0 {
			start := args.StartLine - 1
			if start < 0 {
				start = 0
			}
			if start >= len(lines) {
				return "", fmt.Errorf("start line %d exceeds the readable window of %d lines", args.StartLine, len(lines))
			}
			end := args.EndLine
			if end <= 0 || end > len(lines) {
				end = len(lines)
			}
			section := strings.Join(lines[start:end], "\n")
			if truncated {
				section += fmt.Sprintf("\n... [read stopped at %d bytes; file is larger — narrow the range]", maxFileReadBytes)
			}
			return section, nil
		}
		out := string(data)
		if truncated {
			out += fmt.Sprintf("\n... [read stopped at %d bytes; file is larger — request a line range or read_tool_artifact]", maxFileReadBytes)
		}
		return out, nil

	case "write":
		target, err := containWriteTarget(t.WorkspaceRoot, args.Filepath)
		if err != nil {
			return "", err
		}
		if err := ensureWritableParent(target); err != nil {
			return "", fmt.Errorf("error preparing directory: %w", err)
		}
		mode := fileModeForWrite(target)
		if err := atomicPatchWrite(target, []byte(args.Content), mode); err != nil {
			return "", fmt.Errorf("error writing file: %w", err)
		}
		return fmt.Sprintf("Successfully wrote %d bytes to '%s'.", len(args.Content), args.Filepath), nil

	case "replace_chunk":
		if args.TargetChunk == "" {
			return "", fmt.Errorf("'target_chunk' parameter is required for replace_chunk action")
		}
		target, err := containWriteTarget(t.WorkspaceRoot, args.Filepath)
		if err != nil {
			return "", err
		}
		data, truncated, err := readBoundedFile(target, maxFileReadBytes)
		if err != nil {
			return "", fmt.Errorf("error reading file: %w", err)
		}
		if truncated {
			return "", fmt.Errorf("file '%s' exceeds %d bytes; replace_chunk needs the whole file — use apply_patch", args.Filepath, maxFileReadBytes)
		}
		content := string(data)
		count := strings.Count(content, args.TargetChunk)
		if count == 0 {
			return "", fmt.Errorf("specified 'target_chunk' was not found in '%s'. Ensure indentation, line breaks, and spacing match exactly", args.Filepath)
		}
		if count > 1 {
			return "", fmt.Errorf("'target_chunk' matched %d times in '%s'; provide a unique chunk or use apply_patch", count, args.Filepath)
		}
		updated := strings.Replace(content, args.TargetChunk, args.Content, 1)
		if err := ensureWritableParent(target); err != nil {
			return "", fmt.Errorf("error preparing directory: %w", err)
		}
		mode := fileModeForWrite(target)
		if err := atomicPatchWrite(target, []byte(updated), mode); err != nil {
			return "", fmt.Errorf("error updating file: %w", err)
		}
		return fmt.Sprintf("Successfully replaced target chunk inside '%s'.", args.Filepath), nil

	default:
		return "", fmt.Errorf("unknown code_editor action '%s'", args.Action)
	}
}

// ensureWritableParent creates the containing directory for a contained target,
// refusing when an existing parent is not a directory.
func ensureWritableParent(target string) error {
	dir := filepath.Dir(target)
	info, err := os.Stat(dir)
	if err == nil {
		if !info.IsDir() {
			return fmt.Errorf("%q is not a directory", dir)
		}
		return nil
	}
	if !errors.Is(err, os.ErrNotExist) {
		return err
	}
	return os.MkdirAll(dir, 0755)
}

// RegexEditTool allows agents to perform regex-based substitutions in a file
type RegexEditTool struct {
	WorkspaceRoot string
}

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
	if err := ctx.Err(); err != nil {
		return "", err
	}
	var params struct {
		Filepath    string `json:"filepath"`
		Pattern     string `json:"pattern"`
		Replacement string `json:"replacement"`
	}

	if err := json.Unmarshal(args, &params); err != nil {
		return "", fmt.Errorf("invalid arguments: %v", err)
	}

	target, err := containWriteTarget(t.WorkspaceRoot, params.Filepath)
	if err != nil {
		return "", err
	}

	re, err := regexp.Compile(params.Pattern)
	if err != nil {
		return "", fmt.Errorf("invalid regex pattern '%s': %v", params.Pattern, err)
	}

	data, truncated, err := readBoundedFile(target, maxFileReadBytes)
	if err != nil {
		return "", fmt.Errorf("failed to read file '%s': %v", params.Filepath, err)
	}
	if truncated {
		return "", fmt.Errorf("file '%s' exceeds %d bytes; regex edit needs the whole file — use apply_patch", params.Filepath, maxFileReadBytes)
	}

	content := string(data)
	if !re.MatchString(content) {
		return "", fmt.Errorf("regex pattern '%s' did not match any content in the file", params.Pattern)
	}

	newContent := re.ReplaceAllString(content, params.Replacement)

	if err := atomicPatchWrite(target, []byte(newContent), fileModeForWrite(target)); err != nil {
		return "", fmt.Errorf("failed to write file '%s': %v", params.Filepath, err)
	}

	return fmt.Sprintf("Successfully modified file '%s' using regex pattern.", params.Filepath), nil
}

type FileWriteTools struct {
	WorkspaceRoot string
}

// IsDangerous reports the per-tool authorization for the write group. Both
// write operations mutate the workspace, so both require authorization.
func (f *FileWriteTools) IsDangerous(toolName string) bool {
	return true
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

// canonicalArgKey maps a raw argument key to a canonical field, normalizing case
// and underscores. It is the single path/content alias table shared by the file
// payload decoder and the read-tool argument parser.
func canonicalArgKey(key string) string {
	norm := strings.ToLower(strings.ReplaceAll(key, "_", ""))
	switch norm {
	case "filepath", "path", "filename", "file", "target":
		return "path"
	case "content", "text", "body", "code":
		return "content"
	}
	return ""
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
		switch canonicalArgKey(k) {
		case "path":
			f.Filepath = str
		case "content":
			f.Content = str
		}
	}
	return nil
}

// ParseBatchWriteArgs parses batch/single write arguments. Canonical JSON is
// authoritative; invalid payloads are repaired only through the shared
// SanitizeJSONRawArgs normalizer — no regex-slicing fabrication and no debug
// trace leakage into tool results.
func ParseBatchWriteArgs(rawArgs json.RawMessage) ([]FilePayload, error) {
	var wrapper struct {
		Files []FilePayload `json:"files"`
	}
	if err := json.Unmarshal(rawArgs, &wrapper); err == nil && len(wrapper.Files) > 0 {
		return wrapper.Files, nil
	}
	var single FilePayload
	if err := json.Unmarshal(rawArgs, &single); err == nil && strings.TrimSpace(single.Filepath) != "" {
		return []FilePayload{single}, nil
	}

	// Compatibility repair for invalid payloads only.
	rawStr := string(rawArgs)
	sanitized := SanitizeJSONRawArgs(rawStr)
	if sanitized != rawStr {
		var retryWrapper struct {
			Files []FilePayload `json:"files"`
		}
		if err := json.Unmarshal([]byte(sanitized), &retryWrapper); err == nil && len(retryWrapper.Files) > 0 {
			return retryWrapper.Files, nil
		}
		var retrySingle FilePayload
		if err := json.Unmarshal([]byte(sanitized), &retrySingle); err == nil && strings.TrimSpace(retrySingle.Filepath) != "" {
			return []FilePayload{retrySingle}, nil
		}
	}

	return nil, errors.New("batch write arguments could not be parsed as a files array or a single {path, content} object")
}

// execute preflights every target (containment, empty content, duplicate) before
// writing any file, honours ctx, and returns a real error on any failure so the
// agent can distinguish success from failure.
func (f *FileWriteTools) execute(ctx context.Context, files []FilePayload) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}

	type preparedWrite struct {
		target  string
		rel     string
		content []byte
		mode    os.FileMode
	}

	prepared := make([]preparedWrite, 0, len(files))
	seen := map[string]bool{}
	for _, file := range files {
		if strings.TrimSpace(file.Filepath) == "" {
			continue
		}
		target, err := containWriteTarget(f.WorkspaceRoot, file.Filepath)
		if err != nil {
			return "", err
		}
		if strings.TrimSpace(file.Content) == "" {
			return "", fmt.Errorf("file %q has empty 'content'; provide the full file contents", file.Filepath)
		}
		if seen[target] {
			return "", fmt.Errorf("duplicate write target %q", file.Filepath)
		}
		seen[target] = true
		prepared = append(prepared, preparedWrite{target: target, rel: file.Filepath, content: []byte(file.Content), mode: fileModeForWrite(target)})
	}

	if len(prepared) == 0 {
		return "", errors.New("no valid file entries provided")
	}

	results := make([]string, 0, len(prepared))
	for i, p := range prepared {
		if err := ctx.Err(); err != nil {
			return "", fmt.Errorf("batch write canceled after %d of %d writes: %w", i, len(prepared), err)
		}
		if err := ensureWritableParent(p.target); err != nil {
			return "", fmt.Errorf("prepare %q: %w", p.rel, err)
		}
		if err := atomicPatchWrite(p.target, p.content, p.mode); err != nil {
			return "", fmt.Errorf("write %q: %w", p.rel, err)
		}
		results = append(results, fmt.Sprintf("✔ %s (%d bytes)", p.rel, len(p.content)))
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
		return f.execute(ctx, files)

	default:
		return "", fmt.Errorf("unknown tool name: %s", toolName)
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
