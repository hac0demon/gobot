package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"strings"
	"unicode/utf8"
)

const (
	defaultArtifactReadBytes = 8192
	maxArtifactReadBytes     = 65536
	maxArtifactSearchBytes   = 1 << 20
	maxArtifactSearchHits    = 20
)

// ReadToolArtifactTool reads a bounded page from an artifact in a session artifact directory.
type ReadToolArtifactTool struct{ ArtifactDir string }

func NewReadToolArtifactTool(artifactDir string) *ReadToolArtifactTool {
	return &ReadToolArtifactTool{ArtifactDir: artifactDir}
}
func (t *ReadToolArtifactTool) Name() string      { return "read_tool_artifact" }
func (t *ReadToolArtifactTool) IsDangerous() bool { return false }
func (t *ReadToolArtifactTool) Definition() ToolDefinition {
	return ToolDefinition{Type: "function", Function: FunctionDef{
		Name: t.Name(), Description: "Read a bounded page from a saved tool output artifact using its short handle (e.g. H-1a2b3c4d) or a legacy full artifact ID.",
		Parameters: map[string]any{"type": "object", "properties": map[string]any{
			"id":           map[string]any{"type": "string", "description": "Artifact handle (e.g. H-1a2b3c4d) or legacy full ID from a tool result."},
			"offset_bytes": map[string]any{"type": "integer", "description": "Byte offset to start reading from."},
			"limit_bytes":  map[string]any{"type": "integer", "description": "Maximum bytes to return (up to 65536)."},
		}, "required": []string{"id"}},
	}}
}
func (t *ReadToolArtifactTool) Execute(_ context.Context, raw json.RawMessage) (string, error) {
	var args struct {
		ID     string `json:"id"`
		Offset int64  `json:"offset_bytes"`
		Limit  int    `json:"limit_bytes"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", fmt.Errorf("parse artifact read arguments: %w", err)
	}
	if args.Offset < 0 {
		return "", fmt.Errorf("offset_bytes must not be negative")
	}
	if args.Limit <= 0 {
		args.Limit = defaultArtifactReadBytes
	}
	if args.Limit > maxArtifactReadBytes {
		args.Limit = maxArtifactReadBytes
	}
	file, info, err := openArtifact(t.ArtifactDir, args.ID)
	if err != nil {
		return "", err
	}
	defer file.Close()
	if args.Offset > info.Size() {
		return "", fmt.Errorf("offset_bytes exceeds artifact size")
	}
	if _, err := file.Seek(args.Offset, io.SeekStart); err != nil {
		return "", err
	}
	data, readErr := io.ReadAll(io.LimitReader(file, int64(args.Limit+4)))
	if readErr != nil {
		return "", readErr
	}
	pageOffset := args.Offset
	if args.Offset > 0 {
		original := len(data)
		data = dropUTF8ContinuationPrefix(data)
		pageOffset += int64(original - len(data))
	}
	page, consumed := boundedArtifactPage(data, args.Limit)
	next := pageOffset + int64(consumed)
	return fmt.Sprintf("Artifact %s (%d bytes), page at byte %d; next_offset=%d\n%s", args.ID, info.Size(), pageOffset, next, page), nil
}

// SearchToolArtifactTool searches a bounded byte window and returns paginated byte offsets.
type SearchToolArtifactTool struct{ ArtifactDir string }

func NewSearchToolArtifactTool(artifactDir string) *SearchToolArtifactTool {
	return &SearchToolArtifactTool{ArtifactDir: artifactDir}
}
func (t *SearchToolArtifactTool) Name() string      { return "search_tool_artifact" }
func (t *SearchToolArtifactTool) IsDangerous() bool { return false }
func (t *SearchToolArtifactTool) Definition() ToolDefinition {
	return ToolDefinition{Type: "function", Function: FunctionDef{
		Name: t.Name(), Description: "Search a saved tool output artifact from a byte offset using its short handle (e.g. H-1a2b3c4d) or a legacy full artifact ID.",
		Parameters: map[string]any{"type": "object", "properties": map[string]any{
			"id":           map[string]any{"type": "string", "description": "Artifact handle (e.g. H-1a2b3c4d) or legacy full ID from a tool result."},
			"query":        map[string]any{"type": "string", "description": "Literal text to find."},
			"offset_bytes": map[string]any{"type": "integer", "description": "Byte offset to begin the search."},
			"limit":        map[string]any{"type": "integer", "description": "Maximum matches (up to 20)."},
		}, "required": []string{"id", "query"}},
	}}
}
func (t *SearchToolArtifactTool) Execute(_ context.Context, raw json.RawMessage) (string, error) {
	var args struct {
		ID     string `json:"id"`
		Query  string `json:"query"`
		Offset int64  `json:"offset_bytes"`
		Limit  int    `json:"limit"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", fmt.Errorf("parse artifact search arguments: %w", err)
	}
	if args.Query == "" {
		return "", fmt.Errorf("query must not be empty")
	}
	if len(args.Query) > maxArtifactQueryBytes {
		return "", fmt.Errorf("query exceeds %d bytes", maxArtifactQueryBytes)
	}
	if args.Offset < 0 {
		return "", fmt.Errorf("offset_bytes must not be negative")
	}
	if args.Limit <= 0 {
		args.Limit = 10
	}
	if args.Limit > maxArtifactSearchHits {
		args.Limit = maxArtifactSearchHits
	}
	file, info, err := openArtifact(t.ArtifactDir, args.ID)
	if err != nil {
		return "", err
	}
	defer file.Close()
	if args.Offset > info.Size() {
		return "", fmt.Errorf("offset_bytes exceeds artifact size")
	}
	if _, err := file.Seek(args.Offset, io.SeekStart); err != nil {
		return "", err
	}
	queryOverlap := int64(len(args.Query) - 1)
	if queryOverlap < 0 {
		queryOverlap = 0
	}
	data, err := io.ReadAll(io.LimitReader(file, maxArtifactSearchBytes+queryOverlap+1))
	if err != nil {
		return "", err
	}
	scanBytes := len(data)
	if scanBytes > maxArtifactSearchBytes {
		scanBytes = maxArtifactSearchBytes
	}
	var lines []string
	searchData := string(data)
	searchFrom := 0
	for len(lines) < args.Limit {
		if searchFrom >= scanBytes {
			break
		}
		i := strings.Index(searchData[searchFrom:], args.Query)
		if i < 0 {
			break
		}
		i += searchFrom
		if i >= scanBytes {
			break
		}
		absolute := args.Offset + int64(i)
		start := i - 80
		if start < 0 {
			start = 0
		}
		end := i + len(args.Query) + 120
		if end > len(data) {
			end = len(data)
		}
		snippet := utf8SafeSnippet(data[start:end])
		lines = append(lines, fmt.Sprintf("byte %d: %s", absolute, strings.TrimSpace(snippet)))
		searchFrom = i + len(args.Query)
	}
	next := args.Offset + int64(scanBytes)
	if len(lines) >= args.Limit && searchFrom > 0 && searchFrom < scanBytes {
		next = args.Offset + int64(searchFrom)
	}
	if len(lines) == 0 {
		lines = append(lines, "No matches in this search window.")
	}
	lines = append(lines, fmt.Sprintf("searched_bytes=%d next_offset=%d has_more=%t", scanBytes, next, next < info.Size()))
	return strings.Join(lines, "\n"), nil
}

func openArtifact(dir, id string) (*os.File, os.FileInfo, error) {
	if strings.TrimSpace(dir) == "" {
		return nil, nil, fmt.Errorf("artifact directory is unavailable")
	}
	if !validArtifactToolID(id) {
		return nil, nil, fmt.Errorf("invalid artifact id")
	}
	root, err := os.OpenRoot(dir)
	if err != nil {
		return nil, nil, fmt.Errorf("open artifact directory: %w", err)
	}
	defer root.Close()
	file, err := root.Open(id + ".txt")
	if err != nil {
		return nil, nil, fmt.Errorf("open artifact: %w", err)
	}
	info, err := file.Stat()
	if err != nil {
		file.Close()
		return nil, nil, err
	}
	if !info.Mode().IsRegular() {
		file.Close()
		return nil, nil, fmt.Errorf("artifact is not a regular file")
	}
	return file, info, nil
}

func validArtifactToolID(id string) bool {
	if id == "" || len(id) > 160 || strings.Contains(id, "..") {
		return false
	}
	for _, r := range id {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_' || r == '-') {
			return false
		}
	}
	return true
}

func dropUTF8ContinuationPrefix(b []byte) []byte {
	i := 0
	for i < len(b) && b[i]&0xC0 == 0x80 {
		i++
	}
	return b[i:]
}

const maxArtifactQueryBytes = 4096

// boundedArtifactPage honors the requested byte count while always making progress and
// returning valid UTF-8. A single rune may exceed a smaller requested limit by up to 3 bytes.
func boundedArtifactPage(data []byte, limit int) (string, int) {
	if len(data) == 0 {
		return "", 0
	}
	end := limit
	if end > len(data) {
		end = len(data)
	}
	for end > 0 && end < len(data) && !utf8.RuneStart(data[end]) {
		end--
	}
	if end == 0 {
		_, size := utf8.DecodeRune(data)
		if size <= 0 {
			size = 1
		}
		if size > len(data) {
			size = len(data)
		}
		end = size
	}
	return strings.ToValidUTF8(string(data[:end]), "�"), end
}

func utf8SafeSnippet(data []byte) string {
	if len(data) == 0 {
		return ""
	}
	start := 0
	for start < len(data) && !utf8.RuneStart(data[start]) {
		start++
	}
	return strings.ToValidUTF8(string(data[start:]), "�")
}
