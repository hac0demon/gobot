package tools

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCodeEditorTool_Read(t *testing.T) {
	tmpDir := t.TempDir()
	targetFile := filepath.Join(tmpDir, "read_test.go")
	content := "line1\nline2\nline3\nline4\nline5"
	_ = os.WriteFile(targetFile, []byte(content), 0644)

	tool := &CodeEditorTool{}
	ctx := context.Background()

	t.Run("Read Full File", func(t *testing.T) {
		args := []byte(`{"action": "read", "filepath": "` + filepath.ToSlash(targetFile) + `"}`)
		out, err := tool.Execute(ctx, args)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if out != content {
			t.Errorf("expected full content, got: %s", out)
		}
	})

	t.Run("Read Specific Lines", func(t *testing.T) {
		args := []byte(`{"action": "read", "filepath": "` + filepath.ToSlash(targetFile) + `", "start_line": 2, "end_line": 4}`)
		out, err := tool.Execute(ctx, args)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		expected := "line2\nline3\nline4"
		if out != expected {
			t.Errorf("expected '%s', got: '%s'", expected, out)
		}
	})
}

func TestCodeEditorTool_WriteAndReplace(t *testing.T) {
	tmpDir := t.TempDir()
	targetFile := filepath.Join(tmpDir, "edit_test.go")

	tool := &CodeEditorTool{WorkspaceRoot: tmpDir}
	ctx := context.Background()

	t.Run("Write File", func(t *testing.T) {
		args := []byte(`{"action": "write", "filepath": "` + filepath.ToSlash(targetFile) + `", "content": "func main() {\n  fmt.Println(\"hello\")\n}"}`)
		_, err := tool.Execute(ctx, args)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		data, _ := os.ReadFile(targetFile)
		if !strings.Contains(string(data), "fmt.Println") {
			t.Errorf("file did not write correctly, got: %s", string(data))
		}
	})

	t.Run("Replace Chunk", func(t *testing.T) {
		args := []byte(`{
			"action": "replace_chunk",
			"filepath": "` + filepath.ToSlash(targetFile) + `",
			"target_chunk": "fmt.Println(\"hello\")",
			"content": "fmt.Println(\"world\")"
		}`)

		_, err := tool.Execute(ctx, args)
		if err != nil {
			t.Fatalf("unexpected error during chunk replace: %v", err)
		}

		data, _ := os.ReadFile(targetFile)
		if !strings.Contains(string(data), "world") || strings.Contains(string(data), "hello") {
			t.Errorf("chunk replacement failed, file content: %s", string(data))
		}
	})
}

func TestFileWriteTools_BatchWrite(t *testing.T) {
	tmpDir := t.TempDir()
	f1 := filepath.Join(tmpDir, "f1.txt")
	f2 := filepath.Join(tmpDir, "f2.txt")

	tool := &FileWriteTools{WorkspaceRoot: tmpDir}
	ctx := context.Background()

	t.Run("Valid Batch Write", func(t *testing.T) {
		args := []byte(`{
			"files": [
				{"filepath": "` + filepath.ToSlash(f1) + `", "content": "content1"},
				{"filepath": "` + filepath.ToSlash(f2) + `", "content": "content2"}
			]
		}`)

		out, err := tool.ExecuteTool(ctx, "batch_write_files", args)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}

		if !strings.Contains(out, "✔") {
			t.Errorf("expected success marks in output, got: %s", out)
		}

		c1, _ := os.ReadFile(f1)
		c2, _ := os.ReadFile(f2)
		if string(c1) != "content1" || string(c2) != "content2" {
			t.Errorf("files not written correctly")
		}
	})

	t.Run("Empty Content Rejection", func(t *testing.T) {
		args := []byte(`{"files": [{"filepath": "` + filepath.ToSlash(f1) + `", "content": "   "}]}`)
		out, err := tool.ExecuteTool(ctx, "batch_write_files", args)
		if err == nil {
			t.Fatalf("expected an error for empty content, got result=%q", out)
		}
		if !strings.Contains(err.Error(), "empty") {
			t.Errorf("expected rejection reason for empty content, got: %v", err)
		}
	})
}

func TestParseBatchWriteArgs_FallbackExtraction(t *testing.T) {
	t.Run("Extract Unquoted Keys and Broken JSON", func(t *testing.T) {
		// Simulating a heavily hallucinated Gemma response with unquoted keys and unescaped quotes inside code
		rawLLMOutput := []byte(`{
			path: "main.go",
			code: "func main() { fmt.Println(\"Broken JSON\") }"
		}`)

		files, err := ParseBatchWriteArgs(rawLLMOutput)
		if err != nil {
			t.Fatalf("fallback parser failed to recover payload: %v", err)
		}

		if len(files) != 1 {
			t.Fatalf("expected 1 file payload, got %d", len(files))
		}

		if files[0].Filepath != "main.go" {
			t.Errorf("failed to extract filepath, got: %s", files[0].Filepath)
		}

		if !strings.Contains(files[0].Content, `fmt.Println("Broken JSON")`) {
			t.Errorf("failed to extract code content properly, got: %s", files[0].Content)
		}
	})
}

func TestSanitizeJSONRawArgs(t *testing.T) {
	input := `{ filepath: "test.go", content: "func main() {\n\t// test\n}" }`
	expectedKeyFix := `"filepath":`
	expectedContentFix := `"content":`

	sanitized := SanitizeJSONRawArgs(input)

	if !strings.Contains(sanitized, expectedKeyFix) || !strings.Contains(sanitized, expectedContentFix) {
		t.Errorf("SanitizeJSONRawArgs failed to quote keys. Output: %s", sanitized)
	}
}

func TestCodeEditorAndBatchWritePreserveCanonicalStringContent(t *testing.T) {
	workspace := t.TempDir()
	content := "const marker = `<|\"|>`;\nconst sample = {foo: \"bar\", nested: {count: 2}};\nconst code = \"line one\";\nconst id = \"00123\";\n"
	singleFile := filepath.Join(workspace, "single.js")
	args, err := json.Marshal(map[string]any{"action": "write", "filepath": singleFile, "content": content})
	if err != nil {
		t.Fatal(err)
	}
	if got := SanitizeJSONRawArgs(string(args)); got != string(args) {
		t.Fatalf("valid JSON argument bytes were rewritten:\n got %s\nwant %s", got, args)
	}
	if _, err := (&CodeEditorTool{WorkspaceRoot: workspace}).Execute(context.Background(), args); err != nil {
		t.Fatal(err)
	}
	var single struct {
		Filepath string `json:"filepath"`
	}
	if err := json.Unmarshal(args, &single); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(single.Filepath); err != nil || string(got) != content {
		t.Fatalf("code_editor altered literal content: got=%q err=%v", got, err)
	}

	batchContent := "// <|\"|> remains literal\nconst example = {foo: \"quoted\"};\nconst numeric = \"0007\";\n"
	batchFile := filepath.Join(workspace, "batch.js")
	batchArgs, err := json.Marshal(map[string]any{"files": []FilePayload{{Filepath: batchFile, Content: batchContent}}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := (&FileWriteTools{WorkspaceRoot: workspace}).ExecuteTool(context.Background(), "batch_write_files", batchArgs); err != nil {
		t.Fatal(err)
	}
	var batch struct {
		Files []FilePayload `json:"files"`
	}
	if err := json.Unmarshal(batchArgs, &batch); err != nil {
		t.Fatal(err)
	}
	if got, err := os.ReadFile(batch.Files[0].Filepath); err != nil || string(got) != batchContent {
		t.Fatalf("batch_write_files altered literal content: got=%q err=%v", got, err)
	}
}
