package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestReadFilesBatchTool_Execute(t *testing.T) {
	tmpDir := t.TempDir()
	f1 := filepath.Join(tmpDir, "f1.txt")
	f2 := filepath.Join(tmpDir, "f2.yaml")
	_ = os.WriteFile(f1, []byte("content_f1"), 0644)
	_ = os.WriteFile(f2, []byte("content_f2"), 0644)

	tool := &ReadFilesBatchTool{}
	ctx := context.Background()

	t.Run("Standard Slice Arguments", func(t *testing.T) {
		args, _ := json.Marshal(map[string][]string{
			"filepaths": {f1, f2},
		})
		out, err := tool.Execute(ctx, args)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !strings.Contains(out, "content_f1") || !strings.Contains(out, "content_f2") {
			t.Errorf("output missing file contents: %s", out)
		}
	})

	t.Run("Fallback Unmarshal Single String Hallucination", func(t *testing.T) {
		// LLM passes string instead of []string
		rawJSON := json.RawMessage(fmt.Sprintf(`{"filepaths": "%s"}`, f1))
		out, err := tool.Execute(ctx, rawJSON)
		if err != nil {
			t.Fatalf("fallback unmarshal failed: %v", err)
		}
		if !strings.Contains(out, "content_f1") {
			t.Errorf("fallback output missing file content: %s", out)
		}
	})
}

func TestModifyFileRegexToolReturnsErrorsForFailedOperations(t *testing.T) {
	tool := &ModifyFileRegexTool{}
	readArgs, _ := json.Marshal(map[string]string{"filepath": filepath.Join(t.TempDir(), "missing.txt"), "pattern": "x", "replacement": "y"})
	if _, err := tool.Execute(context.Background(), readArgs); err == nil {
		t.Fatal("missing-file read failure was returned as a successful tool result")
	}

	path := filepath.Join(t.TempDir(), "source.txt")
	if err := os.WriteFile(path, []byte("value"), 0644); err != nil {
		t.Fatal(err)
	}
	invalidRegexArgs, _ := json.Marshal(map[string]string{"filepath": path, "pattern": "[", "replacement": "y"})
	if _, err := tool.Execute(context.Background(), invalidRegexArgs); err == nil {
		t.Fatal("invalid regex was returned as a successful tool result")
	}

	fullDevice := "/dev/full"
	if _, err := os.Stat(fullDevice); err != nil {
		t.Skip("/dev/full is unavailable for a deterministic write failure")
	}
	writeFailureArgs, _ := json.Marshal(map[string]string{"filepath": fullDevice, "pattern": "^$", "replacement": "x"})
	if _, err := tool.Execute(context.Background(), writeFailureArgs); err == nil {
		t.Fatal("write failure was returned as a successful tool result")
	}
}
