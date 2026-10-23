package tools

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestApplyPatchRejectsOversizedBatchBeforeMutation(t *testing.T) {
	root := t.TempDir()
	files := make([]patchFile, 0, 5)
	for _, name := range []string{"a", "b", "c", "d", "e"} {
		if err := os.WriteFile(filepath.Join(root, name), []byte(strings.Repeat("x", maxPatchFileBytes)), 0600); err != nil {
			t.Fatal(err)
		}
		files = append(files, patchFile{Path: name, Operation: "delete"})
	}
	if _, err := NewApplyPatchTool(root).Apply(patchArgs(t, files...)); err == nil || !strings.Contains(err.Error(), "batch exceeds") {
		t.Fatalf("expected aggregate limit, got %v", err)
	}
	for _, file := range files {
		if info, err := os.Stat(filepath.Join(root, file.Path)); err != nil || info.Size() != maxPatchFileBytes {
			t.Fatalf("failed preflight changed %s: %v", file.Path, err)
		}
	}
}

func TestApplyPatchRejectsTooManyFiles(t *testing.T) {
	files := make([]patchFile, maxPatchFiles+1)
	for i := range files {
		files[i] = patchFile{Path: "unused", Operation: "delete"}
	}
	if _, err := ExportPatchTargetPaths(patchArgs(t, files...)); err == nil || !strings.Contains(err.Error(), "at most") {
		t.Fatalf("expected file count limit, got %v", err)
	}
}
