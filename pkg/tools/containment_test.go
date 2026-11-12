package tools

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

func TestContainWriteTargetRejectsOutsideWorkspace(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	target := filepath.Join(outside, "escape.txt")
	if _, err := containWriteTarget(root, target); err == nil {
		t.Fatal("write to a path outside the workspace was accepted")
	}
	rel := filepath.Join(root, "..", "sibling.txt")
	if _, err := containWriteTarget(root, rel); err == nil {
		t.Fatal("write via ../ to a sibling path was accepted")
	}
}

func TestContainWriteTargetRejectsSymlinkEscape(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	link := filepath.Join(root, "link")
	if err := os.Symlink(outside, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	// Writing "through" the symlinked directory escapes the workspace.
	if _, err := containWriteTarget(root, filepath.Join(link, "file.txt")); err == nil {
		t.Fatal("write through a symlinked directory escape was accepted")
	}
	// A symlink file target inside the workspace must be refused outright.
	target := filepath.Join(root, "target.txt")
	if err := os.WriteFile(target, []byte("x"), 0644); err != nil {
		t.Fatal(err)
	}
	symlink := filepath.Join(root, "alias.txt")
	if err := os.Symlink(target, symlink); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	if _, err := containWriteTarget(root, symlink); err == nil {
		t.Fatal("write through a symlink file target was accepted")
	}
}

func TestCodeEditorWriteRejectsOutsideWorkspaceAndSymlink(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	tool := &CodeEditorTool{WorkspaceRoot: root}

	outsidePath := filepath.Join(outside, "escape.txt")
	args, _ := json.Marshal(map[string]any{"action": "write", "filepath": outsidePath, "content": "x"})
	if _, err := tool.Execute(context.Background(), args); err == nil {
		t.Fatal("code_editor wrote outside the workspace")
	}
	if _, err := os.Stat(outsidePath); err == nil {
		t.Fatal("outside file was created despite rejection")
	}

	link := filepath.Join(root, "link")
	if err := os.Symlink(outside, link); err != nil {
		t.Skipf("symlinks unavailable: %v", err)
	}
	viaLink, _ := json.Marshal(map[string]any{"action": "write", "filepath": filepath.Join(link, "file.txt"), "content": "x"})
	if _, err := tool.Execute(context.Background(), viaLink); err == nil {
		t.Fatal("code_editor wrote through a symlinked directory escape")
	}
}

func TestCodeEditorWritePreservesExistingMode(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "secret.txt")
	if err := os.WriteFile(target, []byte("old"), 0600); err != nil {
		t.Fatal(err)
	}
	tool := &CodeEditorTool{WorkspaceRoot: root}
	args, _ := json.Marshal(map[string]any{"action": "write", "filepath": target, "content": "new"})
	if _, err := tool.Execute(context.Background(), args); err != nil {
		t.Fatal(err)
	}
	info, err := os.Stat(target)
	if err != nil {
		t.Fatal(err)
	}
	if info.Mode().Perm() != 0600 {
		t.Fatalf("write dropped original mode: got %o want 600", info.Mode().Perm())
	}
}

func TestCodeEditorReplaceChunkRejectsAmbiguousChunk(t *testing.T) {
	root := t.TempDir()
	target := filepath.Join(root, "dup.txt")
	if err := os.WriteFile(target, []byte("foo foo"), 0644); err != nil {
		t.Fatal(err)
	}
	tool := &CodeEditorTool{WorkspaceRoot: root}
	args, _ := json.Marshal(map[string]any{"action": "replace_chunk", "filepath": target, "target_chunk": "foo", "content": "bar"})
	if _, err := tool.Execute(context.Background(), args); err == nil {
		t.Fatal("replace_chunk accepted a non-unique target chunk")
	}
	data, _ := os.ReadFile(target)
	if string(data) != "foo foo" {
		t.Fatalf("ambiguous replace modified the file: %q", data)
	}
}

func TestFileWriteToolsRejectOutsideWorkspace(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	tool := &FileWriteTools{WorkspaceRoot: root}
	args, _ := json.Marshal(map[string]any{"files": []FilePayload{{Filepath: filepath.Join(outside, "escape.txt"), Content: "x"}}})
	if _, err := tool.ExecuteTool(context.Background(), "batch_write_files", args); err == nil {
		t.Fatal("batch_write_files wrote outside the workspace")
	}
}

func TestRegexEditToolRejectsOutsideWorkspace(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	outsideFile := filepath.Join(outside, "outside.txt")
	if err := os.WriteFile(outsideFile, []byte("abc"), 0644); err != nil {
		t.Fatal(err)
	}
	tool := &RegexEditTool{WorkspaceRoot: root}
	args, _ := json.Marshal(map[string]string{"filepath": outsideFile, "pattern": "a", "replacement": "b"})
	if _, err := tool.Execute(context.Background(), args); err == nil {
		t.Fatal("regex edit wrote outside the workspace")
	}
}
