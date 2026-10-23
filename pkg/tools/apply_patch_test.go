package tools

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func patchArgs(t *testing.T, files ...patchFile) json.RawMessage {
	t.Helper()
	b, err := json.Marshal(applyPatchArgs{Files: files})
	if err != nil {
		t.Fatal(err)
	}
	return b
}

func patchText(value string) *string { return &value }

func TestApplyPatchMultiFileUpdatesAndCheckpointPaths(t *testing.T) {
	root := t.TempDir()
	a := filepath.Join(root, "a.txt")
	b := filepath.Join(root, "nested", "b.txt")
	if err := os.MkdirAll(filepath.Dir(b), 0755); err != nil {
		t.Fatal(err)
	}
	_ = os.WriteFile(a, []byte("first\nkeep\n"), 0644)
	_ = os.WriteFile(b, []byte("old\n"), 0600)
	tool := NewApplyPatchTool(root)
	raw := patchArgs(t, patchFile{Path: "a.txt", Operation: "update", Edits: []patchEdit{{OldText: "first", NewText: "changed"}}}, patchFile{Path: "nested/b.txt", Operation: "update", Edits: []patchEdit{{OldText: "old", NewText: "new"}}})
	if _, err := tool.Execute(context.Background(), raw); err != nil {
		t.Fatal(err)
	}
	gotA, _ := os.ReadFile(a)
	gotB, _ := os.ReadFile(b)
	if string(gotA) != "changed\nkeep\n" || string(gotB) != "new\n" {
		t.Fatalf("unexpected contents %q / %q", gotA, gotB)
	}
	info, _ := os.Stat(b)
	if info.Mode().Perm() != 0600 {
		t.Fatalf("permissions changed: %o", info.Mode().Perm())
	}
	paths, err := ExportPatchTargetPaths(raw)
	if err != nil || len(paths) != 2 || paths[0] != "a.txt" || paths[1] != "nested/b.txt" {
		t.Fatalf("checkpoint paths %#v, %v", paths, err)
	}
}

func TestApplyPatchPreflightsWholeBatchBeforeWrites(t *testing.T) {
	root := t.TempDir()
	a := filepath.Join(root, "a")
	b := filepath.Join(root, "b")
	_ = os.WriteFile(a, []byte("before a"), 0644)
	_ = os.WriteFile(b, []byte("before b"), 0644)
	tool := NewApplyPatchTool(root)
	raw := patchArgs(t, patchFile{Path: "a", Operation: "update", Edits: []patchEdit{{OldText: "before", NewText: "after"}}}, patchFile{Path: "b", Operation: "update", Edits: []patchEdit{{OldText: "absent", NewText: "after"}}})
	if _, err := tool.Apply(raw); err == nil {
		t.Fatal("expected preflight failure")
	}
	gotA, _ := os.ReadFile(a)
	gotB, _ := os.ReadFile(b)
	if string(gotA) != "before a" || string(gotB) != "before b" {
		t.Fatalf("partial change: %q / %q", gotA, gotB)
	}
}

func TestApplyPatchRejectsNormalizedDuplicateTargets(t *testing.T) {
	root := t.TempDir()
	tool := NewApplyPatchTool(root)
	raw := patchArgs(t,
		patchFile{Path: "nested/../same.txt", Operation: "create", Content: patchText("one")},
		patchFile{Path: filepath.Join(root, "same.txt"), Operation: "create", Content: patchText("two")},
	)
	if _, err := tool.Apply(raw); err == nil {
		t.Fatal("accepted duplicate normalized paths")
	}
}

func TestApplyPatchRejectsStaleHashAndAmbiguousContext(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "file")
	original := []byte("same\nsame\n")
	_ = os.WriteFile(path, original, 0644)
	tool := NewApplyPatchTool(root)
	stale := patchArgs(t, patchFile{Path: "file", Operation: "update", ExpectedHash: strings.Repeat("0", 64), Edits: []patchEdit{{OldText: "same", NewText: "x"}}})
	if _, err := tool.Apply(stale); err == nil {
		t.Fatal("stale hash accepted")
	}
	ambiguous := patchArgs(t, patchFile{Path: "file", Operation: "update", Edits: []patchEdit{{OldText: "same", NewText: "x"}}})
	if _, err := tool.Apply(ambiguous); err == nil {
		t.Fatal("ambiguous context accepted")
	}
	got, _ := os.ReadFile(path)
	if string(got) != string(original) {
		t.Fatalf("file changed: %q", got)
	}
}

func TestApplyPatchPreservesCRLFAndModeAndCreateDelete(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "crlf.txt")
	_ = os.WriteFile(path, []byte("one\r\ntwo\r\n"), 0640)
	tool := NewApplyPatchTool(root)
	updated := patchArgs(t, patchFile{Path: "crlf.txt", Operation: "update", Edits: []patchEdit{{OldText: "two", NewText: "three"}}})
	if _, err := tool.Apply(updated); err != nil {
		t.Fatal(err)
	}
	data, _ := os.ReadFile(path)
	if string(data) != "one\r\nthree\r\n" {
		t.Fatalf("newline changed: %q", data)
	}
	info, _ := os.Stat(path)
	if info.Mode().Perm() != 0640 {
		t.Fatalf("mode changed: %o", info.Mode().Perm())
	}
	created := patchArgs(t, patchFile{Path: "sub/new.txt", Operation: "create", Content: patchText("hello")})
	if _, err := tool.Apply(created); err != nil {
		t.Fatal(err)
	}
	newData, _ := os.ReadFile(filepath.Join(root, "sub/new.txt"))
	if string(newData) != "hello" {
		t.Fatalf("create got %q", newData)
	}
	deleted := patchArgs(t, patchFile{Path: "sub/new.txt", Operation: "delete"})
	if _, err := tool.Apply(deleted); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(root, "sub/new.txt")); !os.IsNotExist(err) {
		t.Fatalf("delete failed: %v", err)
	}
}

func TestApplyPatchRejectsTraversalAndSymlinkEscape(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	_ = os.WriteFile(filepath.Join(outside, "x"), []byte("outside"), 0644)
	tool := NewApplyPatchTool(root)
	for _, name := range []string{"../escape", "/tmp/not-in-workspace"} {
		raw := patchArgs(t, patchFile{Path: name, Operation: "create", Content: patchText("bad")})
		if _, err := tool.Apply(raw); err == nil {
			t.Fatalf("accepted path %q", name)
		}
	}
	link := filepath.Join(root, "link")
	if err := os.Symlink(outside, link); err != nil {
		t.Skipf("symlink unavailable: %v", err)
	}
	raw := patchArgs(t, patchFile{Path: "link/x", Operation: "update", Edits: []patchEdit{{OldText: "outside", NewText: "bad"}}})
	if _, err := tool.Apply(raw); err == nil {
		t.Fatal("accepted symlink escape")
	}
	got, _ := os.ReadFile(filepath.Join(outside, "x"))
	if string(got) != "outside" {
		t.Fatalf("outside file changed: %q", got)
	}
}

func TestApplyPatchExpectedHashMatchesSHA256(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "a")
	data := []byte("old")
	_ = os.WriteFile(path, data, 0644)
	sum := sha256.Sum256(data)
	tool := NewApplyPatchTool(root)
	raw := patchArgs(t, patchFile{Path: "a", Operation: "update", ExpectedHash: hex.EncodeToString(sum[:]), Edits: []patchEdit{{OldText: "old", NewText: "new"}}})
	if _, err := tool.Apply(raw); err != nil {
		t.Fatal(err)
	}
}

func TestApplyPatchCommitFailureRollsBackEarlierFile(t *testing.T) {
	root := t.TempDir()
	first := filepath.Join(root, "first.txt")
	second := filepath.Join(root, "second.txt")
	_ = os.WriteFile(first, []byte("before one"), 0640)
	_ = os.WriteFile(second, []byte("before two"), 0600)
	tool := NewApplyPatchTool(root)
	commits := 0
	tool.renameFile = func(oldPath, newPath string) error {
		commits++
		if commits == 2 {
			return errors.New("injected rename failure")
		}
		return os.Rename(oldPath, newPath)
	}
	raw := patchArgs(t,
		patchFile{Path: "first.txt", Operation: "update", Edits: []patchEdit{{OldText: "before", NewText: "after"}}},
		patchFile{Path: "second.txt", Operation: "update", Edits: []patchEdit{{OldText: "before", NewText: "after"}}},
	)
	if _, err := tool.Apply(raw); err == nil {
		t.Fatal("expected injected commit failure")
	}
	gotFirst, _ := os.ReadFile(first)
	gotSecond, _ := os.ReadFile(second)
	if string(gotFirst) != "before one" || string(gotSecond) != "before two" {
		t.Fatalf("rollback failed: %q / %q", gotFirst, gotSecond)
	}
	firstInfo, _ := os.Stat(first)
	secondInfo, _ := os.Stat(second)
	if firstInfo.Mode().Perm() != 0640 || secondInfo.Mode().Perm() != 0600 {
		t.Fatalf("rollback changed modes: %o / %o", firstInfo.Mode().Perm(), secondInfo.Mode().Perm())
	}
}

func TestApplyPatchDoesNotOverwriteStaleTargetsDuringCommit(t *testing.T) {
	root := t.TempDir()
	first, second := filepath.Join(root, "first"), filepath.Join(root, "second")
	_ = os.WriteFile(first, []byte("before one"), 0644)
	_ = os.WriteFile(second, []byte("before two"), 0644)
	tool := NewApplyPatchTool(root)
	commits := 0
	tool.renameFile = func(oldPath, newPath string) error {
		commits++
		if commits == 1 {
			if err := os.Rename(oldPath, newPath); err != nil {
				return err
			}
			return os.WriteFile(second, []byte("external edit"), 0644)
		}
		return os.Rename(oldPath, newPath)
	}
	raw := patchArgs(t,
		patchFile{Path: "first", Operation: "update", Edits: []patchEdit{{OldText: "before", NewText: "after"}}},
		patchFile{Path: "second", Operation: "update", Edits: []patchEdit{{OldText: "before", NewText: "after"}}},
	)
	if _, err := tool.Apply(raw); err == nil {
		t.Fatal("expected stale target rejection")
	}
	gotFirst, _ := os.ReadFile(first)
	gotSecond, _ := os.ReadFile(second)
	if string(gotFirst) != "before one" || string(gotSecond) != "external edit" {
		t.Fatalf("stale target handling clobbered data: %q / %q", gotFirst, gotSecond)
	}
}

func TestApplyPatchRollbackRefusesToOverwriteExternalChange(t *testing.T) {
	root := t.TempDir()
	first, second := filepath.Join(root, "first"), filepath.Join(root, "second")
	_ = os.WriteFile(first, []byte("before one"), 0644)
	_ = os.WriteFile(second, []byte("before two"), 0644)
	tool := NewApplyPatchTool(root)
	commits := 0
	tool.renameFile = func(oldPath, newPath string) error {
		commits++
		if commits == 1 {
			return os.Rename(oldPath, newPath)
		}
		if err := os.WriteFile(first, []byte("external edit"), 0644); err != nil {
			return err
		}
		return errors.New("injected failure")
	}
	raw := patchArgs(t,
		patchFile{Path: "first", Operation: "update", Edits: []patchEdit{{OldText: "before", NewText: "after"}}},
		patchFile{Path: "second", Operation: "update", Edits: []patchEdit{{OldText: "before", NewText: "after"}}},
	)
	if _, err := tool.Apply(raw); err == nil || !strings.Contains(err.Error(), "rollback failed") {
		t.Fatalf("expected reported rollback failure, got %v", err)
	}
	gotFirst, _ := os.ReadFile(first)
	gotSecond, _ := os.ReadFile(second)
	if string(gotFirst) != "external edit" || string(gotSecond) != "before two" {
		t.Fatalf("rollback overwrote external data: %q / %q", gotFirst, gotSecond)
	}
}

func TestApplyPatchAcceptsExplicitEmptyCreateAndRejectsOmittedContent(t *testing.T) {
	root := t.TempDir()
	tool := NewApplyPatchTool(root)
	if _, err := tool.Apply(patchArgs(t, patchFile{Path: "empty", Operation: "create", Content: patchText("")})); err != nil {
		t.Fatal(err)
	}
	data, err := os.ReadFile(filepath.Join(root, "empty"))
	if err != nil || len(data) != 0 {
		t.Fatalf("empty create failed: %q, %v", data, err)
	}
	if _, err := tool.Apply(patchArgs(t, patchFile{Path: "missing-content", Operation: "create"})); err == nil {
		t.Fatal("accepted omitted create content")
	}
}

func TestApplyPatchCancellationBeforeAndDuringCommit(t *testing.T) {
	root := t.TempDir()
	marker := filepath.Join(root, "marker")
	tool := NewApplyPatchTool(root)
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := tool.Execute(ctx, patchArgs(t, patchFile{Path: "marker", Operation: "create", Content: patchText("x")})); err == nil {
		t.Fatal("accepted canceled patch")
	}
	if _, err := os.Stat(marker); !os.IsNotExist(err) {
		t.Fatalf("canceled patch wrote marker: %v", err)
	}

	first, second := filepath.Join(root, "first"), filepath.Join(root, "second")
	_ = os.WriteFile(first, []byte("before one"), 0644)
	_ = os.WriteFile(second, []byte("before two"), 0644)
	ctx, cancel = context.WithCancel(context.Background())
	commits := 0
	tool.renameFile = func(oldPath, newPath string) error {
		commits++
		if err := os.Rename(oldPath, newPath); err != nil {
			return err
		}
		if commits == 1 {
			cancel()
		}
		return nil
	}
	raw := patchArgs(t,
		patchFile{Path: "first", Operation: "update", Edits: []patchEdit{{OldText: "before", NewText: "after"}}},
		patchFile{Path: "second", Operation: "update", Edits: []patchEdit{{OldText: "before", NewText: "after"}}},
	)
	if _, err := tool.Execute(ctx, raw); err == nil {
		t.Fatal("expected cancellation during commit")
	}
	got, _ := os.ReadFile(first)
	if string(got) != "before one" {
		t.Fatalf("canceled commit not rolled back: %q", got)
	}
}
