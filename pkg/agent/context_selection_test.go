package agent

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestParseContextReferencesSupportsQuotedPathsAndRanges(t *testing.T) {
	refs, err := ParseContextReferences(`please inspect @"src/my file.go":L2-L4 and @README.md`)
	if err != nil {
		t.Fatal(err)
	}
	if len(refs) != 2 || refs[0] != (ContextReference{Path: "src/my file.go", StartLine: 2, EndLine: 4}) || refs[1] != (ContextReference{Path: "README.md"}) {
		t.Fatalf("unexpected references: %#v", refs)
	}
}

func TestSelectFileContextPinsFirstAndKeepsLineRangesBounded(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, "src"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "src", "a.go"), []byte("one\ntwo\nthree\nfour\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, "README.md"), []byte(strings.Repeat("readme ", 24)), 0600); err != nil {
		t.Fatal(err)
	}
	selection, err := SelectFileContext(context.Background(), root, `read README.md`, []PinnedContextRange{{Path: "src/a.go", StartLine: 2, EndLine: 3}}, 25)
	if err != nil {
		t.Fatal(err)
	}
	if len(selection.Attachments) != 1 || !selection.Attachments[0].Pinned {
		t.Fatalf("expected pinned file to be selected first within budget: %#v", selection.Attachments)
	}
	if selection.Attachments[0].Content != "two\nthree" {
		t.Fatalf("unexpected range content: %q", selection.Attachments[0].Content)
	}
	if !strings.Contains(selection.Text, "src/a.go:L2-L3") || selection.EstimatedTokens == 0 {
		t.Fatalf("missing selection metadata: %#v", selection)
	}
}

func TestSelectFileContextExplicitErrorsAreActionable(t *testing.T) {
	root := t.TempDir()
	path := filepath.Join(root, "big.go")
	if err := os.WriteFile(path, []byte(strings.Repeat("long line\n", 120)), 0600); err != nil {
		t.Fatal(err)
	}
	_, err := SelectFileContext(context.Background(), root, "read @big.go", nil, 4)
	if err == nil || !strings.Contains(err.Error(), "Raise the context attachment budget") {
		t.Fatalf("expected actionable budget error, got %v", err)
	}
}

func TestSelectFileContextRejectsOutsideBinaryAndIgnoredFiles(t *testing.T) {
	root := t.TempDir()
	outside := t.TempDir()
	if err := os.WriteFile(filepath.Join(outside, "secret.go"), []byte("secret"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(filepath.Join(outside, "secret.go"), filepath.Join(root, "escape.go")); err != nil {
		t.Skipf("symlink unavailable: %v", err)
	}
	if err := os.WriteFile(filepath.Join(root, "binary.go"), []byte{'x', 0, 'y'}, 0600); err != nil {
		t.Fatal(err)
	}
	for _, ref := range []string{"@../outside.go", "@escape.go", "@binary.go"} {
		if _, err := SelectFileContext(context.Background(), root, ref, nil, -1); err == nil {
			t.Errorf("expected %s to fail", ref)
		}
	}
}

func TestContextPinsPersistPerSession(t *testing.T) {
	session := t.TempDir()
	pins := PinContextRange(nil, PinnedContextRange{Path: "a.go", StartLine: 5, EndLine: 9})
	if err := SavePinnedContextRanges(session, pins); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadPinnedContextRanges(session)
	if err != nil {
		t.Fatal(err)
	}
	if len(loaded) != 1 || loaded[0] != pins[0] {
		t.Fatalf("persisted pins differ: %#v", loaded)
	}
	loaded = UnpinContextRange(loaded, ContextReference{Path: "a.go", StartLine: 5, EndLine: 9})
	if len(loaded) != 0 {
		t.Fatalf("expected pin removal, got %#v", loaded)
	}
}
