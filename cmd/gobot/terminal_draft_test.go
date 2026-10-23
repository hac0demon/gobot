package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEditDraftWithUpdatesAndCleansPrivateFile(t *testing.T) {
	dir := t.TempDir()
	seenPath := filepath.Join(dir, "path")
	modePath := filepath.Join(dir, "mode")
	edit := filepath.Join(dir, "fake editor")
	writeExecutable(t, edit, `#!/bin/sh
printf '%s' "$1" > "$EDIT_PATH_RECORD"
ls -l "$1" | cut -c2-10 > "$EDITOR_MODE_RECORD"
cat > "$1" <<'EOF'
revised prompt
EOF
`)
	t.Setenv("EDIT_PATH_RECORD", seenPath)
	t.Setenv("EDITOR_MODE_RECORD", modePath)
	got, err := editDraftWith([]string{edit}, "original draft", strings.NewReader(""), &bytes.Buffer{}, &bytes.Buffer{})
	if err != nil {
		t.Fatal(err)
	}
	if got != "revised prompt\n" {
		t.Fatalf("edited draft = %q", got)
	}
	pathBytes, err := os.ReadFile(seenPath)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(string(pathBytes)); !os.IsNotExist(err) {
		t.Fatalf("temporary editor file remains or unexpected stat error: %v", err)
	}
	mode, err := os.ReadFile(modePath)
	if err != nil || strings.TrimSpace(string(mode)) != "rw-------" {
		t.Fatalf("editor file mode = %q, err %v; want rw-------", mode, err)
	}
}

func TestEditDraftWithFailurePreservesDraft(t *testing.T) {
	dir := t.TempDir()
	fail := filepath.Join(dir, "failing-editor")
	pathRecord := filepath.Join(dir, "path")
	writeExecutable(t, fail, "#!/bin/sh\nprintf '%s' \"$1\" > \"$EDITOR_PATH_RECORD\"\nexit 7\n")
	t.Setenv("EDITOR_PATH_RECORD", pathRecord)
	got, err := editDraftWith([]string{fail}, "keep this", strings.NewReader(""), &bytes.Buffer{}, &bytes.Buffer{})
	if err == nil || got != "keep this" {
		t.Fatalf("got %q, err %v; expected original draft and error", got, err)
	}
	pathBytes, readErr := os.ReadFile(pathRecord)
	if readErr != nil {
		t.Fatal(readErr)
	}
	if _, statErr := os.Stat(string(pathBytes)); !os.IsNotExist(statErr) {
		t.Fatalf("failed editor temporary file remains or unexpected stat error: %v", statErr)
	}
}
