package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestLoadProjectInstructionsCanonicalFileAndFallback(t *testing.T) {
	root := t.TempDir()
	previous, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(root); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(previous) })

	if err := os.WriteFile("AGENTS.md", []byte("canonical instructions"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("AGENT.md", []byte("legacy instructions"), 0600); err != nil {
		t.Fatal(err)
	}
	loaded := loadProjectInstructions()
	if !strings.Contains(loaded, "canonical instructions") || strings.Contains(loaded, "legacy instructions") {
		t.Fatalf("canonical instructions not preferred: %q", loaded)
	}

	if err := os.Remove("AGENTS.md"); err != nil {
		t.Fatal(err)
	}
	loaded = loadProjectInstructions()
	if !strings.Contains(loaded, "legacy instructions") {
		t.Fatalf("legacy fallback not loaded: %q", loaded)
	}
	if _, err := os.Stat(filepath.Join(root, "AGENT.md")); err != nil {
		t.Fatal(err)
	}
}
