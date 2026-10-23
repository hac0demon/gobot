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

func TestInitPromptTargetsCanonicalInstructionsFile(t *testing.T) {
	prompt := buildInitPrompt("- **read**: reads files", "./main.go")
	if !strings.Contains(prompt, "generate a production-grade AGENTS.md file") || !strings.Contains(prompt, "Generate an AGENTS.md document") {
		t.Fatalf("init prompt does not target AGENTS.md: %q", prompt)
	}
	if strings.Contains(prompt, "AGENT.md") {
		t.Fatalf("init prompt still references legacy AGENT.md: %q", prompt)
	}
	if !strings.Contains(prompt, "- **read**: reads files") || !strings.Contains(prompt, "./main.go") {
		t.Fatalf("init prompt omitted supplied workspace context: %q", prompt)
	}
}
