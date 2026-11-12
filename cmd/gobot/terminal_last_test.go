package main

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gobot/pkg/types"
)

func TestLastToolResultExpandsArtifactAndReportsUnavailableFullOutput(t *testing.T) {
	sessionDir := t.TempDir()
	storeDir := filepath.Join(sessionDir, "artifacts")
	if err := os.Mkdir(storeDir, 0700); err != nil {
		t.Fatal(err)
	}
	const id = "terminal-test-artifact"
	full := strings.Repeat("complete output ", 500)
	if err := os.WriteFile(filepath.Join(storeDir, id+".txt"), []byte(full), 0600); err != nil {
		t.Fatal(err)
	}
	preview := "short preview\n\n[Output truncated: 9000 bytes total. Full output saved as artifact \"" + id + "\".]"
	got, err := lastToolResult([]types.Message{{Role: "tool", Content: preview}}, sessionDir)
	if err != nil || got != full {
		t.Fatalf("artifact result = %d bytes, err %v", len(got), err)
	}
	_, err = lastToolResult([]types.Message{{Role: "tool", Content: "preview\n[Output truncated: artifact storage failed.]"}}, sessionDir)
	if err == nil || !strings.Contains(err.Error(), "full tool output is unavailable") {
		t.Fatalf("expected unavailable full output error, got %v", err)
	}
}

func TestShowLastToolResultPrintsFullResultWithoutTTY(t *testing.T) {
	var out bytes.Buffer
	const full = "the entire tool result"
	if err := showLastToolResult([]types.Message{{Role: "tool", Content: full}}, t.TempDir(), &out, "missing-pager", false); err != nil {
		t.Fatal(err)
	}
	if out.String() != full {
		t.Fatalf("printed %q, want %q", out.String(), full)
	}
}

func TestShowLastToolResultUsesConfiguredPager(t *testing.T) {
	dir := t.TempDir()
	pagerOutput := filepath.Join(dir, "pager output")
	pager := filepath.Join(dir, "fake pager")
	writeExecutable(t, pager, "#!/bin/sh\ncat > \"$PAGER_OUTPUT\"\n")
	t.Setenv("PAGER_OUTPUT", pagerOutput)
	var fallback bytes.Buffer
	sessionDir := t.TempDir()
	if err := os.Mkdir(filepath.Join(sessionDir, "artifacts"), 0700); err != nil {
		t.Fatal(err)
	}
	const artifactID = "pager-artifact"
	full := strings.Repeat("complete result through pager\n", 800)
	if err := os.WriteFile(filepath.Join(sessionDir, "artifacts", artifactID+".txt"), []byte(full), 0600); err != nil {
		t.Fatal(err)
	}
	preview := "short preview\n\n[Output truncated: 21600 bytes total. Full output saved as artifact \"" + artifactID + "\".]"
	if err := showLastToolResult([]types.Message{{Role: "tool", Content: preview}}, sessionDir, &fallback, `"`+pager+`" --raw`, true); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(pagerOutput)
	if err != nil || string(got) != full {
		t.Fatalf("pager received %q, err %v", got, err)
	}
	if fallback.Len() != 0 {
		t.Fatalf("unexpected fallback output: %q", fallback.String())
	}
	var missingPagerFallback bytes.Buffer
	if err := showLastToolResult([]types.Message{{Role: "tool", Content: full}}, sessionDir, &missingPagerFallback, "missing-pager-command", true); err != nil {
		t.Fatal(err)
	}
	if missingPagerFallback.String() != full {
		t.Fatalf("missing pager fallback length %d, want %d", missingPagerFallback.Len(), len(full))
	}
}

func TestLastToolResultBoundsLargeArtifact(t *testing.T) {
	sessionDir := t.TempDir()
	storeDir := filepath.Join(sessionDir, "artifacts")
	if err := os.Mkdir(storeDir, 0700); err != nil {
		t.Fatal(err)
	}
	const id = "huge-artifact"
	full := bytes.Repeat([]byte("x"), maxLastToolResultBytes+4096)
	if err := os.WriteFile(filepath.Join(storeDir, id+".txt"), full, 0600); err != nil {
		t.Fatal(err)
	}
	preview := "preview\n\n[Output truncated: 16781312 bytes total. Full output saved as artifact \"" + id + "\".]"
	got, err := lastToolResult([]types.Message{{Role: "tool", Content: preview}}, sessionDir)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) > maxLastToolResultBytes+256 {
		t.Fatalf("lastToolResult loaded %d bytes, want bounded near the cap", len(got))
	}
	if !strings.Contains(got, "Truncated") {
		t.Fatalf("oversized artifact read was not marked truncated: %q", got[len(got)-80:])
	}
}
