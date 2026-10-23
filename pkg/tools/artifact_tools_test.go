package tools

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"unicode/utf8"
)

func TestReadToolArtifactIsBoundedAndHandlesUnicodeOffsets(t *testing.T) {
	dir := t.TempDir()
	id := "tool-call-0123456789abcdef"
	content := "αβ🙂" + strings.Repeat("x", 100)
	if err := os.WriteFile(filepath.Join(dir, id+".txt"), []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	tool := NewReadToolArtifactTool(dir)
	page, err := tool.Execute(context.Background(), json.RawMessage(`{"id":"tool-call-0123456789abcdef","offset_bytes":1,"limit_bytes":4}`))
	if err != nil {
		t.Fatal(err)
	}
	body := page[strings.Index(page, "\n")+1:]
	if !utf8.ValidString(body) {
		t.Fatalf("invalid UTF-8 page: %q", body)
	}
	if len(body) > 4 {
		t.Fatalf("page too large: %d", len(body))
	}
	large, err := tool.Execute(context.Background(), json.RawMessage(`{"id":"tool-call-0123456789abcdef","limit_bytes":999999}`))
	if err != nil {
		t.Fatal(err)
	}
	if len(large) > maxArtifactReadBytes+200 {
		t.Fatalf("read result was not bounded: %d", len(large))
	}
}

func TestReadToolArtifactProgressesWhenLimitIsSmallerThanRune(t *testing.T) {
	dir := t.TempDir()
	id := "rune-page"
	content := "🙂abc"
	if err := os.WriteFile(filepath.Join(dir, id+".txt"), []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	tool := NewReadToolArtifactTool(dir)
	first, err := tool.Execute(context.Background(), json.RawMessage(`{"id":"rune-page","limit_bytes":1}`))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(first, "next_offset=4") {
		t.Fatalf("did not advance over complete rune: %q", first)
	}
	if !strings.HasSuffix(first, "\n🙂") {
		t.Fatalf("first page omitted rune: %q", first)
	}
	second, err := tool.Execute(context.Background(), json.RawMessage(`{"id":"rune-page","offset_bytes":4,"limit_bytes":1}`))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(second, "next_offset=5") || !strings.HasSuffix(second, "\na") {
		t.Fatalf("second page did not advance: %q", second)
	}
}

func TestSearchToolArtifactPaginatesAndRejectsTraversal(t *testing.T) {
	dir := t.TempDir()
	id := "fixture-call-deadbeef"
	content := "first marker\n" + strings.Repeat("x", 20) + "marker last"
	if err := os.WriteFile(filepath.Join(dir, id+".txt"), []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	tool := NewSearchToolArtifactTool(dir)
	out, err := tool.Execute(context.Background(), json.RawMessage(`{"id":"fixture-call-deadbeef","query":"marker","limit":1}`))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "byte 6:") || !strings.Contains(out, "next_offset=") {
		t.Fatalf("unexpected search output: %s", out)
	}
	if _, err := tool.Execute(context.Background(), json.RawMessage(`{"id":"../outside","query":"x"}`)); err == nil {
		t.Fatal("accepted traversal ID")
	}
}

func TestSearchToolArtifactMatchesAcrossWindowAndBoundsQuery(t *testing.T) {
	dir := t.TempDir()
	id := "window-cross"
	content := strings.Repeat("x", maxArtifactSearchBytes-2) + "🙂Z" + " tail"
	if err := os.WriteFile(filepath.Join(dir, id+".txt"), []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	tool := NewSearchToolArtifactTool(dir)
	out, err := tool.Execute(context.Background(), json.RawMessage(`{"id":"window-cross","query":"🙂Z"}`))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(out, "byte "+strconv.Itoa(maxArtifactSearchBytes-2)+":") {
		t.Fatalf("missed cross-window query: %s", out)
	}
	tooLong := strings.Repeat("q", maxArtifactQueryBytes+1)
	args, _ := json.Marshal(map[string]string{"id": id, "query": tooLong})
	if _, err := tool.Execute(context.Background(), args); err == nil {
		t.Fatal("accepted unbounded query")
	}
}

func TestArtifactToolRejectsEscapingSymlink(t *testing.T) {
	dir := t.TempDir()
	outside := filepath.Join(t.TempDir(), "outside.txt")
	if err := os.WriteFile(outside, []byte("secret"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(dir, "escape.txt")); err != nil {
		t.Fatal(err)
	}
	tool := NewReadToolArtifactTool(dir)
	if _, err := tool.Execute(context.Background(), json.RawMessage(`{"id":"escape"}`)); err == nil {
		t.Fatal("followed artifact symlink")
	}
}
