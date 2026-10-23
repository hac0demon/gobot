package main

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gobot/pkg/types"
)

func TestLastAssistantAnswerAndFencedCode(t *testing.T) {
	messages := []types.Message{
		{Role: "assistant", Content: "Visible answer\n```go\nfirst\n```\n```sh\nsecond\n```", ReasoningContent: "private reasoning"},
		{Role: "tool", Content: `{"secret":"tool payload"}`},
	}
	answer, err := lastAssistantAnswer(messages)
	if err != nil || !strings.Contains(answer, "Visible answer") || strings.Contains(answer, "private reasoning") {
		t.Fatalf("answer = %q, err %v", answer, err)
	}
	code, err := lastFencedCodeBlock(answer)
	if err != nil || code != "second\n" {
		t.Fatalf("code = %q, err %v", code, err)
	}
	code, err = lastFencedCodeBlock("```go\ninside\n```\n````md\n```\nstill inside\n````\n~~~js\nlast\n~~~\n")
	if err != nil || code != "last\n" {
		t.Fatalf("robust fence parse = %q, err %v", code, err)
	}
}

func TestCopyToClipboardWithFakeCommand(t *testing.T) {
	dir := t.TempDir()
	clipboardFile := filepath.Join(dir, "clipboard")
	fake := filepath.Join(dir, "fake pbcopy")
	writeExecutable(t, fake, "#!/bin/sh\ncat > \"$CLIPBOARD_FILE\"\n")
	t.Setenv("CLIPBOARD_FILE", clipboardFile)
	if err := copyToClipboardWith(fake, "assistant answer"); err != nil {
		t.Fatal(err)
	}
	got, err := os.ReadFile(clipboardFile)
	if err != nil || string(got) != "assistant answer" {
		t.Fatalf("clipboard = %q, err %v", got, err)
	}
}
