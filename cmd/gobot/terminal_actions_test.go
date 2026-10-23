package main

import (
	"os"
	"strings"
	"testing"
)

func TestParseCommandArgs(t *testing.T) {
	got, err := parseCommandArgs(`"/path with spaces/editor" --wait 'two words'`)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"/path with spaces/editor", "--wait", "two words"}
	if strings.Join(got, "|") != strings.Join(want, "|") {
		t.Fatalf("parseCommandArgs() = %#v, want %#v", got, want)
	}
	if got := commandArgument("  /edit  first\n second  ", strings.TrimSpace("  /edit  first\n second  ")); got != " first\n second  " {
		t.Fatalf("commandArgument() = %q; want raw argument bytes", got)
	}
	nbspInput := "\u00a0/edit\u00a0\u00a0draft  "
	if got := commandArgument(nbspInput, strings.TrimSpace(nbspInput)); got != "\u00a0draft  " {
		t.Fatalf("commandArgument() with Unicode spacing = %q; want preserved raw argument", got)
	}
	if _, err := parseCommandArgs(`editor "unfinished`); err == nil {
		t.Fatal("expected unterminated quote error")
	}
}

func writeExecutable(t *testing.T, path, contents string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(contents), 0700); err != nil {
		t.Fatal(err)
	}
}
