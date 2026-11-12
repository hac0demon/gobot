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

func TestCommandArgumentRuneSafeWithMismatchedView(t *testing.T) {
	// The view reports a longer command token than the raw input actually has;
	// the byte-offset version would land mid-rune and drop the argument. The
	// rune-aware version measures the command token in the raw input instead.
	input := "/abç rest"
	view := "/abçXYZ rest"
	if got := commandArgument(input, view); got != "rest" {
		t.Fatalf("commandArgument() = %q, want %q", got, "rest")
	}
	// A wide (emoji) command name must not split the separator rune.
	wide := "/🚀edit draft"
	if got := commandArgument(wide, wide); got != "draft" {
		t.Fatalf("commandArgument() wide = %q, want %q", got, "draft")
	}
}
