package tools

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

type fakeSubTool struct {
	name   string
	result string
	err    error
	calls  *int
}

func (t fakeSubTool) Name() string { return t.name }
func (t fakeSubTool) Definition() ToolDefinition {
	return ToolDefinition{Function: FunctionDef{Name: t.name}}
}
func (t fakeSubTool) Execute(context.Context, json.RawMessage) (string, error) {
	if t.calls != nil {
		*t.calls++
	}
	return t.result, t.err
}
func (fakeSubTool) IsDangerous() bool { return true }

func TestEditAndVerifyRunsBothHalvesInOrder(t *testing.T) {
	var editCalls, cmdCalls int
	r := NewRegistry()
	r.Register(fakeSubTool{name: "apply_patch", result: "patch applied", calls: &editCalls})
	r.Register(fakeSubTool{name: "run_terminal_command", result: "go test: ok", calls: &cmdCalls})
	r.Register(&EditAndVerifyTool{Registry: r})

	out, err := r.Execute(context.Background(), "edit_and_verify", json.RawMessage(`{"files":[{"path":"a.go","operation":"create","content":"x"}],"command":"go test"}`))
	if err != nil {
		t.Fatal(err)
	}
	if editCalls != 1 || cmdCalls != 1 {
		t.Fatalf("edit calls=%d command calls=%d, want 1 each", editCalls, cmdCalls)
	}
	if !strings.Contains(out, "patch applied") || !strings.Contains(out, "go test: ok") {
		t.Fatalf("combined output missing an outcome: %q", out)
	}
}

func TestEditAndVerifySkipsCommandWhenEditFails(t *testing.T) {
	var cmdCalls int
	r := NewRegistry()
	r.Register(fakeSubTool{name: "apply_patch", result: "preflight rejected", err: errors.New("edit failed")})
	r.Register(fakeSubTool{name: "run_terminal_command", result: "should not run", calls: &cmdCalls})
	r.Register(&EditAndVerifyTool{Registry: r})

	out, err := r.Execute(context.Background(), "edit_and_verify", json.RawMessage(`{"files":[{"path":"a.go","operation":"update"}],"command":"go test"}`))
	if err == nil {
		t.Fatal("expected the edit failure to surface as a tool error")
	}
	if cmdCalls != 0 {
		t.Fatalf("command ran %d times after a failed edit", cmdCalls)
	}
	if !strings.Contains(out, "preflight rejected") {
		t.Fatalf("edit failure text lost: %q", out)
	}
}

func TestEditAndVerifyReturnsCommandFailureAsError(t *testing.T) {
	r := NewRegistry()
	r.Register(fakeSubTool{name: "apply_patch", result: "patch applied"})
	r.Register(fakeSubTool{name: "run_terminal_command", result: "FAIL: build error", err: errors.New("exit status 1")})
	r.Register(&EditAndVerifyTool{Registry: r})

	out, err := r.Execute(context.Background(), "edit_and_verify", json.RawMessage(`{"files":[{"path":"a.go","operation":"create","content":"x"}],"command":"go build"}`))
	if err == nil {
		t.Fatal("a failing verification command must return an error, not a nil-success")
	}
	if !strings.Contains(out, "patch applied") || !strings.Contains(out, "FAIL: build error") {
		t.Fatalf("both outcomes must be present even on failure: %q", out)
	}
}

func TestEditAndVerifyRejectsIncompleteArguments(t *testing.T) {
	r := NewRegistry()
	r.Register(fakeSubTool{name: "apply_patch", result: "x"})
	r.Register(fakeSubTool{name: "run_terminal_command", result: "y"})
	r.Register(&EditAndVerifyTool{Registry: r})
	if _, err := r.Execute(context.Background(), "edit_and_verify", json.RawMessage(`{"command":"go test"}`)); err == nil {
		t.Fatal("missing patch should be rejected")
	}
	if _, err := r.Execute(context.Background(), "edit_and_verify", json.RawMessage(`{"files":[{"path":"a"}],"command":""}`)); err == nil {
		t.Fatal("missing command should be rejected")
	}
}
