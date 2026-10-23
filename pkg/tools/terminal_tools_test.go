package tools

import (
	"context"
	"encoding/json"
	"strings"
	"testing"
	"time"
)

func TestRunTerminalCommandReturnsOutputAndErrorOnNonzeroExit(t *testing.T) {
	tool := &RunTerminalCommandTool{}
	result, err := tool.Execute(context.Background(), json.RawMessage(`{"command":"printf 'stdout marker'; printf 'stderr marker' >&2; exit 7"}`))
	if err == nil {
		t.Fatal("expected nonzero exit error")
	}
	if !strings.Contains(result, "stdout marker") || !strings.Contains(result, "stderr marker") {
		t.Fatalf("lost command output: %q", result)
	}
}

func TestRunTerminalCommandReturnsPartialOutputWhenCanceled(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()
	tool := &RunTerminalCommandTool{}
	result, err := tool.Execute(ctx, json.RawMessage(`{"command":"printf before-cancel; sleep 3"}`))
	if err == nil {
		t.Fatal("expected cancellation error")
	}
	if !strings.Contains(result, "before-cancel") {
		t.Fatalf("lost partial output: %q", result)
	}
}
