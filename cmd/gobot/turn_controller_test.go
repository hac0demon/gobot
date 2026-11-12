package main

import (
	"bytes"
	"context"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"gobot/pkg/agent"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func TestTurnControllerConsumesQueuedInputAfterPairedToolBatch(t *testing.T) {
	messages := []types.Message{
		{Role: "system", Content: "instructions"},
		{Role: "user", Content: "original goal"},
		{Role: "assistant", ToolCalls: []types.ToolCall{{ID: "call-1", Type: "function", Function: types.ToolCallFunction{Name: "read_local_file", Arguments: `{}`}}}},
		{Role: "tool", ToolCallID: "call-1", Content: "result"},
	}
	controller := newTurnController(nil, nil)
	if err := controller.QueueInput("Keep the change limited to the parser."); err != nil {
		t.Fatal(err)
	}
	loopCtx := &agent.LoopContext{
		Messages: &messages, MaxContextLength: 8192,
		Registry:    tools.NewRegistry(),
		ToolProfile: tools.ToolProfileFull,
	}
	if err := controller.AtSafePoint(context.Background(), loopCtx); err != nil {
		t.Fatal(err)
	}
	if len(messages) != 5 || messages[4].Role != "user" || messages[3].ToolCallID != "call-1" {
		t.Fatalf("steering input was not appended after the paired tool result: %#v", messages)
	}
	if controller.QueueLength() != 0 {
		t.Fatalf("queue length = %d", controller.QueueLength())
	}
}

func TestTurnControllerKeepsInputWhenContextBudgetRejectsIt(t *testing.T) {
	messages := []types.Message{{Role: "system", Content: strings.Repeat("x", 12000)}, {Role: "user", Content: "original"}}
	controller := newTurnController(nil, nil)
	var output bytes.Buffer
	controller.output = &output
	if err := controller.QueueInput("steer"); err != nil {
		t.Fatal(err)
	}
	loopCtx := &agent.LoopContext{Messages: &messages, MaxContextLength: 2048, Registry: tools.NewRegistry()}
	if err := controller.AtSafePoint(context.Background(), loopCtx); err != nil {
		t.Fatalf("over-budget steering input failed the active turn: %v", err)
	}
	if len(messages) != 2 || controller.QueueLength() != 1 {
		t.Fatalf("failed input was mutated or dropped: messages=%d queue=%d", len(messages), controller.QueueLength())
	}
	if !strings.Contains(output.String(), "retained for retry") {
		t.Fatalf("missing actionable retry message: %s", output.String())
	}
}

func TestTurnControllerRoutesSlashCommandsAtSafePoint(t *testing.T) {
	var messages []types.Message
	controller := newTurnController(&inspectCommands{sessionID: "s1"}, nil)
	if err := controller.QueueInput("/status"); err != nil {
		t.Fatal(err)
	}
	if err := controller.AtSafePoint(context.Background(), &agent.LoopContext{Messages: &messages}); err != nil {
		t.Fatal(err)
	}
	if len(messages) != 0 || controller.QueueLength() != 0 {
		t.Fatalf("slash command was sent as model input: messages=%d queue=%d", len(messages), controller.QueueLength())
	}
}

func TestTurnControllerDefersFusionModeTransitionUntilNextTurn(t *testing.T) {
	enabled := false
	commands := &fusionCommand{
		enabled: func() bool { return enabled },
		on:      func() error { enabled = true; return nil },
		off:     func() error { enabled = false; return nil },
		status:  func(io.Writer) error { return nil },
	}
	var output bytes.Buffer
	controller := newTurnController(&inspectCommands{fusion: commands}, &output)
	if err := controller.QueueInput("/fusion on"); err != nil {
		t.Fatal(err)
	}
	if err := controller.QueueInput("continue with parser work"); err != nil {
		t.Fatal(err)
	}
	loopCtx := &agent.LoopContext{Role: agent.RoleStandard}
	if err := controller.AtSafePoint(context.Background(), loopCtx); err != nil {
		t.Fatal(err)
	}
	if !enabled || loopCtx.Role != agent.RoleStandard || loopCtx.Fusion != nil {
		t.Fatalf("active turn was switched mid-run: enabled=%t role=%v fusion=%p", enabled, loopCtx.Role, loopCtx.Fusion)
	}
	if pending := controller.Pending(); len(pending) != 1 || pending[0] != "continue with parser work" {
		t.Fatalf("input after mode switch was not retained: %#v", pending)
	}
	if !strings.Contains(output.String(), "next turn") {
		t.Fatalf("mode transition output did not explain deferred activation: %q", output.String())
	}
}

func TestTurnControllerSetDraftCapsToOneMegabyte(t *testing.T) {
	controller := newTurnController(nil, nil)
	// A buffer larger than the queue limit, ending in a multi-byte rune that
	// straddles the cap, must be truncated on a rune boundary.
	draft := strings.Repeat("a", maxQueuedTurnBytes-1) + "é€"
	controller.SetDraft(draft)
	got := controller.TakeDraft()
	if len(got) > maxQueuedTurnBytes {
		t.Fatalf("draft length=%d, want <= %d", len(got), maxQueuedTurnBytes)
	}
	if !utf8.ValidString(got) {
		t.Fatalf("draft truncated mid-rune: invalid UTF-8 tail %q", got[len(got)-8:])
	}
}

func TestTurnControllerQueuedSlashCommandCannotWriteCanonicalHistory(t *testing.T) {
	messages := []types.Message{{Role: "system", Content: "instructions"}, {Role: "user", Content: "goal"}}
	sessionDir := t.TempDir()
	controller := newTurnController(&inspectCommands{sessionID: "s1"}, nil)
	if err := controller.QueueInput("/status"); err != nil {
		t.Fatal(err)
	}
	loopCtx := &agent.LoopContext{Messages: &messages, SessionDir: sessionDir}
	if err := controller.AtSafePoint(context.Background(), loopCtx); err != nil {
		t.Fatal(err)
	}
	if len(messages) != 2 {
		t.Fatalf("queued slash command mutated canonical history: %#v", messages)
	}
	if _, err := os.Stat(filepath.Join(sessionDir, "history.json")); !os.IsNotExist(err) {
		t.Fatalf("queued slash command persisted canonical history from the safe point: err=%v", err)
	}
	if controller.QueueLength() != 0 {
		t.Fatalf("slash command was not drained from the queue: %d", controller.QueueLength())
	}
}
