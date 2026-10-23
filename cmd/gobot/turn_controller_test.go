package main

import (
	"bytes"
	"context"
	"strings"
	"testing"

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
