package agent

import (
	"context"
	"testing"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func TestEditAndVerifyFailsClosedHeadless(t *testing.T) {
	reg := tools.NewRegistry()
	reg.Register(&tools.EditAndVerifyTool{Registry: reg})
	guard := &SecurityGuard{mode: ModeAuto}
	guard.SetNonInteractive(true)
	out := ExecuteToolCallWithOutcome(context.Background(), &LoopContext{Registry: reg, Security: guard, SessionDir: t.TempDir()}, types.ToolCall{ID: "e1", Function: types.ToolCallFunction{Name: "edit_and_verify"}})
	if out.Status != ToolStatusPermissionDenied {
		t.Fatalf("headless dangerous composite should fail closed, got %s (%s)", out.Status, out.Text)
	}
}
