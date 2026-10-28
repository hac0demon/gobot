package agent

import (
	"context"
	"encoding/json"
	"testing"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

type contextApprovalFixtureTool struct{ executed bool }

func (t *contextApprovalFixtureTool) Name() string      { return "context_approval_fixture" }
func (t *contextApprovalFixtureTool) IsDangerous() bool { return true }
func (t *contextApprovalFixtureTool) Definition() tools.ToolDefinition {
	return tools.ToolDefinition{Type: "function", Function: tools.FunctionDef{Name: t.Name(), Parameters: map[string]any{"type": "object"}}}
}
func (t *contextApprovalFixtureTool) Execute(context.Context, json.RawMessage) (string, error) {
	t.executed = true
	return "executed", nil
}

func TestExecutorPassesOperationContextIntoApprovalAndCancelsBeforeTool(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	guard := NewSecurityGuard()
	guard.SetMode(ModeManual)
	guard.SetApprovalCallback(func(request ApprovalRequest) ApprovalDecision {
		if request.Context != ctx {
			t.Errorf("approval request context = %v, want executor context", request.Context)
		}
		cancel()
		return ApprovalAllowOnce
	})
	tool := &contextApprovalFixtureTool{}
	registry := tools.NewRegistry()
	registry.Register(tool)
	messages := []types.Message{}
	lctx := &LoopContext{Registry: registry, Security: guard, Messages: &messages, Role: RoleStandard}
	outcome := ExecuteToolCallWithOutcome(ctx, lctx, types.ToolCall{
		ID: "cancel-approval", Type: "function",
		Function: types.ToolCallFunction{Name: tool.Name(), Arguments: `{}`},
	})
	if outcome.Status != ToolStatusCanceled || tool.executed {
		t.Fatalf("canceled authorization outcome=%+v tool_executed=%v", outcome, tool.executed)
	}
}
