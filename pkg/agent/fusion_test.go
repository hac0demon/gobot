package agent

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"

	gobotCtx "gobot/pkg/context"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

type fusionTestLLM struct{}

func (fusionTestLLM) CallLLM(context.Context, types.ChatRequest) (*types.ChatResponse, error) {
	return nil, errors.New("unused")
}

type fusionTestLoop struct {
	run func(context.Context, *LoopContext) error
}

func (l fusionTestLoop) Run(ctx context.Context, loopCtx *LoopContext) error {
	return l.run(ctx, loopCtx)
}

func TestFusionDelegateSchemaIsRoleGatedAndAddedToCompactProfile(t *testing.T) {
	registry := tools.NewRegistry()
	registry.Register(&FusionDelegateTool{})
	registry.Register(fusionProfileTestTool("read_local_file"))
	state, err := tools.NewToolProfileState(tools.ToolProfileCompact, t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	ctx := &LoopContext{Registry: registry, ToolProfileState: state}
	definitions, err := ctx.ToolDefinitions()
	if err != nil {
		t.Fatal(err)
	}
	if hasFusionDefinition(definitions) {
		t.Fatal("standard role exposed fusion delegate")
	}
	ctx.Role, ctx.Fusion = RoleOrchestrator, &FusionRuntime{}
	definitions, err = ctx.ToolDefinitions()
	if err != nil {
		t.Fatal(err)
	}
	if !hasFusionDefinition(definitions) {
		t.Fatal("orchestrator did not receive fusion delegate in compact profile")
	}
	ctx.Role = RoleWorker
	definitions, err = ctx.ToolDefinitions()
	if err != nil {
		t.Fatal(err)
	}
	if hasFusionDefinition(definitions) {
		t.Fatal("worker exposed fusion delegate")
	}
}

func TestFusionExecutorRejectsStructuredHiddenDelegateCall(t *testing.T) {
	called := false
	runtime, err := NewFusionRuntime(FusionRuntimeConfig{Factory: FusionWorkerFactoryFunc(func(context.Context, FusionTask) (*FusionWorker, error) {
		called = true
		return nil, errors.New("unexpected worker construction")
	})})
	if err != nil {
		t.Fatal(err)
	}
	registry := tools.NewRegistry()
	registry.Register(NewFusionDelegateTool(runtime))
	messages := []types.Message{}
	model := "test"
	lctx := &LoopContext{Registry: registry, Security: NewSecurityGuard(), Messages: &messages, ModelID: &model, Role: RoleStandard}
	lctx.Security.SetNonInteractive(true)
	outcome := ExecuteToolCallWithOutcome(context.Background(), lctx, types.ToolCall{
		ID: "call_hidden", Type: "function", Function: types.ToolCallFunction{Name: FusionDelegateToolName, Arguments: `{"task":"do work"}`},
	})
	if outcome.Status != ToolStatusPermissionDenied || called {
		t.Fatalf("hidden dispatch outcome=%+v worker_called=%v", outcome, called)
	}
}

func TestFusionDispatchRunsIsolatedWorkerAndBoundsResult(t *testing.T) {
	parentMessages := []types.Message{{Role: "user", Content: "parent"}}
	parentModel := "orchestrator-model"
	parentClient := fusionTestLLM{}
	parent := &LoopContext{Messages: &parentMessages, ModelID: &parentModel, LLMClient: parentClient, CtxManager: &gobotCtx.ContextManager{}, Security: NewSecurityGuard()}
	var childCtx *LoopContext
	runtime, err := NewFusionRuntime(FusionRuntimeConfig{
		Factory: FusionWorkerFactoryFunc(func(_ context.Context, task FusionTask) (*FusionWorker, error) {
			if task.Prompt != "inspect the file" {
				t.Fatalf("worker prompt %q", task.Prompt)
			}
			childMessages := []types.Message{{Role: "user", Content: task.Prompt}}
			childModel := "worker-model"
			childCtx = &LoopContext{Messages: &childMessages, ModelID: &childModel, LLMClient: fusionTestLLM{}, CtxManager: &gobotCtx.ContextManager{}, SessionID: "worker-session", Registry: tools.NewRegistry(), Security: NewSecurityGuard()}
			return &FusionWorker{Context: childCtx, Loop: fusionTestLoop{run: func(_ context.Context, got *LoopContext) error {
				if got.Fusion != nil || got.Role != RoleWorker || got.AtSafePoint != nil || got.TaskState != nil || got.Security == nil {
					t.Fatalf("worker context was not isolated: %+v", got)
				}
				*got.Messages = append(*got.Messages, types.Message{Role: "assistant", Content: strings.Repeat("x", 128)})
				return nil
			}}}, nil
		}), MaxResultBytes: 64,
	})
	if err != nil {
		t.Fatal(err)
	}
	parent.Role, parent.Fusion = RoleOrchestrator, runtime
	ctx := withFusionCaller(context.Background(), parent, FusionDelegateToolName)
	snapshot, err := runtime.Dispatch(ctx, "inspect the file")
	if err != nil {
		t.Fatal(err)
	}
	if snapshot.Status != FusionTaskCompleted || len(snapshot.Result) != 64 {
		t.Fatalf("unexpected snapshot: %+v", snapshot)
	}
	if len(parentMessages) != 1 || parentMessages[0].Content != "parent" {
		t.Fatalf("worker modified parent history: %+v", parentMessages)
	}
	statuses := runtime.Status()
	if len(statuses) != 1 || statuses[0].ID != snapshot.ID || statuses[0].Status != FusionTaskCompleted {
		t.Fatalf("status did not retain completed task: %+v", statuses)
	}
}

func TestFusionDispatchRequiresAuthorizedOrchestratorAndRejectsRecursion(t *testing.T) {
	runtime, err := NewFusionRuntime(FusionRuntimeConfig{Factory: FusionWorkerFactoryFunc(func(context.Context, FusionTask) (*FusionWorker, error) {
		return &FusionWorker{}, nil
	})})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := runtime.Dispatch(context.Background(), "task"); err == nil {
		t.Fatal("dispatch without executor authorization succeeded")
	}
	parentMessages := []types.Message{}
	model := "parent"
	parent := &LoopContext{Messages: &parentMessages, ModelID: &model, LLMClient: fusionTestLLM{}, CtxManager: &gobotCtx.ContextManager{}, Security: NewSecurityGuard(), Role: RoleOrchestrator, Fusion: runtime}
	ctx := withFusionCaller(context.Background(), parent, FusionDelegateToolName)
	_, err = runtime.Dispatch(ctx, "task")
	if err == nil || !strings.Contains(err.Error(), "incomplete") {
		t.Fatalf("expected incomplete worker rejection, got %v", err)
	}
}

func TestFusionLimitAndSecurityFailClosed(t *testing.T) {
	if _, err := NewFusionRuntime(FusionRuntimeConfig{Factory: FusionWorkerFactoryFunc(func(context.Context, FusionTask) (*FusionWorker, error) {
		return nil, nil
	}), MaxResultBytes: maxFusionResultBytes + 1}); err == nil {
		t.Fatal("runtime accepted an unbounded result limit")
	}
	tool := NewFusionDelegateTool(&FusionRuntime{})
	if !tool.IsDangerous() {
		t.Fatal("delegate must use the existing dangerous-operation security approval path")
	}
}

type fusionProfileTestTool string

func (t fusionProfileTestTool) Name() string      { return string(t) }
func (t fusionProfileTestTool) IsDangerous() bool { return false }
func (t fusionProfileTestTool) Definition() tools.ToolDefinition {
	return tools.ToolDefinition{Type: "function", Function: tools.FunctionDef{Name: string(t), Parameters: map[string]any{"type": "object"}}}
}
func (t fusionProfileTestTool) Execute(context.Context, json.RawMessage) (string, error) {
	return "", nil
}

func hasFusionDefinition(definitions []tools.ToolDefinition) bool {
	for _, definition := range definitions {
		if definition.Function.Name == FusionDelegateToolName {
			return true
		}
	}
	return false
}

var _ types.LLMClient = fusionTestLLM{}
