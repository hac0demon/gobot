package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"sync"
	"time"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

const (
	FusionDelegateToolName = "fusion_delegate"
	maxFusionTaskBytes     = 32 * 1024
	maxFusionResultBytes   = 64 * 1024
	maxFusionGoalBytes     = 8 * 1024
	maxFusionTaskHistory   = 32
	defaultFusionTimeout   = 10 * time.Minute
	maxFusionTimeout       = 30 * time.Minute
	defaultFusionMaxDepth  = 8
	maxFusionMaxDepth      = 16
)

type AgentRole uint8

const (
	RoleStandard AgentRole = iota
	RoleOrchestrator
	RoleWorker
)

type FusionTask struct {
	ID           string
	Prompt       string
	OriginalGoal string
}

type FusionTaskStatus string

const (
	FusionTaskQueued    FusionTaskStatus = "queued"
	FusionTaskRunning   FusionTaskStatus = "running"
	FusionTaskCompleted FusionTaskStatus = "completed"
	FusionTaskFailed    FusionTaskStatus = "failed"
	FusionTaskCanceled  FusionTaskStatus = "canceled"
)

type FusionTaskSnapshot struct {
	ID        string           `json:"id"`
	Prompt    string           `json:"prompt"`
	Status    FusionTaskStatus `json:"status"`
	Result    string           `json:"result,omitempty"`
	Error     string           `json:"error,omitempty"`
	StartedAt time.Time        `json:"started_at,omitempty"`
	EndedAt   time.Time        `json:"ended_at,omitempty"`
}

type FusionWorker struct {
	Loop    AgentLoop
	Context *LoopContext
	Close   func() error
}

type FusionWorkerFactory interface {
	CreateWorker(context.Context, FusionTask) (*FusionWorker, error)
}

type FusionWorkerFactoryFunc func(context.Context, FusionTask) (*FusionWorker, error)

func (f FusionWorkerFactoryFunc) CreateWorker(ctx context.Context, task FusionTask) (*FusionWorker, error) {
	return f(ctx, task)
}

type FusionRuntimeConfig struct {
	Factory        FusionWorkerFactory
	MaxTaskBytes   int
	MaxResultBytes int
	// WorkerMode is set only when the operator explicitly selected a mode for
	// workers. Approval grants are never copied from the orchestrator guard.
	WorkerMode     *OperatingMode
	WorkerTimeout  time.Duration
	WorkerMaxDepth int
}

type FusionRuntime struct {
	factory        FusionWorkerFactory
	maxTaskBytes   int
	maxResultBytes int
	workerMode     *OperatingMode
	workerTimeout  time.Duration
	workerMaxDepth int
	serial         chan struct{}
	mu             sync.Mutex
	tasks          map[string]*FusionTaskSnapshot
	order          []string
	cancel         map[string]context.CancelFunc
}

func NewFusionRuntime(cfg FusionRuntimeConfig) (*FusionRuntime, error) {
	if cfg.Factory == nil {
		return nil, errors.New("fusion worker factory is required")
	}
	if cfg.MaxTaskBytes <= 0 {
		cfg.MaxTaskBytes = maxFusionTaskBytes
	}
	if cfg.MaxResultBytes <= 0 {
		cfg.MaxResultBytes = maxFusionResultBytes
	}
	if cfg.MaxTaskBytes > maxFusionTaskBytes || cfg.MaxResultBytes > maxFusionResultBytes {
		return nil, fmt.Errorf("fusion limits exceed hard bounds (%d task bytes, %d result bytes)", maxFusionTaskBytes, maxFusionResultBytes)
	}
	if cfg.WorkerTimeout <= 0 {
		cfg.WorkerTimeout = defaultFusionTimeout
	}
	if cfg.WorkerTimeout > maxFusionTimeout {
		return nil, fmt.Errorf("fusion worker timeout exceeds hard bound (%s)", maxFusionTimeout)
	}
	if cfg.WorkerMaxDepth <= 0 {
		cfg.WorkerMaxDepth = defaultFusionMaxDepth
	}
	if cfg.WorkerMaxDepth > maxFusionMaxDepth {
		return nil, fmt.Errorf("fusion worker depth exceeds hard bound (%d)", maxFusionMaxDepth)
	}
	var workerMode *OperatingMode
	if cfg.WorkerMode != nil {
		mode := *cfg.WorkerMode
		workerMode = &mode
	}
	return &FusionRuntime{
		factory: cfg.Factory, maxTaskBytes: cfg.MaxTaskBytes, maxResultBytes: cfg.MaxResultBytes,
		workerMode: workerMode, workerTimeout: cfg.WorkerTimeout, workerMaxDepth: cfg.WorkerMaxDepth,
		serial: make(chan struct{}, 1), tasks: make(map[string]*FusionTaskSnapshot), cancel: make(map[string]context.CancelFunc),
	}, nil
}

func (r *FusionRuntime) Status() []FusionTaskSnapshot {
	if r == nil {
		return nil
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]FusionTaskSnapshot, 0, len(r.tasks))
	for _, id := range r.order {
		if task := r.tasks[id]; task != nil {
			out = append(out, *task)
		}
	}
	return out
}

func (r *FusionRuntime) Cancel(taskID string) error {
	if r == nil {
		return errors.New("fusion runtime is unavailable")
	}
	r.mu.Lock()
	defer r.mu.Unlock()
	cancel := r.cancel[taskID]
	if cancel == nil {
		return fmt.Errorf("fusion task %q is not running", taskID)
	}
	cancel()
	return nil
}

// Dispatch runs one isolated worker at a time. The executor supplies the
// authorized caller context; direct calls outside the normal tool path fail closed.
func (r *FusionRuntime) Dispatch(ctx context.Context, prompt string) (FusionTaskSnapshot, error) {
	if r == nil {
		return FusionTaskSnapshot{}, errors.New("fusion runtime is unavailable")
	}
	caller, authorized := fusionCallerFromContext(ctx)
	if !authorized || caller.Role != RoleOrchestrator || caller.Fusion != r {
		return FusionTaskSnapshot{}, errors.New("fusion dispatch requires an authorized orchestrator context")
	}
	prompt = strings.TrimSpace(prompt)
	if prompt == "" || len(prompt) > r.maxTaskBytes {
		return FusionTaskSnapshot{}, fmt.Errorf("fusion task must contain 1 to %d bytes", r.maxTaskBytes)
	}
	originalGoal, err := fusionOriginalGoal(caller.LoopContext)
	if err != nil {
		return FusionTaskSnapshot{}, err
	}
	id := types.NewRequestID()
	task := &FusionTaskSnapshot{ID: id, Prompt: prompt, Status: FusionTaskQueued}
	r.mu.Lock()
	if !r.makeTaskRoomLocked() {
		r.mu.Unlock()
		return FusionTaskSnapshot{}, fmt.Errorf("fusion task history is full (%d tasks)", maxFusionTaskHistory)
	}
	r.tasks[id] = task
	r.order = append(r.order, id)
	workerCtx, cancel := context.WithTimeout(ctx, r.workerTimeout)
	r.cancel[id] = cancel
	r.mu.Unlock()
	defer cancel()

	select {
	case r.serial <- struct{}{}:
	case <-workerCtx.Done():
		err := workerCtx.Err()
		r.finish(id, FusionTaskCanceled, "", err)
		return r.snapshot(id), err
	}
	defer func() { <-r.serial }()
	r.mu.Lock()
	task.Status = FusionTaskRunning
	task.StartedAt = time.Now().UTC()
	r.mu.Unlock()

	worker, err := r.factory.CreateWorker(workerCtx, FusionTask{
		ID: id, Prompt: prompt, OriginalGoal: originalGoal,
	})
	if err == nil {
		err = validateAndIsolateFusionWorker(caller.LoopContext, worker, r.workerMode, r.workerMaxDepth)
	}
	if err == nil {
		err = worker.Loop.Run(workerCtx, worker.Context)
	}
	if err == nil && workerCtx.Err() != nil {
		err = workerCtx.Err()
	}
	if worker != nil && worker.Close != nil {
		if closeErr := worker.Close(); closeErr != nil {
			err = errors.Join(err, fmt.Errorf("close fusion worker: %w", closeErr))
		}
	}
	result := ""
	if err == nil {
		result = lastAssistantText(worker.Context.Messages)
		if result == "" {
			err = errors.New("fusion worker completed without an assistant result")
		} else if len(result) > r.maxResultBytes {
			result = truncateUTF8(result, r.maxResultBytes)
		}
	}
	status := FusionTaskCompleted
	if err != nil {
		status = FusionTaskFailed
		if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || workerCtx.Err() != nil {
			status = FusionTaskCanceled
		}
	}
	r.finish(id, status, result, err)
	snapshot := r.snapshot(id)
	if err != nil {
		return snapshot, err
	}
	return snapshot, nil
}

func fusionOriginalGoal(lctx *LoopContext) (string, error) {
	if lctx == nil {
		return "", nil
	}
	if lctx.Messages != nil {
		for i := len(*lctx.Messages) - 1; i >= 0; i-- {
			message := (*lctx.Messages)[i]
			if message.Role != "user" {
				continue
			}
			goal := message.Content
			if strings.TrimSpace(goal) != "" && !isSyntheticFusionSubtask(goal) {
				return boundedFusionOriginalGoal(goal)
			}
		}
	}
	if lctx.TaskState != nil {
		state, err := lctx.TaskState.Load()
		if err != nil {
			return "", fmt.Errorf("load durable task goal for Fusion: %w", err)
		}
		goal := state.Goal
		if strings.TrimSpace(goal) != "" && !isSyntheticFusionSubtask(goal) {
			return boundedFusionOriginalGoal(goal)
		}
	}
	return "", nil
}

func boundedFusionOriginalGoal(goal string) (string, error) {
	if len(goal) > maxFusionGoalBytes {
		return "", fmt.Errorf("Fusion original goal is %d bytes, exceeding the %d-byte worker limit; no worker was started. Narrow the original request or disable Fusion for this delegation", len(goal), maxFusionGoalBytes)
	}
	return goal, nil
}

func isSyntheticFusionSubtask(prompt string) bool {
	firstLine := prompt
	if i := strings.IndexByte(firstLine, '\n'); i >= 0 {
		firstLine = firstLine[:i]
	}
	firstLine = strings.ToUpper(strings.TrimSpace(firstLine))
	return strings.HasPrefix(firstLine, "[SUB-TASK]") || strings.HasPrefix(firstLine, "[SUB-TASK ") ||
		strings.HasPrefix(firstLine, "[SUBTASK]") || strings.HasPrefix(firstLine, "[SUBTASK ")
}

// ExecuteFusionDelegation routes an ACP or MCP bridge through the same executor
// authorization and role checks used for model-issued tool calls.
func ExecuteFusionDelegation(ctx context.Context, parent *LoopContext, rawArgs json.RawMessage) ToolOutcome {
	if parent == nil || parent.Registry == nil || parent.Registry.Get(FusionDelegateToolName) == nil {
		return ToolOutcome{Status: ToolStatusFailure, Text: "Error: Fusion delegate tool is unavailable."}
	}
	return ExecuteToolCallWithOutcome(ctx, parent, types.ToolCall{
		ID: types.NewRequestID(), Type: "function",
		Function: types.ToolCallFunction{Name: FusionDelegateToolName, Arguments: string(rawArgs)},
	})
}

func (r *FusionRuntime) makeTaskRoomLocked() bool {
	for len(r.order) >= maxFusionTaskHistory {
		removed := false
		for index, id := range r.order {
			task := r.tasks[id]
			if task != nil && (task.Status == FusionTaskCompleted || task.Status == FusionTaskFailed || task.Status == FusionTaskCanceled) {
				delete(r.tasks, id)
				r.order = append(r.order[:index], r.order[index+1:]...)
				removed = true
				break
			}
		}
		if !removed {
			return false
		}
	}
	return true
}

func (r *FusionRuntime) snapshot(id string) FusionTaskSnapshot {
	r.mu.Lock()
	defer r.mu.Unlock()
	if task := r.tasks[id]; task != nil {
		return *task
	}
	return FusionTaskSnapshot{}
}

func (r *FusionRuntime) finish(id string, status FusionTaskStatus, result string, err error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if task := r.tasks[id]; task != nil {
		task.Status, task.Result, task.EndedAt = status, result, time.Now().UTC()
		if err != nil {
			task.Error = truncateUTF8(err.Error(), maxFusionResultBytes)
		}
	}
	delete(r.cancel, id)
}

type fusionCallerContextKey struct{}

type fusionCallerContext struct {
	*LoopContext
	toolName   string
	authorized bool
}

func withFusionCaller(ctx context.Context, lctx *LoopContext, toolName string) context.Context {
	return context.WithValue(ctx, fusionCallerContextKey{}, fusionCallerContext{LoopContext: lctx, toolName: toolName, authorized: true})
}

func fusionCallerFromContext(ctx context.Context) (fusionCallerContext, bool) {
	if ctx == nil {
		return fusionCallerContext{}, false
	}
	caller, ok := ctx.Value(fusionCallerContextKey{}).(fusionCallerContext)
	return caller, ok && caller.authorized && caller.toolName == FusionDelegateToolName
}

type FusionDelegateTool struct{ runtime *FusionRuntime }

func NewFusionDelegateTool(runtime *FusionRuntime) *FusionDelegateTool {
	return &FusionDelegateTool{runtime: runtime}
}

func (t *FusionDelegateTool) Name() string      { return FusionDelegateToolName }
func (t *FusionDelegateTool) IsDangerous() bool { return true }
func (t *FusionDelegateTool) Definition() tools.ToolDefinition {
	return tools.ToolDefinition{Type: "function", Function: tools.FunctionDef{
		Name:        t.Name(),
		Description: "Delegate one bounded, isolated subtask to a local worker. The worker cannot delegate further.",
		Parameters: map[string]any{"type": "object", "properties": map[string]any{
			"task": map[string]any{"type": "string", "minLength": 1, "maxLength": maxFusionTaskBytes, "description": "A self-contained subtask for the local worker."},
		}, "required": []string{"task"}},
	}}
}

func (t *FusionDelegateTool) Execute(ctx context.Context, raw json.RawMessage) (string, error) {
	var args struct {
		Task string `json:"task"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", fmt.Errorf("invalid fusion delegate arguments: %w", err)
	}
	caller, ok := fusionCallerFromContext(ctx)
	if !ok || caller.Role != RoleOrchestrator || caller.Fusion != t.runtime {
		return "", errors.New("fusion dispatch is disabled or caller is not an orchestrator")
	}
	snapshot, err := t.runtime.Dispatch(ctx, args.Task)
	if err != nil {
		if snapshot.ID == "" {
			return "", err
		}
		return "", fmt.Errorf("fusion task %s %s: %w", snapshot.ID, snapshot.Status, err)
	}
	b, _ := json.Marshal(snapshot)
	return string(b), nil
}

func filterFusionDefinitions(definitions []tools.ToolDefinition, lctx *LoopContext) []tools.ToolDefinition {
	if lctx != nil && lctx.Fusion != nil && lctx.Role == RoleOrchestrator {
		for _, definition := range definitions {
			if definition.Function.Name == FusionDelegateToolName {
				return definitions
			}
		}
		if lctx.Registry != nil {
			if entry := lctx.Registry.Get(FusionDelegateToolName); entry != nil {
				return append(definitions, entry.Definition)
			}
		}
		return definitions
	}
	filtered := make([]tools.ToolDefinition, 0, len(definitions))
	for _, definition := range definitions {
		name := definition.Function.Name
		denied := name == FusionDelegateToolName
		if lctx != nil && lctx.Role == RoleWorker {
			denied = isFusionRoleDeniedTool(name)
		}
		if !denied {
			filtered = append(filtered, definition)
		}
	}
	return filtered
}

// Orchestrators may inspect and delegate. Unknown tools, including MCP tools,
// fail closed until an explicit read-only capability is reviewed here.
func fusionRoleAllowsTool(lctx *LoopContext, toolName, detail string) bool {
	if toolName == FusionDelegateToolName {
		return lctx != nil && lctx.Role == RoleOrchestrator && lctx.Fusion != nil
	}
	if lctx == nil {
		return true
	}
	if lctx.Role == RoleWorker {
		if isFusionRoleDeniedTool(toolName) {
			return false
		}
		return true
	}
	if lctx.Role != RoleOrchestrator {
		return true
	}
	switch toolName {
	case "read_local_file", "read_files_batch", "find_files", "search_grep", "ast_search", "fuzzy_find", "process_data_query",
		"web_search", "open_url", "web_extract", "read_tool_artifact", "search_tool_artifact":
		return true
	case "run_terminal_command", "shell_exec":
		return IsSafeReadCommand(detail)
	default:
		return false
	}
}

func isFusionRoleDeniedTool(toolName string) bool {
	name := strings.ToLower(toolName)
	if name == FusionDelegateToolName || name == "ask_user" || name == "experience" ||
		strings.HasPrefix(name, "mcp_") || strings.HasPrefix(name, "mcp.") || strings.Contains(name, "acp") ||
		strings.Contains(name, "handoff") || strings.Contains(name, "delegate") {
		return true
	}
	return false
}

func truncateUTF8(value string, maxBytes int) string {
	if len(value) <= maxBytes {
		return value
	}
	for maxBytes > 0 && value[maxBytes]&0xc0 == 0x80 {
		maxBytes--
	}
	return value[:maxBytes]
}

func validateAndIsolateFusionWorker(parent *LoopContext, worker *FusionWorker, workerMode *OperatingMode, maxDepth int) error {
	if worker == nil || worker.Loop == nil || worker.Context == nil || worker.Context.Messages == nil || worker.Context.ModelID == nil {
		return errors.New("fusion worker factory returned an incomplete worker")
	}
	child := worker.Context
	if child.Messages == parent.Messages || child.ModelID == parent.ModelID || child.SessionID == "" || child.SessionID == parent.SessionID {
		return errors.New("fusion worker must have independent history, model identity, and session id")
	}
	if child.CtxManager == parent.CtxManager || child.LLMClient == nil || samePointer(child.LLMClient, parent.LLMClient) {
		return errors.New("fusion worker must have an independent context manager and model client")
	}
	if child.Security == nil || child.Security == parent.Security {
		return errors.New("fusion worker must have an independent security guard")
	}
	if child.Hooks == parent.Hooks && child.Hooks != nil {
		return errors.New("fusion worker must have independent project hooks")
	}
	if child.ContextState != nil && child.ContextState == parent.ContextState {
		return errors.New("fusion worker must have independent session context state")
	}
	if child.SessionDir != "" && child.SessionDir == parent.SessionDir {
		return errors.New("fusion worker must have an independent session directory")
	}
	if child.Hooks != nil {
		if child.Hooks.Security == parent.Security {
			return errors.New("fusion worker hooks cannot share the orchestrator security guard")
		}
		if child.Hooks.Security != nil && child.Hooks.Security != child.Security {
			return errors.New("fusion worker hooks must use the worker security guard")
		}
		child.Hooks.Security = child.Security
	}
	if child.Registry != nil && child.Registry.Get(FusionDelegateToolName) != nil {
		return errors.New("fusion workers cannot register the delegate tool")
	}
	child.Fusion = nil
	child.Role = RoleWorker
	if workerMode != nil {
		child.Security.SetMode(*workerMode)
	} else {
		child.Security.SetMode(ModeAuto)
	}
	child.Security.SetNonInteractive(true)
	child.AtSafePoint = nil
	child.TaskState = nil
	child.PendingQuestion = nil
	child.SkipTaskLifecycle = true
	child.DisableEscalation = true
	child.Emitter = nil
	child.OnDelta = nil
	boundFusionLoopDepth(worker.Loop, maxDepth)
	return nil
}

func boundFusionLoopDepth(loop AgentLoop, maxDepth int) {
	switch typed := loop.(type) {
	case *ReActLoop:
		if typed.MaxDepth <= 0 || typed.MaxDepth > maxDepth {
			typed.MaxDepth = maxDepth
		}
	case *PlanExecuteLoop:
		if typed.MaxDepth <= 0 || typed.MaxDepth > maxDepth {
			typed.MaxDepth = maxDepth
		}
	case *HierarchicalLoop:
		boundFusionLoopDepth(typed.Planner, maxDepth)
		boundFusionLoopDepth(typed.Worker, maxDepth)
	}
}

func samePointer(a, b any) bool {
	if a == nil || b == nil {
		return a == nil && b == nil
	}
	va, vb := reflect.ValueOf(a), reflect.ValueOf(b)
	if va.Type() != vb.Type() || va.Kind() != reflect.Pointer {
		return false
	}
	return va.Pointer() == vb.Pointer()
}

func lastAssistantText(messages *[]types.Message) string {
	if messages == nil {
		return ""
	}
	for i := len(*messages) - 1; i >= 0; i-- {
		if (*messages)[i].Role == "assistant" && strings.TrimSpace((*messages)[i].Content) != "" {
			return (*messages)[i].Content
		}
	}
	return ""
}
