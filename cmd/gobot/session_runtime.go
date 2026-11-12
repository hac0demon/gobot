package main

import (
	"encoding/json"
	"fmt"
	"os"

	"gobot/pkg/agent"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func cloneCanonicalMessages(messages []types.Message) ([]types.Message, error) {
	data, err := json.Marshal(messages)
	if err != nil {
		return nil, err
	}
	var cloned []types.Message
	if err := json.Unmarshal(data, &cloned); err != nil {
		return nil, err
	}
	return cloned, nil
}

type cliSessionRuntime struct {
	workspace  string
	sessionID  string
	sessionDir string
	// contextBudget is the budget the runtime was created with; a fork reuses it
	// so the fork matches the initial session's context-budget semantics.
	contextBudget int
	contexts      *agent.SessionContextState
	profiles      *tools.ToolProfileState
	metrics       *agent.SessionMetrics
	task          *agent.TaskStateStore
	jobs          *tools.ShellJobTools
	controller    *turnController
}

func newCLISessionRuntime(workspace, sessionID, sessionDir string, contextBudget int) (*cliSessionRuntime, error) {
	runtime := &cliSessionRuntime{workspace: workspace, sessionID: sessionID, sessionDir: sessionDir, contextBudget: contextBudget}
	contexts, err := agent.NewSessionContextState(workspace, sessionDir, contextBudget)
	if err != nil {
		return nil, fmt.Errorf("load session context pins: %w", err)
	}
	// A model recommendation is informational; a fresh session keeps the full
	// schema set until the user explicitly selects compact mode.
	profiles, err := tools.NewToolProfileState(tools.ToolProfileFull, sessionDir)
	if err != nil {
		return nil, fmt.Errorf("load tool profile: %w", err)
	}
	jobs, err := tools.NewShellJobTools(sessionDir, workspace)
	if err != nil {
		return nil, fmt.Errorf("initialize session shell jobs: %w", err)
	}
	runtime.contexts = contexts
	runtime.profiles = profiles
	runtime.metrics = &agent.SessionMetrics{}
	runtime.task = agent.NewTaskStateStore(sessionDir)
	runtime.jobs = jobs
	return runtime, nil
}

func (r *cliSessionRuntime) registerTools(registry *tools.Registry) {
	if r == nil || registry == nil {
		return
	}
	registry.Register(&tools.ApplyPatchTool{WorkspaceRoot: r.workspace})
	if r.jobs != nil {
		registry.RegisterMulti(r.jobs)
	}
}

// unregisterTools removes the tool registrations this runtime added so a closed
// runtime's tools cannot be invoked or advertised from a shared registry.
func (r *cliSessionRuntime) unregisterTools(registry *tools.Registry) {
	if r == nil || registry == nil {
		return
	}
	registry.Unregister((&tools.ApplyPatchTool{WorkspaceRoot: r.workspace}).Name())
	if r.jobs != nil {
		for _, def := range r.jobs.Definitions() {
			registry.Unregister(def.Function.Name)
		}
	}
}

func (r *cliSessionRuntime) setInspector(inspector *inspectCommands, output *os.File) {
	if inspector != nil {
		inspector.workspace = r.workspace
		inspector.sessionID = r.sessionID
		inspector.contexts = r.contexts
		inspector.profiles = r.profiles
		inspector.metrics = r.metrics
		inspector.task = r.task
		inspector.jobs = r.jobs
	}
	r.controller = newTurnController(inspector, output)
}

func (r *cliSessionRuntime) attach(loopCtx *agent.LoopContext) error {
	if loopCtx == nil {
		return nil
	}
	loopCtx.ContextState = r.contexts
	loopCtx.ToolProfileState = r.profiles
	loopCtx.TaskState = r.task
	loopCtx.Metrics = r.metrics
	if r.controller != nil && r.controller.inspect != nil && r.controller.inspect.syncFusion != nil {
		r.controller.inspect.syncFusion(loopCtx)
	}
	if err := agent.ConfigureSessionRuntime(loopCtx, r.workspace); err != nil {
		return err
	}
	if r.controller != nil {
		loopCtx.AtSafePoint = r.controller.AtSafePoint
	}
	if state, err := r.task.Load(); err == nil && state.Status == agent.TaskNeedsInput {
		loopCtx.PendingQuestion = state.Question
	} else if err != nil && !os.IsNotExist(err) {
		return fmt.Errorf("load durable task status: %w", err)
	}
	return nil
}

func (r *cliSessionRuntime) switchToFork(workspace string, fork SessionFork, registry *tools.Registry, inspector *inspectCommands, output *os.File) error {
	if r.controller != nil && r.controller.QueueLength() > 0 {
		return fmt.Errorf("cannot switch sessions while queued input remains")
	}
	// Reuse the budget this runtime was created with so the fork matches the
	// initial session's context-budget semantics rather than an attachment-only
	// or hardcoded fallback.
	budget := r.contextBudget
	next, err := newCLISessionRuntime(workspace, fork.ID, fork.Dir, budget)
	if err != nil {
		return err
	}
	// Drop the parent's registrations before closing its jobs so the shared
	// registry never advertises or invokes a closed parent tool, then register
	// the fork's live tools.
	r.unregisterTools(registry)
	if r.jobs != nil {
		if err := r.jobs.Close(); err != nil {
			_ = next.jobs.Close()
			// The switch failed: restore the parent's registrations and leave the
			// parent runtime active with its (still-open) tools.
			r.registerTools(registry)
			return fmt.Errorf("close parent session jobs: %w", err)
		}
	}
	next.registerTools(registry)
	*r = *next
	agent.ClearWorkspaceCheckpoint()
	if inspector != nil {
		r.setInspector(inspector, output)
	}
	return nil
}
