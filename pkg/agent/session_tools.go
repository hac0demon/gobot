package agent

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"gobot/pkg/tools"
)

// registerSessionArtifactTools exposes readers rooted in this active session's artifacts.
// Registry registration is idempotent, so both loop implementations can safely call it.
func registerSessionArtifactTools(lctx *LoopContext) {
	if lctx == nil || lctx.Registry == nil {
		return
	}
	if lctx.ToolProfileState == nil {
		state, err := tools.NewToolProfileState(lctx.ToolProfile, lctx.SessionDir)
		if err == nil {
			lctx.ToolProfileState = state
		}
	}
	lctx.Registry.Register(&tools.AskUserTool{})
	lctx.Registry.Register(&tools.ReportBlockedTool{})
	if lctx.ToolProfileState != nil {
		lctx.Registry.Register(tools.NewDiscoverToolsTool(lctx.Registry, lctx.ToolProfileState))
	}
	if strings.TrimSpace(lctx.SessionDir) == "" {
		return
	}
	artifactDir := filepath.Join(lctx.SessionDir, "artifacts")
	lctx.Registry.Register(tools.NewReadToolArtifactTool(artifactDir))
	lctx.Registry.Register(tools.NewSearchToolArtifactTool(artifactDir))
}

// ConfigureSessionRuntime sets up session-persisted task state and opt-in project hooks.
// Loops call it automatically; the CLI can call it earlier to inspect pending outcomes.
func ConfigureSessionRuntime(lctx *LoopContext, projectDir string) error {
	if lctx == nil {
		return nil
	}
	if lctx.TaskState == nil {
		lctx.TaskState = NewTaskStateStore(lctx.SessionDir)
	}
	if lctx.Hooks == nil {
		if strings.TrimSpace(projectDir) == "" {
			projectDir, _ = os.Getwd()
		}
		lctx.Hooks = NewHookRunner(projectDir, lctx.SessionDir, lctx.Security)
	}
	if lctx.Registry != nil && lctx.ToolProfileState == nil {
		state, err := tools.NewToolProfileState(lctx.ToolProfile, lctx.SessionDir)
		if err != nil {
			return fmt.Errorf("load session tool profile: %w", err)
		}
		lctx.ToolProfileState = state
	}
	if lctx.Observations == nil && strings.TrimSpace(lctx.SessionDir) != "" {
		lctx.Observations = NewObservationState(lctx.SessionDir)
	}
	registerSessionArtifactTools(lctx)
	return nil
}
