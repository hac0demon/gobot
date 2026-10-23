package agent

import (
	"path/filepath"
	"strings"

	"gobot/pkg/tools"
)

// registerSessionArtifactTools exposes readers rooted in this active session's artifacts.
// Registry registration is idempotent, so both loop implementations can safely call it.
func registerSessionArtifactTools(lctx *LoopContext) {
	if lctx == nil || lctx.Registry == nil || strings.TrimSpace(lctx.SessionDir) == "" {
		return
	}
	artifactDir := filepath.Join(lctx.SessionDir, "artifacts")
	lctx.Registry.Register(tools.NewReadToolArtifactTool(artifactDir))
	lctx.Registry.Register(tools.NewSearchToolArtifactTool(artifactDir))
}
