package acp

import "gobot/pkg/config"

// SandboxCommand returns a delegated agent command wrapped by the configured OS
// sandbox launcher (ai-jail by default). argv is preserved exactly; no shell is
// involved. The launcher falls back to the unwrapped command when it is absent.
func SandboxCommand(sandbox config.AgentSandboxConfig, path string, args ...string) Command {
	wrappedPath, wrappedArgs, _ := sandbox.WrapCommand(path, args)
	return Command{Path: wrappedPath, Args: wrappedArgs}
}
