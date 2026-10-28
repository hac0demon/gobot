//go:build darwin

package tools

import (
	"context"
	"fmt"
	"os"
	"os/exec"
)

type darwinShellSandboxBackend struct {
	root   string
	config ShellSandboxConfig
	path   string
}

func newPlatformShellSandboxBackend(config ShellSandboxConfig, root string) (shellSandboxBackend, error) {
	const sandboxExec = "/usr/bin/sandbox-exec"
	if info, err := os.Stat(sandboxExec); err != nil {
		return nil, fmt.Errorf("shell sandbox requires %s: %w", sandboxExec, err)
	} else if !info.Mode().IsRegular() || info.Mode().Perm()&0111 == 0 {
		return nil, fmt.Errorf("shell sandbox executable %s is not a regular executable file", sandboxExec)
	}
	return &darwinShellSandboxBackend{root: root, config: config, path: sandboxExec}, nil
}

func (b *darwinShellSandboxBackend) Command(ctx context.Context, cwd, scratchDir, executable string, args ...string) (*exec.Cmd, error) {
	sandbox := &ShellSandbox{
		workspaceRoot:      b.root,
		networkDisabled:    b.config.NetworkDisabled,
		allowGitMetadata:   b.config.AllowGitMetadata,
		allowGobotMetadata: b.config.AllowGobotMetadata,
	}
	profile, err := sandbox.profile(scratchDir)
	if err != nil {
		return nil, err
	}
	argv := []string{"-p", profile, executable}
	argv = append(argv, args...)
	var cmd *exec.Cmd
	if ctx != nil {
		cmd = exec.CommandContext(ctx, b.path, argv...)
	} else {
		cmd = exec.Command(b.path, argv...)
	}
	cmd.Dir = cwd
	return cmd, nil
}
