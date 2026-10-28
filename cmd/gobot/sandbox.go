package main

import (
	"fmt"

	"gobot/pkg/config"
	"gobot/pkg/tools"
)

func newShellSandbox(cfg config.ShellSandboxConfig, workspaceRoot string) (*tools.ShellSandbox, error) {
	return tools.NewShellSandbox(tools.ShellSandboxConfig{
		Enabled: cfg.Enabled, WorkspaceRoot: workspaceRoot,
		NetworkDisabled:  cfg.NetworkDisabled,
		AllowGitMetadata: cfg.AllowGitMetadata, AllowGobotMetadata: cfg.AllowGobotMetadata,
	})
}

func attachShellSandbox(jobs *tools.ShellJobTools, sandbox *tools.ShellSandbox) error {
	if sandbox == nil {
		return nil
	}
	if jobs != nil {
		jobs.SetSandbox(sandbox)
	}
	return nil
}

func formatShellSandboxStatus(cfg config.ShellSandboxConfig) string {
	if !cfg.Enabled {
		return "Shell subprocess sandbox: off"
	}
	network := "network allowed"
	if cfg.NetworkDisabled {
		network = "network disabled"
	}
	gitMetadata := "blocked"
	if cfg.AllowGitMetadata {
		gitMetadata = "allowed"
	}
	gobotMetadata := "blocked"
	if cfg.AllowGobotMetadata {
		gobotMetadata = "allowed"
	}
	return fmt.Sprintf("Shell subprocess sandbox: on (network %s; .git %s; .gobot %s)", network, gitMetadata, gobotMetadata)
}
