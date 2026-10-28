package config

import (
	"fmt"
	"os"
	"strings"
)

// ShellSandboxConfig controls optional containment for subprocesses launched by
// Gobot's shell command tools. It does not configure native Gobot tools.
type ShellSandboxConfig struct {
	Enabled            bool `json:"enabled"`
	NetworkDisabled    bool `json:"network_disabled"`
	AllowGitMetadata   bool `json:"allow_git_metadata"`
	AllowGobotMetadata bool `json:"allow_gobot_metadata"`
}

// ResolveShellSandboxConfig combines the explicit CLI switch with the
// GOBOT_SANDBOX environment switch. The environment variable accepts only
// "1" or "0" so a typo cannot silently disable a requested sandbox.
func ResolveShellSandboxConfig(flagEnabled, flagNetworkDisabled bool) (ShellSandboxConfig, error) {
	cfg := ShellSandboxConfig{Enabled: flagEnabled || flagNetworkDisabled, NetworkDisabled: flagNetworkDisabled}
	value, ok := os.LookupEnv("GOBOT_SANDBOX")
	if ok {
		switch strings.TrimSpace(value) {
		case "1":
			cfg.Enabled = true
		case "0":
			// An explicit CLI flag remains an opt-in even when the environment is 0.
		case "":
			return ShellSandboxConfig{}, fmt.Errorf("GOBOT_SANDBOX must be 0 or 1")
		default:
			return ShellSandboxConfig{}, fmt.Errorf("GOBOT_SANDBOX must be 0 or 1, got %q", value)
		}
	}
	cfg.NetworkDisabled = flagNetworkDisabled
	value, ok = os.LookupEnv("GOBOT_SANDBOX_NO_NETWORK")
	if ok {
		switch strings.TrimSpace(value) {
		case "1":
			cfg.NetworkDisabled = true
			cfg.Enabled = true
		case "0":
			// The explicit CLI option remains authoritative when it is set.
		case "":
			return ShellSandboxConfig{}, fmt.Errorf("GOBOT_SANDBOX_NO_NETWORK must be 0 or 1")
		default:
			return ShellSandboxConfig{}, fmt.Errorf("GOBOT_SANDBOX_NO_NETWORK must be 0 or 1, got %q", value)
		}
	}
	return cfg, nil
}
