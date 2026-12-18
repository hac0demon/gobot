package config

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"strings"
)

// Agent sandbox settings wrap delegated external coding agents (ACP adapters
// such as claude-agent-acp) in an OS sandbox. Gobot's own tools are unaffected;
// this is only the command Gobot launches for an external agent.
const (
	AgentSandboxEnv        = "GOBOT_AGENT_SANDBOX"
	AgentSandboxCommandEnv = "GOBOT_AGENT_SANDBOX_COMMAND"
	AgentSandboxArgsEnv    = "GOBOT_AGENT_SANDBOX_ARGS"
)

// DefaultAgentSandboxCommand is https://aijail.io/ (ai-jail): bubblewrap,
// Landlock, and seccomp on Linux, sandbox-exec on macOS.
const DefaultAgentSandboxCommand = "ai-jail"

// AgentSandboxConfig keeps agent execution sandboxed by default. --exec avoids a
// nested PTY/status bar; --network keeps the delegated agent's model API reachable
// under ai-jail's default-off network posture; -- terminates ai-jail options so an
// agent flag such as -p is never parsed by ai-jail itself.
type AgentSandboxConfig struct {
	Enabled *bool    `json:"enabled,omitempty"`
	Command string   `json:"command,omitempty"`
	Args    []string `json:"args,omitempty"`
}

func DefaultAgentSandboxConfig() AgentSandboxConfig {
	return AgentSandboxConfig{
		Command: DefaultAgentSandboxCommand,
		Args:    []string{"--exec", "--network", "--"},
	}
}

// IsEnabled treats an absent enabled field as on, so an older models.json keeps
// the default sandbox instead of silently disabling it.
func (c AgentSandboxConfig) IsEnabled() bool {
	return c.Enabled == nil || *c.Enabled
}

func (c AgentSandboxConfig) command() string {
	if strings.TrimSpace(c.Command) == "" {
		return DefaultAgentSandboxCommand
	}
	return strings.TrimSpace(c.Command)
}

// WrapCommand prefixes path/args with the sandbox launcher. It falls back to the
// unwrapped command when the launcher is not on PATH, so a missing ai-jail cannot
// break delegation; the boolean reports whether the wrapper was applied.
func (c AgentSandboxConfig) WrapCommand(path string, args []string) (string, []string, bool) {
	path = strings.TrimSpace(path)
	if !c.IsEnabled() || path == "" {
		return path, append([]string(nil), args...), false
	}
	command := c.command()
	if _, err := exec.LookPath(command); err != nil {
		return path, append([]string(nil), args...), false
	}
	wrapped := append([]string{command}, c.Args...)
	wrapped = append(wrapped, path)
	wrapped = append(wrapped, args...)
	return wrapped[0], wrapped[1:], true
}

// Describe renders the configured launcher for startup and status output without
// claiming it is active: availability is reported separately by WrapCommand.
func (c AgentSandboxConfig) Describe() string {
	if !c.IsEnabled() {
		return "agent sandbox: off"
	}
	command := c.command()
	if _, err := exec.LookPath(command); err != nil {
		return fmt.Sprintf("agent sandbox: on (%s not found; delegated agents run unwrapped)", command)
	}
	return fmt.Sprintf("agent sandbox: on (%s)", command)
}

// resolveAgentSandbox applies environment overrides and validates them. Only
// explicit 0/1 values switch Enabled so a typo cannot silently disable the
// requested sandbox.
func resolveAgentSandbox(cfg *AgentSandboxConfig) error {
	if cfg == nil {
		return nil
	}
	if cfg.Command == "" && len(cfg.Args) == 0 && cfg.Enabled == nil {
		*cfg = DefaultAgentSandboxConfig()
	}
	if cfg.Command == "" {
		cfg.Command = DefaultAgentSandboxCommand
	}
	if value, ok := os.LookupEnv(AgentSandboxEnv); ok {
		switch strings.TrimSpace(value) {
		case "1":
			enabled := true
			cfg.Enabled = &enabled
		case "0":
			enabled := false
			cfg.Enabled = &enabled
		case "":
			return fmt.Errorf("%s must be 0 or 1", AgentSandboxEnv)
		default:
			return fmt.Errorf("%s must be 0 or 1, got %q", AgentSandboxEnv, value)
		}
	}
	if command := strings.TrimSpace(os.Getenv(AgentSandboxCommandEnv)); command != "" {
		cfg.Command = command
	}
	if raw := strings.TrimSpace(os.Getenv(AgentSandboxArgsEnv)); raw != "" {
		var args []string
		if err := json.Unmarshal([]byte(raw), &args); err != nil {
			return fmt.Errorf("%s must be a JSON string array: %w", AgentSandboxArgsEnv, err)
		}
		cfg.Args = args
	}
	return nil
}
