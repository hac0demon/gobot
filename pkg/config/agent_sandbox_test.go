package config

import (
	"testing"
)

func TestAgentSandboxDefaultsToAIJail(t *testing.T) {
	cfg := DefaultAgentSandboxConfig()
	if !cfg.IsEnabled() || cfg.Command != DefaultAgentSandboxCommand {
		t.Fatalf("default agent sandbox: %+v", cfg)
	}
	if len(cfg.Args) < 2 || cfg.Args[0] != "--exec" || cfg.Args[1] != "--network" {
		t.Fatalf("default agent sandbox args: %v", cfg.Args)
	}
	if !(AgentSandboxConfig{}).IsEnabled() {
		t.Fatal("an absent enabled field must stay enabled")
	}
}

func TestAgentSandboxWrapCommandOrder(t *testing.T) {
	cfg := AgentSandboxConfig{Command: "/bin/echo", Args: []string{"--exec", "--"}}
	path, args, applied := cfg.WrapCommand("claude-agent-acp", []string{"-p"})
	if !applied || path != "/bin/echo" {
		t.Fatalf("wrapped path: %q applied=%t", path, applied)
	}
	want := []string{"--exec", "--", "claude-agent-acp", "-p"}
	if len(args) != len(want) {
		t.Fatalf("wrapped args: %v", args)
	}
	for i := range want {
		if args[i] != want[i] {
			t.Fatalf("wrapped args: %v", args)
		}
	}
	disabled := AgentSandboxConfig{}
	off := false
	disabled.Enabled = &off
	path, args, applied = disabled.WrapCommand("claude-agent-acp", []string{"-p"})
	if applied || path != "claude-agent-acp" || len(args) != 1 || args[0] != "-p" {
		t.Fatalf("disabled sandbox must not wrap: %q %v applied=%t", path, args, applied)
	}
}

func TestAgentSandboxFallsBackWhenLauncherMissing(t *testing.T) {
	cfg := AgentSandboxConfig{Command: "gobot-agent-sandbox-does-not-exist"}
	path, args, applied := cfg.WrapCommand("claude-agent-acp", nil)
	if applied || path != "claude-agent-acp" || len(args) != 0 {
		t.Fatalf("missing launcher fallback: %q %v applied=%t", path, args, applied)
	}
}

func TestResolveAgentSandboxEnvOverrides(t *testing.T) {
	cfg := DefaultAgentSandboxConfig()
	t.Setenv(AgentSandboxEnv, "0")
	if err := resolveAgentSandbox(&cfg); err != nil || cfg.IsEnabled() {
		t.Fatalf("GOBOT_AGENT_SANDBOX=0 must disable: %v %+v", err, cfg)
	}
	t.Setenv(AgentSandboxEnv, "yes")
	if err := resolveAgentSandbox(&cfg); err == nil {
		t.Fatal("invalid GOBOT_AGENT_SANDBOX must fail")
	}
	t.Setenv(AgentSandboxEnv, "1")
	t.Setenv(AgentSandboxCommandEnv, "my-sandbox")
	t.Setenv(AgentSandboxArgsEnv, `["--quiet","--"]`)
	if err := resolveAgentSandbox(&cfg); err != nil {
		t.Fatalf("resolveAgentSandbox: %v", err)
	}
	if cfg.Command != "my-sandbox" || len(cfg.Args) != 2 || cfg.Args[0] != "--quiet" {
		t.Fatalf("env overrides: %+v", cfg)
	}
	t.Setenv(AgentSandboxArgsEnv, "not-json")
	if err := resolveAgentSandbox(&cfg); err == nil {
		t.Fatal("invalid args JSON must fail")
	}
}
