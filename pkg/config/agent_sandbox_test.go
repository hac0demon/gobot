package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestAgentSandboxDefaultsToAIJailWithoutForcedNetwork(t *testing.T) {
	cfg := DefaultAgentSandboxConfig()
	if !cfg.IsEnabled() || cfg.Command != DefaultAgentSandboxCommand {
		t.Fatalf("default agent sandbox: %+v", cfg)
	}
	if len(cfg.Args) != 2 || cfg.Args[0] != "--exec" || cfg.Args[1] != "--" {
		t.Fatalf("default agent sandbox args: %v", cfg.Args)
	}
	if hasOption(cfg.Args, "--network") {
		t.Fatal("default args must not force --network; a saved filtered policy conflicts with it")
	}
	if !(AgentSandboxConfig{}).IsEnabled() {
		t.Fatal("an absent enabled field must stay enabled")
	}
}

func TestAgentSandboxHarnessInference(t *testing.T) {
	tests := map[string]string{
		"codex": "codex", "codex-acp": "codex",
		"claude": "claude", "claude-agent-acp": "claude",
		"gemini-acp": "gemini", "devin": "devin", "unknown-adapter": "",
	}
	for path, want := range tests {
		if got := harnessForAgent(path); got != want {
			t.Fatalf("harnessForAgent(%q) = %q, want %q", path, got, want)
		}
	}
	if hosts := harnessHosts("codex"); len(hosts) != 2 || hosts[0] != "api.openai.com" {
		t.Fatalf("codex hosts: %v", hosts)
	}
}

func writeFakeExecutable(t *testing.T, dir, name, body string) string {
	t.Helper()
	path := filepath.Join(dir, name)
	if err := os.WriteFile(path, []byte(body), 0755); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestAgentSandboxWrapDeclaresHarnessMapsPathAndHosts(t *testing.T) {
	dir := t.TempDir()
	writeFakeExecutable(t, dir, "codex-acp", "#!/bin/bash\necho adapter\n")
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	cfg := DefaultAgentSandboxConfig()
	path, args, applied := cfg.WrapCommand("codex-acp", []string{"-p"})
	if !applied || filepath.Base(path) != "ai-jail" {
		t.Fatalf("wrapped launcher: %q applied=%t", path, applied)
	}
	joined := strings.Join(args, " ")
	for _, want := range []string{
		"--exec", "--harness codex", "--allow-host api.openai.com", "--allow-host chatgpt.com",
		"--map " + dir, "--no-mise", "--env PATH=" + dir, "-- codex-acp -p",
	} {
		if !strings.Contains(joined, want) {
			t.Fatalf("wrapped args missing %q: %s", want, joined)
		}
	}
	if hasOption(args, "--network") {
		t.Fatalf("--network must not be injected: %s", joined)
	}
}

func TestAgentSandboxMapsNodeInterpreterOnce(t *testing.T) {
	dir := t.TempDir()
	writeFakeExecutable(t, dir, "codex-acp", "#!/usr/bin/env node\n")
	writeFakeExecutable(t, dir, "node", "#!/bin/bash\n")
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	cfg := DefaultAgentSandboxConfig()
	_, args, applied := cfg.WrapCommand("codex-acp", nil)
	if !applied {
		t.Fatal("wrapper should apply")
	}
	joined := strings.Join(args, " ")
	if strings.Count(joined, "--map "+dir) != 1 {
		t.Fatalf("adapter and interpreter share a dir and must map once: %s", joined)
	}
	if strings.Count(joined, "--env PATH=") != 1 {
		t.Fatalf("PATH must be set once: %s", joined)
	}
}

func TestAgentSandboxRespectsExplicitOptions(t *testing.T) {
	dir := t.TempDir()
	writeFakeExecutable(t, dir, "codex-acp", "#!/bin/bash\n")
	t.Setenv("PATH", dir+":"+os.Getenv("PATH"))
	cfg := AgentSandboxConfig{
		Command: DefaultAgentSandboxCommand,
		Args:    []string{"--exec", "--network", "--harness", "custom", "--map", dir, "--env", "PATH=" + dir, "--"},
	}
	_, args, applied := cfg.WrapCommand("codex-acp", nil)
	if !applied {
		t.Fatal("wrapper should apply")
	}
	joined := strings.Join(args, " ")
	if strings.Contains(joined, "--allow-host") {
		t.Fatalf("--network must suppress filtered hosts: %s", joined)
	}
	if strings.Count(joined, "--harness") != 1 || strings.Contains(joined, "--harness codex") {
		t.Fatalf("explicit harness must win: %s", joined)
	}
	if strings.Count(joined, "--map "+dir) != 1 || strings.Count(joined, "--env PATH=") != 1 {
		t.Fatalf("explicit maps and PATH must not duplicate: %s", joined)
	}
}

func TestAgentSandboxWrapCommandOrderAndDisabledFallback(t *testing.T) {
	cfg := AgentSandboxConfig{Command: "/bin/echo", Args: []string{"--exec", "--"}}
	path, args, applied := cfg.WrapCommand("custom-agent", []string{"-p"})
	if !applied || path != "/bin/echo" {
		t.Fatalf("wrapped path: %q applied=%t", path, applied)
	}
	want := []string{"--exec", "--", "custom-agent", "-p"}
	if len(args) != len(want) {
		t.Fatalf("wrapped args: %v", args)
	}
	for i := range want {
		if args[i] != want[i] {
			t.Fatalf("wrapped args: %v", args)
		}
	}
	off := false
	disabled := AgentSandboxConfig{Enabled: &off}
	path, args, applied = disabled.WrapCommand("custom-agent", []string{"-p"})
	if applied || path != "custom-agent" || len(args) != 1 || args[0] != "-p" {
		t.Fatalf("disabled sandbox must not wrap: %q %v applied=%t", path, args, applied)
	}
}

func TestAgentSandboxFallsBackWhenLauncherMissing(t *testing.T) {
	cfg := AgentSandboxConfig{Command: "gobot-agent-sandbox-does-not-exist"}
	path, args, applied := cfg.WrapCommand("custom-agent", nil)
	if applied || path != "custom-agent" || len(args) != 0 {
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
