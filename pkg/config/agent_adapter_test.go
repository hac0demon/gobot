package config

import (
	"os"
	"path/filepath"
	"testing"
)

func fakeAdapter(t *testing.T, dir, name string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte("#!/bin/bash\n"), 0755); err != nil {
		t.Fatal(err)
	}
}

func TestResolveAgentAdapterExplicitAndMissing(t *testing.T) {
	t.Setenv("PATH", os.Getenv("PATH"))
	t.Setenv(AgentAdapterEnv, "/bin/echo")
	if got, err := (&ModelsConfig{}).ResolveAgentAdapter(); err != nil || got != "/bin/echo" {
		t.Fatalf("explicit adapter: %q %v", got, err)
	}
	t.Setenv(AgentAdapterEnv, "gobot-missing-adapter")
	if _, err := (&ModelsConfig{}).ResolveAgentAdapter(); err == nil {
		t.Fatal("missing explicit adapter must fail, not fall back")
	}
	t.Setenv(AgentAdapterEnv, "")
	cfg := ModelsConfig{AgentAdapter: "/bin/echo"}
	if got, err := cfg.ResolveAgentAdapter(); err != nil || got != "/bin/echo" {
		t.Fatalf("persisted adapter: %q %v", got, err)
	}
}

func TestResolveAgentAdapterPrefersInstalledCandidate(t *testing.T) {
	dir := t.TempDir()
	fakeAdapter(t, dir, "codex-acp")
	t.Setenv("PATH", dir)
	t.Setenv(AgentAdapterEnv, "")
	if got, err := (&ModelsConfig{}).ResolveAgentAdapter(); err != nil || got != "codex-acp" {
		t.Fatalf("fallback adapter: %q %v", got, err)
	}
	os.Remove(filepath.Join(dir, "codex-acp"))
	if _, err := (&ModelsConfig{}).ResolveAgentAdapter(); err == nil {
		t.Fatal("no installed adapter must fail")
	}
}
