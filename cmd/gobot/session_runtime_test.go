package main

import (
	"os"
	"path/filepath"
	"testing"

	"gobot/pkg/tools"
)

func TestUnregisterToolsRemovesRuntimeRegistrations(t *testing.T) {
	workspace := t.TempDir()
	sessionDir := filepath.Join(workspace, ".gobot", "sessions", "parent")
	if err := os.MkdirAll(sessionDir, 0700); err != nil {
		t.Fatal(err)
	}
	runtime, err := newCLISessionRuntime(workspace, "parent", sessionDir, 32768)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = runtime.jobs.Close() })
	registry := tools.NewRegistry()
	runtime.registerTools(registry)
	if registry.Get("apply_patch") == nil {
		t.Fatal("apply_patch was not registered")
	}
	jobNames := make([]string, 0, len(runtime.jobs.Definitions()))
	for _, def := range runtime.jobs.Definitions() {
		jobNames = append(jobNames, def.Function.Name)
		if registry.Get(def.Function.Name) == nil {
			t.Fatalf("shell job tool %q was not registered", def.Function.Name)
		}
	}
	runtime.unregisterTools(registry)
	if registry.Get("apply_patch") != nil {
		t.Fatal("apply_patch remained registered after unregisterTools")
	}
	for _, name := range jobNames {
		if registry.Get(name) != nil {
			t.Fatalf("shell job tool %q remained registered after unregisterTools", name)
		}
	}
}

func TestSwitchToForkMatchesInitialBudgetAndReplacesRuntime(t *testing.T) {
	workspace := t.TempDir()
	const budget = 32768
	parentDir := filepath.Join(workspace, ".gobot", "sessions", "parent")
	if err := os.MkdirAll(parentDir, 0700); err != nil {
		t.Fatal(err)
	}
	runtime, err := newCLISessionRuntime(workspace, "parent", parentDir, budget)
	if err != nil {
		t.Fatal(err)
	}
	parentJobs := runtime.jobs
	registry := tools.NewRegistry()
	runtime.registerTools(registry)

	forkDir := filepath.Join(workspace, ".gobot", "sessions", "fork")
	if err := os.MkdirAll(forkDir, 0700); err != nil {
		t.Fatal(err)
	}
	fork := SessionFork{ID: "fork", Dir: forkDir, ParentID: "parent"}
	if err := runtime.switchToFork(workspace, fork, registry, nil, os.Stdout); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = runtime.jobs.Close() })

	if runtime.contextBudget != budget {
		t.Fatalf("fork budget=%d, want the initial %d", runtime.contextBudget, budget)
	}
	if runtime.contexts.AttachmentBudget != budget {
		t.Fatalf("fork context attachment budget=%d, want the initial %d", runtime.contexts.AttachmentBudget, budget)
	}
	if runtime.sessionID != "fork" {
		t.Fatalf("runtime session id=%s, want fork", runtime.sessionID)
	}
	if runtime.jobs == parentJobs {
		t.Fatal("fork reused the parent's shell jobs instead of a fresh instance")
	}
	if registry.Get("apply_patch") == nil {
		t.Fatal("fork did not re-register apply_patch")
	}
	for _, def := range runtime.jobs.Definitions() {
		if registry.Get(def.Function.Name) == nil {
			t.Fatalf("fork did not re-register shell job tool %q", def.Function.Name)
		}
	}
}
