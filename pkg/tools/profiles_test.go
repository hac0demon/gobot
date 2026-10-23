package tools

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestToolProfileStateAndDiscoveryPersistSessionSelection(t *testing.T) {
	sessionDir := t.TempDir()
	registry := NewRegistry()
	registry.Register(registryFixtureTool{name: "read_local_file", description: "read a file"})
	registry.Register(registryFixtureTool{name: "optional_search", description: "optional search"})
	state, err := NewToolProfileState(ToolProfileCompact, sessionDir)
	if err != nil {
		t.Fatal(err)
	}
	registry.Register(NewDiscoverToolsTool(registry, state))
	discovery := NewDiscoverToolsTool(registry, state)
	listed, err := discovery.Execute(context.Background(), json.RawMessage(`{"action":"list"}`))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(listed, `"schema"`) || !strings.Contains(listed, `"name":"read_local_file"`) || !strings.Contains(listed, `"enabled":true`) {
		t.Fatalf("tool discovery omitted schemas or current enabled state: %s", listed)
	}
	if _, err := discovery.Execute(context.Background(), json.RawMessage(`{"action":"enable","names":["optional_search"]}`)); err != nil {
		t.Fatal(err)
	}
	definitions, err := state.Definitions(registry)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, definition := range definitions {
		if definition.Function.Name == "optional_search" {
			found = true
		}
	}
	if !found {
		t.Fatal("enabled tool schema was not added for the next request")
	}

	reloaded, err := NewToolProfileState(ToolProfileFull, sessionDir)
	if err != nil {
		t.Fatal(err)
	}
	if reloaded.Profile() != ToolProfileCompact {
		t.Fatalf("saved profile=%q", reloaded.Profile())
	}
	if names := reloaded.EnabledNames(); len(names) != 1 || names[0] != "optional_search" {
		t.Fatalf("saved enabled tools=%v", names)
	}
	if err := reloaded.SetProfile(ToolProfileFull); err != nil {
		t.Fatal(err)
	}
	if reloaded.Profile() != ToolProfileFull {
		t.Fatal("SetProfile did not update current session state")
	}
}

func TestToolProfileStateEnableDoesNotMutateWhenPersistenceFails(t *testing.T) {
	root := t.TempDir()
	blocked := filepath.Join(root, "not-a-directory")
	if err := os.WriteFile(blocked, []byte("x"), 0600); err != nil {
		t.Fatal(err)
	}
	state, err := NewToolProfileState(ToolProfileCompact, "")
	if err != nil {
		t.Fatal(err)
	}
	state.sessionDir = blocked
	registry := NewRegistry()
	registry.Register(registryFixtureTool{name: "optional_search"})
	if err := state.Enable(registry, []string{"optional_search"}); err == nil {
		t.Fatal("expected persistence failure")
	}
	if len(state.EnabledNames()) != 0 {
		t.Fatalf("failed persistence changed in-memory selection: %v", state.EnabledNames())
	}
}
