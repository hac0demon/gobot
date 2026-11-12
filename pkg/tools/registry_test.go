package tools

import (
	"context"
	"encoding/json"
	"testing"
)

type registryFixtureTool struct{ name, description, result string }

func (t registryFixtureTool) Name() string { return t.name }
func (t registryFixtureTool) Definition() ToolDefinition {
	return ToolDefinition{Type: "function", Function: FunctionDef{Name: t.name, Description: t.description}}
}
func (t registryFixtureTool) Execute(context.Context, json.RawMessage) (string, error) {
	return t.result, nil
}
func (registryFixtureTool) IsDangerous() bool { return false }

func TestRegisterRejectsDuplicateNameInsteadOfOverwriting(t *testing.T) {
	r := NewRegistry()
	r.Register(registryFixtureTool{name: "same", description: "first", result: "first result"})
	r.Register(registryFixtureTool{name: "same", description: "replacement", result: "replacement result"})
	if err := r.RegistrationErr(); err == nil {
		t.Fatal("duplicate registration was accepted silently")
	}
	defs := r.GetDefinitions()
	if len(defs) != 1 {
		t.Fatalf("got %d definitions, want one", len(defs))
	}
	if defs[0].Function.Description != "first" {
		t.Fatalf("duplicate overwrote the first definition: %+v", defs[0])
	}
	result, err := r.Execute(context.Background(), "same", nil)
	if err != nil {
		t.Fatal(err)
	}
	if result != "first result" {
		t.Fatalf("duplicate replaced the first result: %q", result)
	}
}

func TestUnregisterAllowsReRegistrationWithoutCollision(t *testing.T) {
	r := NewRegistry()
	r.Register(registryFixtureTool{name: "swap", description: "first", result: "first result"})
	r.Unregister("swap")
	r.Register(registryFixtureTool{name: "swap", description: "second", result: "second result"})
	if err := r.RegistrationErr(); err != nil {
		t.Fatalf("re-registration after Unregister reported a collision: %v", err)
	}
	result, err := r.Execute(context.Background(), "swap", nil)
	if err != nil {
		t.Fatal(err)
	}
	if result != "second result" {
		t.Fatalf("result=%q", result)
	}
}
