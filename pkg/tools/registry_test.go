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

func TestRegisterReplacesSameNamedToolAndDefinition(t *testing.T) {
	r := NewRegistry()
	r.Register(registryFixtureTool{name: "same", description: "first", result: "first result"})
	r.Register(registryFixtureTool{name: "same", description: "replacement", result: "replacement result"})
	defs := r.GetDefinitions()
	if len(defs) != 1 {
		t.Fatalf("got %d definitions, want one", len(defs))
	}
	if defs[0].Function.Description != "replacement" {
		t.Fatalf("definition was not replaced: %+v", defs[0])
	}
	result, err := r.Execute(context.Background(), "same", nil)
	if err != nil {
		t.Fatal(err)
	}
	if result != "replacement result" {
		t.Fatalf("result=%q", result)
	}
}
