package tools

import (
	"context"
	"encoding/json"
	"fmt"
)

type Registry struct {
	entries     map[string]ToolEntry
	definitions []ToolDefinition
}

func NewRegistry() *Registry {
	return &Registry{
		entries: make(map[string]ToolEntry),
	}
}

// Register adds a standard single-definition tool
func (r *Registry) Register(t Tool) {
	def := t.Definition()
	name := def.Function.Name
	if name == "" {
		name = t.Name()
	}

	entry := ToolEntry{
		Definition:  def,
		IsDangerous: t.IsDangerous(),
		Execute: func(ctx context.Context, _ string, rawArgs json.RawMessage) (string, error) {
			return t.Execute(ctx, rawArgs)
		},
	}

	r.registerEntry(name, entry)
}

// RegisterMulti registers all definitions exported by a MultiTool implementation
func (r *Registry) RegisterMulti(mt MultiTool) {
	for _, def := range mt.Definitions() {
		name := def.Function.Name
		entry := ToolEntry{
			Definition:  def,
			IsDangerous: mt.IsDangerous(name),
			Execute: func(ctx context.Context, toolName string, rawArgs json.RawMessage) (string, error) {
				return mt.ExecuteTool(ctx, toolName, rawArgs)
			},
		}

		r.registerEntry(name, entry)
	}
}

func (r *Registry) registerEntry(name string, entry ToolEntry) {
	entry.Definition.Function.Name = name
	r.entries[name] = entry
	for i := range r.definitions {
		if r.definitions[i].Function.Name == name {
			r.definitions[i] = entry.Definition
			return
		}
	}
	r.definitions = append(r.definitions, entry.Definition)
}

func (r *Registry) Get(name string) *ToolEntry {
	if entry, ok := r.entries[name]; ok {
		return &entry
	}
	return nil
}

func (r *Registry) GetDefinitions() []ToolDefinition {
	return r.definitions
}

func (r *Registry) Execute(ctx context.Context, name string, rawArgs json.RawMessage) (string, error) {
	t := r.Get(name)
	if t == nil {
		return "", fmt.Errorf("tool '%s' is not registered", name)
	}
	// Pass 'name' as the second argument to match func(ctx, name, rawArgs)
	return t.Execute(ctx, name, rawArgs)
}
