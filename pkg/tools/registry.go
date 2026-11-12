package tools

import (
	"context"
	"encoding/json"
	"fmt"
)

type Registry struct {
	entries     map[string]ToolEntry
	definitions []ToolDefinition
	// registerErr records the first duplicate-name attempt so a collision is
	// detectable instead of silently overwriting the earlier definition.
	registerErr error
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
	if _, exists := r.entries[name]; exists {
		// Reject the duplicate: keep the first registration and surface the
		// collision so this class of bug cannot return silently. A legitimate
		// runtime swap must Unregister first, which clears the entry.
		if r.registerErr == nil {
			r.registerErr = fmt.Errorf("duplicate tool name %q rejected on re-registration", name)
		}
		return
	}
	r.entries[name] = entry
	for i := range r.definitions {
		if r.definitions[i].Function.Name == name {
			r.definitions[i] = entry.Definition
			return
		}
	}
	r.definitions = append(r.definitions, entry.Definition)
}

// RegistrationErr reports the first duplicate-name collision recorded during
// registration, or nil when every registered set of names was unique.
func (r *Registry) RegistrationErr() error {
	return r.registerErr
}

// Unregister removes a tool registration by name so a stale or closed
// registration cannot be invoked or advertised. It is a no-op when the name is
// absent, which keeps it safe to call during a runtime switch.
func (r *Registry) Unregister(name string) {
	if _, ok := r.entries[name]; !ok {
		return
	}
	delete(r.entries, name)
	for i := range r.definitions {
		if r.definitions[i].Function.Name == name {
			r.definitions = append(r.definitions[:i], r.definitions[i+1:]...)
			break
		}
	}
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
