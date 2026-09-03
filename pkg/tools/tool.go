package tools

import (
	"context"
	"encoding/json"
)

// FunctionDef represents the OpenAI-compatible function metadata schema.
type FunctionDef struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	Parameters  any    `json:"parameters"`
}

// ToolDefinition wraps the function definition for API calls.
type ToolDefinition struct {
	Type     string      `json:"type"`
	Function FunctionDef `json:"function"`
}

// Tool is the unified interface for all Botinok capabilities.
type Tool interface {
	Name() string
	Definition() ToolDefinition
	Execute(ctx context.Context, rawArgs json.RawMessage) (string, error)
	IsDangerous() bool
}

// MultiTool interface allows one struct to register multiple LLM tool definitions
type MultiTool interface {
	Definitions() []ToolDefinition
	IsDangerous(toolName string) bool
	ExecuteTool(ctx context.Context, toolName string, rawArgs json.RawMessage) (string, error)
}

type ToolEntry struct {
	Definition  ToolDefinition
	IsDangerous bool
	Execute     func(ctx context.Context, name string, rawArgs json.RawMessage) (string, error)
}
