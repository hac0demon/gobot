package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

type profileFixtureTool struct{ name string }

func (t profileFixtureTool) Name() string                                             { return t.name }
func (t profileFixtureTool) IsDangerous() bool                                        { return false }
func (t profileFixtureTool) Execute(context.Context, json.RawMessage) (string, error) { return "", nil }
func (t profileFixtureTool) Definition() tools.ToolDefinition {
	return tools.ToolDefinition{Type: "function", Function: tools.FunctionDef{
		Name: t.name, Description: "fixture tool schema",
		Parameters: map[string]any{"type": "object", "properties": map[string]any{
			"path":  map[string]any{"type": "string", "description": "workspace path"},
			"query": map[string]any{"type": "string", "description": "search string"},
		}},
	}}
}

func TestRecommendedProfilesKeepStableCompactSchemasAndQwenFull(t *testing.T) {
	registry := tools.NewRegistry()
	core := []string{"read_local_file", "read_files_batch", "find_files", "search_grep", "run_terminal_command", "write_file", "batch_write_files", "apply_patch", "ask_user", "report_task_status", "read_tool_artifact", "search_tool_artifact"}
	for _, name := range core {
		registry.Register(profileFixtureTool{name: name})
	}
	for i := 0; i < 18; i++ {
		registry.Register(profileFixtureTool{name: fmt.Sprintf("optional_tool_%02d", i)})
	}

	full, err := registry.GetDefinitionsForProfile(tools.ToolProfileFull, nil)
	if err != nil {
		t.Fatal(err)
	}
	fullTokens := types.EstimateMessageTokens(nil, full)
	for _, modelID := range []string{"broadcom/gemma-4-26b-a4b", "mlx-community/mellum-4b"} {
		profile := RecommendedToolProfileForModel(modelID)
		if profile != tools.ToolProfileCompact {
			t.Fatalf("%s recommended %q", modelID, profile)
		}
		first, err := registry.GetDefinitionsForProfile(profile, nil)
		if err != nil {
			t.Fatal(err)
		}
		second, err := registry.GetDefinitionsForProfile(profile, nil)
		if err != nil {
			t.Fatal(err)
		}
		if !reflect.DeepEqual(first, second) {
			t.Fatalf("%s compact schema order changed between turns", modelID)
		}
		if tokens := types.EstimateMessageTokens(nil, first); tokens >= fullTokens {
			t.Fatalf("%s compact schema cost %d did not reduce full cost %d", modelID, tokens, fullTokens)
		}
		if len(first) != len(core) {
			t.Fatalf("%s compact schema count=%d, want %d core/control/artifact tools", modelID, len(first), len(core))
		}

		canonical := []types.Message{
			{Role: "assistant", ToolCalls: []types.ToolCall{{ID: "call-1", Type: "function", Function: types.ToolCallFunction{Name: "read_local_file", Arguments: `{"path":"a.go"}`}}}},
			{Role: "tool", Name: "read_local_file", ToolCallID: "call-1", Content: "source"},
		}
		prepared := GetToolAdapter(modelID).PrepareMessagesForRequest(canonical)
		if !reflect.DeepEqual(prepared, canonical) {
			t.Fatalf("%s adapter changed canonical tool history: %#v", modelID, prepared)
		}
	}
	if recommended := RecommendedToolProfileForModel("qwen3.8-local"); recommended != tools.ToolProfileFull {
		t.Fatalf("Qwen recommendation changed to %q", recommended)
	}
	qwen, err := registry.GetDefinitionsForProfile(RecommendedToolProfileForModel("qwen3.8-local"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(qwen, full) {
		t.Fatal("Qwen full profile changed registered schema order")
	}
	if _, err := registry.GetDefinitionsForProfile(tools.ToolProfileCompact, []string{"optional_tool_00"}); err != nil {
		t.Fatal(err)
	}
	if _, err := registry.GetDefinitionsForProfile(tools.ToolProfileCompact, []string{"missing_tool"}); err == nil {
		t.Fatal("unknown optional tool was accepted")
	}
}

func TestRealToolSchemasCompactProfileCostAndCanonicalHistory(t *testing.T) {
	workspace := t.TempDir()
	session := filepath.Join(workspace, ".gobot", "sessions", "test")
	registry := tools.NewRegistry()
	tools.RegisterDefaultTools(registry)
	registry.Register(&tools.GitStatusTool{})
	registry.Register(&tools.GitDiffTool{})
	registry.Register(tools.NewApplyPatchTool(workspace))
	registry.Register(&tools.AskUserTool{})
	registry.Register(&tools.ReportBlockedTool{})
	artifactDir := filepath.Join(session, "artifacts")
	if err := os.MkdirAll(artifactDir, 0700); err != nil {
		t.Fatal(err)
	}
	registry.Register(tools.NewReadToolArtifactTool(artifactDir))
	registry.Register(tools.NewSearchToolArtifactTool(artifactDir))
	state, err := tools.NewToolProfileState(tools.ToolProfileCompact, session)
	if err != nil {
		t.Fatal(err)
	}
	jobs, err := tools.NewShellJobTools(session, workspace)
	if err != nil {
		t.Fatal(err)
	}
	defer jobs.Close()
	registry.RegisterMulti(jobs)
	registry.Register(tools.NewDiscoverToolsTool(registry, state))

	full, err := registry.GetDefinitionsForProfile(tools.ToolProfileFull, nil)
	if err != nil {
		t.Fatal(err)
	}
	compact, err := state.Definitions(registry)
	if err != nil {
		t.Fatal(err)
	}
	fullJSON, err := json.Marshal(full)
	if err != nil {
		t.Fatal(err)
	}
	compactJSON, err := json.Marshal(compact)
	if err != nil {
		t.Fatal(err)
	}
	fullTokens := types.EstimateMessageTokens(nil, full)
	compactTokens := types.EstimateMessageTokens(nil, compact)
	t.Logf("default real tool schemas: full=%d definitions/%d bytes/~%d tokens compact=%d definitions/%d bytes/~%d tokens; reduction %.1f%%", len(full), len(fullJSON), fullTokens, len(compact), len(compactJSON), compactTokens, 100*float64(fullTokens-compactTokens)/float64(fullTokens))
	if compactTokens >= fullTokens {
		t.Fatalf("compact profile did not reduce schema tokens: compact=%d full=%d", compactTokens, fullTokens)
	}
	for _, name := range []string{"discover_tools", "shell_job_start", "shell_job_poll", "shell_job_read", "shell_job_write", "shell_job_stop", "shell_job_list", "apply_patch", "ask_user", "report_task_status", "read_tool_artifact", "search_tool_artifact"} {
		found := false
		for _, definition := range compact {
			if definition.Function.Name == name {
				found = true
				break
			}
		}
		if !found {
			t.Errorf("compact profile omitted required control/tool schema %q", name)
		}
	}
	for _, modelID := range []string{"broadcom/gemma-4-26b-a4b", "mlx-community/mellum-2.1"} {
		if recommended := RecommendedToolProfileForModel(modelID); recommended != tools.ToolProfileCompact {
			t.Errorf("%s recommended %q", modelID, recommended)
		}
		canonical := []types.Message{
			{Role: "assistant", ReasoningContent: "separate reasoning", ToolCalls: []types.ToolCall{{ID: "c1", Type: "function", Function: types.ToolCallFunction{Name: "read_local_file", Arguments: `{"filepath":"main.go"}`}}}},
			{Role: "tool", Name: "read_local_file", ToolCallID: "c1", Content: "package main"},
		}
		prepared := GetToolAdapter(modelID).PrepareMessagesForRequest(canonical)
		if !reflect.DeepEqual(prepared, canonical) {
			t.Errorf("%s changed canonical tool history: %#v", modelID, prepared)
		}
	}
	qwenFull, err := registry.GetDefinitionsForProfile(RecommendedToolProfileForModel("qwen3.8-local"), nil)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(qwenFull, full) {
		t.Fatal("Qwen recommended schemas differ from unchanged full registry")
	}
}
