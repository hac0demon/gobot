package main

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"gobot/pkg/agent"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func TestForkSessionCopiesDurableStateAndArtifacts(t *testing.T) {
	root := t.TempDir()
	parent := filepath.Join(root, "sessions", "parent-one")
	if err := os.MkdirAll(filepath.Join(parent, "artifacts"), 0700); err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, filepath.Join(parent, "system_prompt.md"), "session prompt")
	writeTestFile(t, filepath.Join(parent, "context_pins.json"), `[{"path":"pkg/a.go"}]`)
	writeTestFile(t, filepath.Join(parent, "tool_profile.json"), `{"profile":"compact","enabled_tools":["read_file"]}`)
	writeTestFile(t, filepath.Join(parent, "input_history.json"), `{"must":"not copy"}`)
	artifactText := "immutable tool output"
	writeTestFile(t, filepath.Join(parent, "artifacts", "read_file-call-abc.txt"), artifactText)
	taskData, err := json.Marshal(agent.TaskState{
		Version: 1, SessionID: "parent-one", Goal: "finish task", Status: agent.TaskRunning,
		Steps: []agent.TaskStepState{{Description: "done", Status: agent.TaskCompleted}, {Description: "active", Status: agent.TaskRunning}},
	})
	if err != nil {
		t.Fatal(err)
	}
	writeTestFile(t, filepath.Join(parent, "task_state.json"), string(taskData))
	messages := []types.Message{
		{Role: "system", Content: "system", ReasoningContent: "private reasoning"},
		{Role: "user", Content: "inspect artifact"},
		{Role: "assistant", Content: "", ToolCalls: []types.ToolCall{{ID: "call-1", Type: "function", Function: types.ToolCallFunction{Name: "read_file", Arguments: `{"path":"x"}`}}}},
		{Role: "tool", ToolCallID: "call-1", Name: "read_file", Content: "[artifact id=read_file-call-abc]"},
		{Role: "assistant", Content: "done", ReasoningContent: "because", ToolCalls: []types.ToolCall{}},
	}
	original := deepCopyMessages(t, messages)

	fork, err := forkSession(context.Background(), filepath.Join(root, "sessions"), parent, "Try new approach", messages)
	if err != nil {
		t.Fatal(err)
	}
	if fork.ParentID != "parent-one" || fork.Label != "Try new approach" || fork.ID == fork.ParentID {
		t.Fatalf("unexpected fork metadata: %+v", fork)
	}
	metadataBytes, err := os.ReadFile(filepath.Join(fork.Dir, "fork.json"))
	if err != nil {
		t.Fatal(err)
	}
	var metadata struct {
		Version  int    `json:"version"`
		ID       string `json:"id"`
		ParentID string `json:"parent_id"`
	}
	if err := json.Unmarshal(metadataBytes, &metadata); err != nil {
		t.Fatal(err)
	}
	if metadata.Version != 1 || metadata.ID != fork.ID || metadata.ParentID != fork.ParentID {
		t.Fatalf("unexpected versioned fork metadata: %+v", metadata)
	}
	if !strings.HasPrefix(filepath.Base(fork.Dir), "fork-try-new-approach-") {
		t.Fatalf("unexpected fork directory name: %s", fork.Dir)
	}
	gotHistory, err := os.ReadFile(filepath.Join(fork.Dir, "history.json"))
	if err != nil {
		t.Fatal(err)
	}
	var copied []types.Message
	if err := json.Unmarshal(gotHistory, &copied); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(copied, original) {
		t.Fatalf("history changed during fork\n got: %#v\nwant: %#v", copied, original)
	}
	copied[2].ToolCalls[0].Function.Arguments = "mutated"
	if messages[2].ToolCalls[0].Function.Arguments != `{"path":"x"}` {
		t.Fatal("fork history shares nested tool-call data with parent")
	}
	for _, name := range []string{"system_prompt.md", "context_pins.json", "tool_profile.json"} {
		if _, err := os.Stat(filepath.Join(fork.Dir, name)); err != nil {
			t.Errorf("fork missing %s: %v", name, err)
		}
	}
	if _, err := os.Lstat(filepath.Join(fork.Dir, "input_history.json")); !os.IsNotExist(err) {
		t.Fatalf("input history should not be copied: %v", err)
	}
	state, err := (agent.NewTaskStateStore(fork.Dir)).Load()
	if err != nil {
		t.Fatal(err)
	}
	if state.SessionID != fork.ID || state.Status != agent.TaskPending || state.Steps[0].Status != agent.TaskCompleted || state.Steps[1].Status != agent.TaskPending {
		t.Fatalf("task state not adapted for fork: %+v", state)
	}
	if !strings.Contains(state.Reason, "parent session") || !strings.Contains(state.Steps[1].Reason, "parent session") {
		t.Fatalf("fork task state lacks reset explanation: %+v", state)
	}
	reader := tools.NewReadToolArtifactTool(filepath.Join(fork.Dir, "artifacts"))
	got, err := reader.Execute(context.Background(), json.RawMessage(`{"id":"read_file-call-abc"}`))
	if err != nil || !strings.Contains(got, artifactText) {
		t.Fatalf("copied history artifact is not readable: result=%q err=%v", got, err)
	}
	parentArtifact, err := os.ReadFile(filepath.Join(parent, "artifacts", "read_file-call-abc.txt"))
	if err != nil || string(parentArtifact) != artifactText {
		t.Fatalf("parent artifact changed: data=%q err=%v", parentArtifact, err)
	}
}

func TestForkSessionRejectsIncompleteHistoryAndUnsafeLabels(t *testing.T) {
	root := t.TempDir()
	sessions := filepath.Join(root, "sessions")
	parent := filepath.Join(sessions, "parent")
	if err := os.MkdirAll(parent, 0700); err != nil {
		t.Fatal(err)
	}
	valid := []types.Message{{Role: "user", Content: "hello"}}
	badHistory := []types.Message{{Role: "assistant", ToolCalls: []types.ToolCall{{ID: "call-open"}}}}
	if _, err := forkSession(context.Background(), sessions, parent, "safe", badHistory); err == nil || !strings.Contains(err.Error(), "no result") {
		t.Fatalf("expected incomplete tool call rejection, got %v", err)
	}
	for _, history := range [][]types.Message{
		{
			{Role: "assistant", ToolCalls: []types.ToolCall{{ID: "call-open", Function: types.ToolCallFunction{Name: "read_file"}}}},
			{Role: "user", Content: "intervening user message"},
			{Role: "tool", Name: "read_file", ToolCallID: "call-open"},
		},
		{
			{Role: "assistant", ToolCalls: []types.ToolCall{{ID: "call-open", Function: types.ToolCallFunction{Name: "read_file"}}}},
			{Role: "tool", Name: "write_file", ToolCallID: "call-open"},
		},
	} {
		if err := validateForkHistory(history); err == nil {
			t.Errorf("expected invalid tool-call ordering/name rejection: %#v", history)
		}
	}
	for _, label := range []string{"../escape", "folder/name", ".", "bad\nlabel"} {
		if _, err := forkSession(context.Background(), sessions, parent, label, valid); err == nil {
			t.Errorf("unsafe label %q accepted", label)
		}
	}
	entries, err := os.ReadDir(sessions)
	if err != nil && !os.IsNotExist(err) {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != "parent" {
		t.Fatalf("rejected fork left published/temp directories behind: %v", entries)
	}
}

func TestForkSessionRejectsSymlinkedAndOversizedArtifactsWithoutPublishing(t *testing.T) {
	for _, setup := range []func(t *testing.T, parent string){
		func(t *testing.T, parent string) {
			if err := os.Mkdir(filepath.Join(parent, "artifacts"), 0700); err != nil {
				t.Fatal(err)
			}
			if err := os.Symlink(filepath.Join(parent, "history.json"), filepath.Join(parent, "artifacts", "link.txt")); err != nil {
				t.Fatal(err)
			}
		},
		func(t *testing.T, parent string) {
			if err := os.Mkdir(filepath.Join(parent, "artifacts"), 0700); err != nil {
				t.Fatal(err)
			}
			f, err := os.Create(filepath.Join(parent, "artifacts", "large.txt"))
			if err != nil {
				t.Fatal(err)
			}
			if err := f.Truncate(forkMaxArtifactBytes + 1); err != nil {
				t.Fatal(err)
			}
			if err := f.Close(); err != nil {
				t.Fatal(err)
			}
		},
	} {
		root := t.TempDir()
		sessions := filepath.Join(root, "sessions")
		parent := filepath.Join(sessions, "parent")
		if err := os.MkdirAll(parent, 0700); err != nil {
			t.Fatal(err)
		}
		setup(t, parent)
		_, err := forkSession(context.Background(), sessions, parent, "copy", []types.Message{{Role: "user", Content: "hello"}})
		if err == nil {
			t.Fatal("expected invalid artifact directory failure")
		}
		entries, readErr := os.ReadDir(sessions)
		if readErr != nil && !os.IsNotExist(readErr) {
			t.Fatal(readErr)
		}
		if len(entries) != 1 || entries[0].Name() != "parent" {
			t.Fatalf("failed fork left published/temp directories: %v", entries)
		}
	}
}

func deepCopyMessages(t *testing.T, messages []types.Message) []types.Message {
	t.Helper()
	encoded, err := json.Marshal(messages)
	if err != nil {
		t.Fatal(err)
	}
	var copy []types.Message
	if err := json.Unmarshal(encoded, &copy); err != nil {
		t.Fatal(err)
	}
	return copy
}

func writeTestFile(t *testing.T, path, content string) {
	t.Helper()
	if err := os.MkdirAll(filepath.Dir(path), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
}
