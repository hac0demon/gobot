package agent

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

type partialWriteFailureTool struct{}

func (partialWriteFailureTool) Name() string      { return "write_file" }
func (partialWriteFailureTool) IsDangerous() bool { return true }
func (partialWriteFailureTool) Definition() tools.ToolDefinition {
	return tools.ToolDefinition{Type: "function", Function: tools.FunctionDef{Name: "write_file"}}
}
func (partialWriteFailureTool) Execute(_ context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Path    string `json:"path"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", err
	}
	if err := os.WriteFile(args.Path, []byte(args.Content), 0644); err != nil {
		return "", err
	}
	return "partial write happened", errors.New("post-write failure")
}

func inCheckpointWorkspace(t *testing.T) string {
	t.Helper()
	root := t.TempDir()
	old, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(root); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(old) })
	checkpointState.Lock()
	checkpointState.last = nil
	checkpointState.Unlock()
	return root
}

func TestWorkspaceCheckpointRestoresOnlyExplicitEditedPaths(t *testing.T) {
	root := inCheckpointWorkspace(t)
	if err := exec.Command("git", "init", "-q").Run(); err != nil {
		t.Skipf("git init unavailable: %v", err)
	}
	tracked := filepath.Join(root, "tracked.txt")
	other := filepath.Join(root, "other.txt")
	untracked := filepath.Join(root, "user-untracked.txt")
	for path, body := range map[string]string{tracked: "before\n", other: "staged before\n", untracked: "user data\n"} {
		if err := os.WriteFile(path, []byte(body), 0644); err != nil {
			t.Fatal(err)
		}
	}
	if err := exec.Command("git", "add", "other.txt").Run(); err != nil {
		t.Fatal(err)
	}
	if err := exec.Command("git", "add", "tracked.txt").Run(); err != nil {
		t.Fatal(err)
	}
	args := json.RawMessage(`{"path":"tracked.txt","content":"after\n"}`)
	checkpoint, err := BeginWorkspaceCheckpoint("write_file", args)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(tracked, []byte("after\n"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := CompleteWorkspaceCheckpoint(checkpoint); err != nil {
		t.Fatal(err)
	}
	if err := RestoreLastCheckpoint(); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(tracked); string(got) != "before\n" {
		t.Fatalf("edited path=%q, want prior contents", got)
	}
	if got, _ := os.ReadFile(other); string(got) != "staged before\n" {
		t.Fatalf("unrelated staged file changed: %q", got)
	}
	if got, _ := os.ReadFile(untracked); string(got) != "user data\n" {
		t.Fatalf("unrelated untracked file changed: %q", got)
	}
	status, err := exec.Command("git", "status", "--porcelain").Output()
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(status), "A  other.txt") || !strings.Contains(string(status), "A  tracked.txt") || !strings.Contains(string(status), "?? user-untracked.txt") {
		t.Fatalf("restore changed staged/untracked state: %q", status)
	}
}

func TestWorkspaceCheckpointRemovesCreatedFileAndRefusesConcurrentChanges(t *testing.T) {
	inCheckpointWorkspace(t)
	checkpoint, err := BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"new.txt"}`))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("new.txt", []byte("tool output"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := CompleteWorkspaceCheckpoint(checkpoint); err != nil {
		t.Fatal(err)
	}
	if err := RestoreLastCheckpoint(); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat("new.txt"); !os.IsNotExist(err) {
		t.Fatalf("newly created target remains: %v", err)
	}

	checkpoint, err = BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"new.txt"}`))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("new.txt", []byte("tool output"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := CompleteWorkspaceCheckpoint(checkpoint); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("new.txt", []byte("concurrent user edit"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := RestoreLastCheckpoint(); err == nil || !strings.Contains(err.Error(), "changed after the checkpoint") {
		t.Fatalf("expected conflict error, got %v", err)
	}
	if got, _ := os.ReadFile("new.txt"); string(got) != "concurrent user edit" {
		t.Fatalf("conflicting user edit was overwritten: %q", got)
	}
}

func TestWorkspaceCheckpointHandlesPartialFailureUnchangedTargetsAndWorkspaceSwitch(t *testing.T) {
	root := inCheckpointWorkspace(t)
	if err := os.WriteFile("partial.txt", []byte("before"), 0644); err != nil {
		t.Fatal(err)
	}
	checkpoint, err := BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"partial.txt"}`))
	if err != nil {
		t.Fatal(err)
	}
	// A tool can fail after changing a file; its post-state still supports safe recovery.
	if err := os.WriteFile("partial.txt", []byte("partial output"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := CompleteWorkspaceCheckpoint(checkpoint); err != nil {
		t.Fatal(err)
	}

	otherWorkspace := t.TempDir()
	if err := os.Chdir(otherWorkspace); err != nil {
		t.Fatal(err)
	}
	if err := RestoreLastCheckpoint(); err == nil || !strings.Contains(err.Error(), "belongs to workspace") {
		t.Fatalf("expected workspace mismatch refusal, got %v", err)
	}
	if err := os.Chdir(root); err != nil {
		t.Fatal(err)
	}
	if err := RestoreLastCheckpoint(); err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile("partial.txt"); string(got) != "before" {
		t.Fatalf("partial edit was not restored: %q", got)
	}

	unchanged, err := BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"partial.txt"}`))
	if err != nil {
		t.Fatal(err)
	}
	if err := CompleteWorkspaceCheckpoint(unchanged); err != nil {
		t.Fatal(err)
	}
	if err := RestoreLastCheckpoint(); err == nil {
		t.Fatal("unchanged file should not leave a restorable checkpoint")
	}
}

func TestUnsupportedMutationInvalidatesStaleCheckpointButReadDoesNot(t *testing.T) {
	inCheckpointWorkspace(t)
	checkpoint, err := BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"target.txt"}`))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("target.txt", []byte("changed"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := CompleteWorkspaceCheckpoint(checkpoint); err != nil {
		t.Fatal(err)
	}
	if cp, err := BeginWorkspaceCheckpoint("code_editor", []byte(`{"action":"read","filepath":"target.txt"}`)); err != nil || cp != nil {
		t.Fatalf("read operation returned checkpoint=%v err=%v", cp, err)
	}
	if err := RestoreLastCheckpoint(); err != nil {
		t.Fatalf("read operation invalidated checkpoint: %v", err)
	}
	if err := os.WriteFile("target.txt", []byte("again"), 0644); err != nil {
		t.Fatal(err)
	}
	checkpoint, err = BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"target.txt"}`))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("target.txt", []byte("again changed"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := CompleteWorkspaceCheckpoint(checkpoint); err != nil {
		t.Fatal(err)
	}
	if cp, err := BeginWorkspaceCheckpoint("run_terminal_command", []byte(`{"command":"ls"}`)); err != nil || cp != nil {
		t.Fatalf("safe terminal read returned checkpoint=%v err=%v", cp, err)
	}
	if err := RestoreLastCheckpoint(); err != nil {
		t.Fatalf("safe terminal read invalidated the edit checkpoint: %v", err)
	}
	if got, _ := os.ReadFile("target.txt"); string(got) != "again" {
		t.Fatalf("safe terminal read restore changed target to %q", got)
	}
	checkpoint, err = BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"target.txt"}`))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("target.txt", []byte("again changed"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := CompleteWorkspaceCheckpoint(checkpoint); err != nil {
		t.Fatal(err)
	}
	if cp, err := BeginWorkspaceCheckpoint("run_terminal_command", []byte(`{"command":"touch unrelated"}`)); err != nil || cp != nil {
		t.Fatalf("unknown mutation returned checkpoint=%v err=%v", cp, err)
	}
	if err := RestoreLastCheckpoint(); err == nil {
		t.Fatal("unsupported mutation left a stale checkpoint active")
	}
}

func TestExecutorCompletesCheckpointAfterToolFailureFollowingPartialEdit(t *testing.T) {
	inCheckpointWorkspace(t)
	if err := os.WriteFile("edited.txt", []byte("before"), 0644); err != nil {
		t.Fatal(err)
	}
	registry := tools.NewRegistry()
	registry.Register(partialWriteFailureTool{})
	lctx := &LoopContext{Registry: registry, Security: &SecurityGuard{mode: ModeAcceptEdits}}
	call := types.ToolCall{ID: "call-partial", Type: "function", Function: types.ToolCallFunction{
		Name: "write_file", Arguments: `{"path":"edited.txt","content":"partial"}`,
	}}
	outcome := ExecuteToolCallWithOutcome(context.Background(), lctx, call)
	if outcome.Status != ToolStatusFailure || !strings.Contains(outcome.Text, "post-write failure") {
		t.Fatalf("expected failed tool outcome preserving error text, got %+v", outcome)
	}
	if err := RestoreLastCheckpoint(); err != nil {
		t.Fatalf("partial edit did not get a restorable checkpoint: %v", err)
	}
	if got, _ := os.ReadFile("edited.txt"); string(got) != "before" {
		t.Fatalf("executor checkpoint restored %q, want prior content", got)
	}
}

func TestWorkspaceCheckpointRejectsUnsafeOrUnboundedTargets(t *testing.T) {
	root := inCheckpointWorkspace(t)
	if checkpoint, err := BeginWorkspaceCheckpoint("run_terminal_command", []byte(`{"command":"touch x"}`)); err != nil || checkpoint != nil {
		t.Fatalf("generic shell command must not receive a guessed checkpoint: checkpoint=%v err=%v", checkpoint, err)
	}
	if _, err := BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"../outside.txt"}`)); err == nil {
		t.Fatal("accepted a target outside the workspace")
	}
	if err := os.Symlink(filepath.Join(root, "real.txt"), filepath.Join(root, "link.txt")); err != nil {
		t.Fatal(err)
	}
	if _, err := BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"link.txt"}`)); err == nil {
		t.Fatal("accepted a symlink target")
	}
	outside := t.TempDir()
	if err := os.Symlink(outside, filepath.Join(root, "redirect")); err != nil {
		t.Fatal(err)
	}
	if _, err := BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"redirect/new.txt"}`)); err == nil {
		t.Fatal("accepted a target routed outside the workspace through a symlink")
	}
	if _, err := BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"large.txt"}`)); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("large.txt", make([]byte, checkpointMaxFile+1), 0644); err != nil {
		t.Fatal(err)
	}
	checkpoint, err := BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"large.txt"}`))
	if err == nil || checkpoint != nil {
		t.Fatalf("oversized snapshot was accepted: checkpoint=%v err=%v", checkpoint, err)
	}
}

func TestWorkspaceCheckpointCapturesApplyPatchTargetsAcrossFiles(t *testing.T) {
	inCheckpointWorkspace(t)
	args := json.RawMessage(`{"files":[{"path":"one.txt","operation":"create","content":"one"},{"path":"nested/two.txt","operation":"create","content":"two"}]}`)
	checkpoint, err := BeginWorkspaceCheckpoint("apply_patch", args)
	if err != nil {
		t.Fatal(err)
	}
	if checkpoint == nil || len(checkpoint.Entries) != 2 {
		t.Fatalf("expected both patch targets captured: %#v", checkpoint)
	}
	got := map[string]bool{}
	for _, entry := range checkpoint.Entries {
		got[filepath.ToSlash(entry.Path)] = true
	}
	if !got["one.txt"] || !got["nested/two.txt"] {
		t.Fatalf("wrong patch targets: %#v", got)
	}
}

func TestWorkspaceCheckpointStatusReflectsCurrentRestorability(t *testing.T) {
	inCheckpointWorkspace(t)
	if err := os.WriteFile("target.txt", []byte("before"), 0644); err != nil {
		t.Fatal(err)
	}
	checkpoint, err := BeginWorkspaceCheckpoint("write_file", []byte(`{"path":"target.txt","content":"after"}`))
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("target.txt", []byte("after"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := CompleteWorkspaceCheckpoint(checkpoint); err != nil {
		t.Fatal(err)
	}
	status := LastWorkspaceCheckpointStatus()
	if !status.Available || status.Reason != "write_file" || len(status.Targets) != 1 || status.Targets[0] != "target.txt" {
		t.Fatalf("unexpected available checkpoint status: %#v", status)
	}
	if err := os.WriteFile("target.txt", []byte("later edit"), 0644); err != nil {
		t.Fatal(err)
	}
	status = LastWorkspaceCheckpointStatus()
	if status.Available || status.Issue == "" {
		t.Fatalf("changed target still appeared restorable: %#v", status)
	}
}

type benignWriteFileTool struct{}

func (benignWriteFileTool) Name() string      { return "write_file" }
func (benignWriteFileTool) IsDangerous() bool { return false }
func (benignWriteFileTool) Definition() tools.ToolDefinition {
	return tools.ToolDefinition{Type: "function", Function: tools.FunctionDef{Name: "write_file"}}
}
func (benignWriteFileTool) Execute(_ context.Context, raw json.RawMessage) (string, error) {
	var args struct {
		Path    string `json:"path"`
		Content string `json:"content"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", err
	}
	if err := os.WriteFile(args.Path, []byte(args.Content), 0644); err != nil {
		return "", err
	}
	return "written", nil
}

func TestCheckpointCapturedForNonDangerousEditTool(t *testing.T) {
	root := inCheckpointWorkspace(t)
	target := filepath.Join(root, "target.txt")
	if err := os.WriteFile(target, []byte("original\n"), 0644); err != nil {
		t.Fatal(err)
	}
	registry := tools.NewRegistry()
	registry.Register(benignWriteFileTool{})
	messages := []types.Message{}
	lctx := &LoopContext{
		Registry: registry, Security: &SecurityGuard{mode: ModeAuto},
		Messages: &messages, MaxContextLength: 8192,
	}
	outcome := ExecuteToolCallWithOutcome(context.Background(), lctx, types.ToolCall{
		ID: "call-1", Type: "function",
		Function: types.ToolCallFunction{Name: "write_file", Arguments: `{"path":"target.txt","content":"changed\n"}`},
	})
	if outcome.Status != ToolStatusSuccess {
		t.Fatalf("outcome=%v text=%q", outcome.Status, outcome.Text)
	}
	if got, _ := os.ReadFile(target); string(got) != "changed\n" {
		t.Fatalf("tool did not apply the edit: %q", got)
	}
	if err := RestoreLastCheckpoint(); err != nil {
		t.Fatalf("restore failed for a non-dangerous edit tool: %v", err)
	}
	if got, _ := os.ReadFile(target); string(got) != "original\n" {
		t.Fatalf("checkpoint restore left %q, want original contents", got)
	}
}
