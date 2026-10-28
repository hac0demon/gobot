package agent

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gobot/pkg/types"
)

func TestTaskStateStorePersistsLifecycleAndSteps(t *testing.T) {
	store := NewTaskStateStore(t.TempDir())
	if err := store.Start("s-1", "ship the task"); err != nil {
		t.Fatal(err)
	}
	if err := store.SetPlan([]string{"edit files", "verify"}); err != nil {
		t.Fatal(err)
	}
	if err := store.SetStep(0, TaskCompleted, "", "updated package"); err != nil {
		t.Fatal(err)
	}
	question := &QuestionRequest{Prompt: "Which version?", Options: []string{"A", "B"}}
	if err := store.Update(func(state *TaskState) { state.Status, state.Question = TaskNeedsInput, question }); err != nil {
		t.Fatal(err)
	}
	loaded, err := store.Load()
	if err != nil {
		t.Fatal(err)
	}
	if loaded.Status != TaskNeedsInput || loaded.Goal != "ship the task" || loaded.Steps[0].Status != TaskCompleted || loaded.Question.Prompt != question.Prompt {
		t.Fatalf("unexpected restored task state: %#v", loaded)
	}
	if info, err := os.Stat(filepath.Join(filepath.Dir(store.Path), "task_state.json")); err != nil || info.Mode().Perm() != 0600 {
		t.Fatalf("state file mode/info: %v, %v", info, err)
	}
}

func TestFinishLoopTaskReturnsTypedNeedsInput(t *testing.T) {
	dir := t.TempDir()
	store := NewTaskStateStore(dir)
	if err := store.Start("s", "ask"); err != nil {
		t.Fatal(err)
	}
	question := &QuestionRequest{Prompt: "Need a value"}
	lctx := &LoopContext{TaskState: store, PendingQuestion: question}
	err := finishLoopTask(context.Background(), lctx, &LoopOutcomeError{State: TaskNeedsInput, Question: question})
	var outcome *LoopOutcomeError
	if !errors.As(err, &outcome) || outcome.State != TaskNeedsInput || !IsNeedsInput(err) {
		t.Fatalf("expected typed needs_input, got %v", err)
	}
	state, loadErr := store.Load()
	if loadErr != nil || state.Status != TaskNeedsInput || state.Question == nil {
		t.Fatalf("needs_input not persisted: %#v, %v", state, loadErr)
	}
}

func TestFinishLoopTaskMarksCanceled(t *testing.T) {
	store := NewTaskStateStore(t.TempDir())
	if err := store.Start("s", "cancel me"); err != nil {
		t.Fatal(err)
	}
	err := finishLoopTask(context.Background(), &LoopContext{TaskState: store}, context.Canceled)
	var outcome *LoopOutcomeError
	if !errors.As(err, &outcome) || outcome.State != TaskCanceled {
		t.Fatalf("expected typed cancellation, got %v", err)
	}
}

func TestTaskStateStartPreservesCorruptFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "task_state.json")
	corrupt := []byte(`{"goal":`)
	if err := os.WriteFile(path, corrupt, 0600); err != nil {
		t.Fatal(err)
	}
	store := NewTaskStateStore(dir)
	if err := store.Start("s", "new goal"); err == nil {
		t.Fatal("corrupt state was overwritten")
	}
	got, err := os.ReadFile(path)
	if err != nil || string(got) != string(corrupt) {
		t.Fatalf("corrupt state changed: %q %v", got, err)
	}
}

func TestTaskStateUpdateRollsBackMemoryOnPersistenceFailure(t *testing.T) {
	dir := t.TempDir()
	store := NewTaskStateStore(dir)
	if err := store.Start("s", "goal"); err != nil {
		t.Fatal(err)
	}
	before := store.Snapshot()
	blocker := filepath.Join(t.TempDir(), "not-a-directory")
	if err := os.WriteFile(blocker, []byte("file"), 0600); err != nil {
		t.Fatal(err)
	}
	store.Path = filepath.Join(blocker, "task_state.json")
	if err := store.Update(func(state *TaskState) { state.Status, state.Goal = TaskFailed, "changed" }); err == nil {
		t.Fatal("expected persistence failure")
	}
	got := store.Snapshot()
	if got.Status != before.Status || got.Goal != before.Goal {
		t.Fatalf("memory diverged from last persisted state: before=%#v got=%#v", before, got)
	}
}

func TestFinishLoopTaskBeforeCompleteHookFailureIsBlocked(t *testing.T) {
	project, session := t.TempDir(), t.TempDir()
	writeHooksConfig(t, project, HookConfig{Hooks: []HookDefinition{{Event: "before_complete", Command: []string{hookTestProgram(t, "false")}}}})
	store := NewTaskStateStore(session)
	if err := store.Start("s", "goal"); err != nil {
		t.Fatal(err)
	}
	lctx := &LoopContext{TaskState: store, Hooks: NewHookRunner(project, session, approvedHookSecurity())}
	err := finishLoopTask(context.Background(), lctx, nil)
	var outcome *LoopOutcomeError
	if !errors.As(err, &outcome) || outcome.State != TaskBlocked {
		t.Fatalf("completion hook failure did not block: %v", err)
	}
	state, loadErr := store.Load()
	if loadErr != nil || state.Status != TaskBlocked {
		t.Fatalf("blocked result was not persisted: %#v, %v", state, loadErr)
	}
}

func TestRunWithTaskLifecycleMarksStandardSessionCompleted(t *testing.T) {
	store := NewTaskStateStore(t.TempDir())
	messages := []types.Message{{Role: "user", Content: "complete the ACP request"}}
	lctx := &LoopContext{TaskState: store, Messages: &messages, SessionID: "standard-session"}
	runCalled := false
	if err := RunWithTaskLifecycle(context.Background(), lctx, func() error {
		runCalled = true
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	state, err := store.Load()
	if err != nil || !runCalled || state.Status != TaskCompleted || state.Goal != messages[0].Content {
		t.Fatalf("standard task lifecycle: run_called=%v state=%+v err=%v", runCalled, state, err)
	}
	if lctx.Fusion != nil || lctx.Role != RoleStandard {
		t.Fatal("standard non-Fusion context was changed by lifecycle wrapper")
	}
}

func TestRunWithTaskLifecyclePersistsRefusalFailureAndPartialHistory(t *testing.T) {
	store := NewTaskStateStore(t.TempDir())
	messages := []types.Message{{Role: "user", Content: "do the requested work"}}
	lctx := &LoopContext{TaskState: store, Messages: &messages, SessionID: "refused-session"}
	wantErr := errors.New("ACP agent refused the request")
	err := RunWithTaskLifecycle(context.Background(), lctx, func() error {
		messages = append(messages, types.Message{Role: "assistant", Content: "Partial response before refusal."})
		return wantErr
	})
	var outcome *LoopOutcomeError
	if !errors.As(err, &outcome) || outcome.State != TaskFailed || !errors.Is(err, wantErr) {
		t.Fatalf("refusal outcome = %v", err)
	}
	state, loadErr := store.Load()
	if loadErr != nil || state.Status != TaskFailed || !strings.Contains(state.Reason, wantErr.Error()) {
		t.Fatalf("refusal failure was not persisted: %+v, %v", state, loadErr)
	}
	if len(messages) != 2 || messages[1].Content != "Partial response before refusal." {
		t.Fatalf("partial ACP history was discarded: %+v", messages)
	}
}

func TestRunWithTaskLifecycleBlocksOnCompletionHookFailure(t *testing.T) {
	project, session := t.TempDir(), t.TempDir()
	writeHooksConfig(t, project, HookConfig{Hooks: []HookDefinition{{Event: "before_complete", Command: []string{hookTestProgram(t, "false")}}}})
	store := NewTaskStateStore(session)
	lctx := &LoopContext{
		TaskState: store, SessionID: "hook-session",
		Hooks: NewHookRunner(project, session, approvedHookSecurity()),
	}
	err := RunWithTaskLifecycle(context.Background(), lctx, func() error { return nil })
	var outcome *LoopOutcomeError
	if !errors.As(err, &outcome) || outcome.State != TaskBlocked {
		t.Fatalf("completion hook failure did not block: %v", err)
	}
	state, loadErr := store.Load()
	if loadErr != nil || state.Status != TaskBlocked {
		t.Fatalf("blocked outcome was not persisted: %+v, %v", state, loadErr)
	}
}
