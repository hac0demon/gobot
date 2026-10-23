package agent

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"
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
