package tasks

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"testing"

	"gobot/pkg/agent"
)

type taskLoopFunc func(context.Context, *agent.LoopContext) error

func (f taskLoopFunc) Run(ctx context.Context, lctx *agent.LoopContext) error { return f(ctx, lctx) }

func TestTaskRunnerRenamesOnlyCompletedDurableState(t *testing.T) {
	for _, status := range []agent.TaskStatus{agent.TaskNeedsInput, agent.TaskBlocked, agent.TaskCanceled, agent.TaskFailed} {
		t.Run(string(status), func(t *testing.T) {
			dir := t.TempDir()
			taskPath := filepath.Join(dir, "task_one.md")
			if err := os.WriteFile(taskPath, []byte("goal"), 0600); err != nil {
				t.Fatal(err)
			}
			store := agent.NewTaskStateStore(filepath.Join(dir, "session"))
			goal := "[EXECUTING TASK SPECIFICATION FILE: task_one.md]\n\ngoal"
			if err := store.Start("session", goal); err != nil {
				t.Fatal(err)
			}
			if err := store.Update(func(s *agent.TaskState) { s.Status = status }); err != nil {
				t.Fatal(err)
			}
			lctx := &agent.LoopContext{TaskState: store}
			err := runTaskAndMarkDone(context.Background(), lctx, TaskFile{Path: taskPath, FileName: "task_one.md"}, taskLoopFunc(func(context.Context, *agent.LoopContext) error { return nil }))
			if err == nil {
				t.Fatalf("expected %s task to remain pending", status)
			}
			if _, err := os.Stat(taskPath); err != nil {
				t.Fatalf("source task was renamed: %v", err)
			}
			if _, err := os.Stat(filepath.Join(dir, "task_one.done.md")); !os.IsNotExist(err) {
				t.Fatalf("unexpected done file: %v", err)
			}
		})
	}
}

func TestTaskRunnerDoesNotRenameTruncatedRun(t *testing.T) {
	dir := t.TempDir()
	taskPath := filepath.Join(dir, "task_long.md")
	if err := os.WriteFile(taskPath, []byte("goal"), 0600); err != nil {
		t.Fatal(err)
	}
	err := runTaskAndMarkDone(context.Background(), &agent.LoopContext{}, TaskFile{Path: taskPath, FileName: "task_long.md"}, taskLoopFunc(func(context.Context, *agent.LoopContext) error { return errors.New("model response was truncated") }))
	if err == nil {
		t.Fatal("expected truncated run error")
	}
	if _, err := os.Stat(taskPath); err != nil {
		t.Fatalf("source task was renamed: %v", err)
	}
}

func TestTaskRunnerMarksCompletedTaskDone(t *testing.T) {
	dir := t.TempDir()
	taskPath := filepath.Join(dir, "task_done.md")
	if err := os.WriteFile(taskPath, []byte("goal"), 0600); err != nil {
		t.Fatal(err)
	}
	store := agent.NewTaskStateStore(filepath.Join(dir, "session"))
	if err := store.Start("session", "[EXECUTING TASK SPECIFICATION FILE: task_done.md]\n\ngoal"); err != nil {
		t.Fatal(err)
	}
	if err := store.Update(func(s *agent.TaskState) { s.Status = agent.TaskCompleted }); err != nil {
		t.Fatal(err)
	}
	err := runTaskAndMarkDone(context.Background(), &agent.LoopContext{TaskState: store}, TaskFile{Path: taskPath, FileName: "task_done.md"}, taskLoopFunc(func(context.Context, *agent.LoopContext) error { return nil }))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(filepath.Join(dir, "task_done.done.md")); err != nil {
		t.Fatal(err)
	}
}

func TestTaskRunnerRejectsStaleCompletionAndExistingDoneFile(t *testing.T) {
	t.Run("stale state", func(t *testing.T) {
		dir := t.TempDir()
		taskPath := filepath.Join(dir, "task_current.md")
		if err := os.WriteFile(taskPath, []byte("current goal"), 0600); err != nil {
			t.Fatal(err)
		}
		store := agent.NewTaskStateStore(filepath.Join(dir, "session"))
		if err := store.Start("session", "[EXECUTING TASK SPECIFICATION FILE: task_old.md]\n\nold goal"); err != nil {
			t.Fatal(err)
		}
		if err := store.Update(func(s *agent.TaskState) { s.Status = agent.TaskCompleted }); err != nil {
			t.Fatal(err)
		}
		err := runTaskAndMarkDone(context.Background(), &agent.LoopContext{TaskState: store}, TaskFile{Path: taskPath, FileName: "task_current.md"}, taskLoopFunc(func(context.Context, *agent.LoopContext) error { return nil }))
		if err == nil {
			t.Fatal("stale completion was accepted")
		}
		if _, err := os.Stat(taskPath); err != nil {
			t.Fatalf("source was renamed: %v", err)
		}
	})
	t.Run("done already exists", func(t *testing.T) {
		dir := t.TempDir()
		taskPath := filepath.Join(dir, "task_current.md")
		donePath := filepath.Join(dir, "task_current.done.md")
		if err := os.WriteFile(taskPath, []byte("source"), 0600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(donePath, []byte("prior"), 0600); err != nil {
			t.Fatal(err)
		}
		err := runTaskAndMarkDone(context.Background(), &agent.LoopContext{}, TaskFile{Path: taskPath, FileName: "task_current.md"}, taskLoopFunc(func(context.Context, *agent.LoopContext) error { return nil }))
		if err == nil {
			t.Fatal("existing done file was overwritten")
		}
		data, readErr := os.ReadFile(donePath)
		if readErr != nil || string(data) != "prior" {
			t.Fatalf("existing done file changed: %q, %v", data, readErr)
		}
	})
}
