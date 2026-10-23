package tasks

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"

	"gobot/pkg/agent"
	"gobot/pkg/types"
)

const TasksDir = ".gobot/.tasks"

type TaskFile struct {
	Path     string
	FileName string
	Content  string
}

// DiscoverPendingTasks scans .gobot/.tasks/ for task_*.md files (excluding .done.md) sorted alphabetically
func DiscoverPendingTasks() ([]TaskFile, error) {
	dirs := []string{TasksDir, ".tasks"}
	var pending []TaskFile
	seen := make(map[string]bool)

	for _, dir := range dirs {
		if _, err := os.Stat(dir); os.IsNotExist(err) {
			continue
		}

		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}

		for _, entry := range entries {
			if entry.IsDir() {
				continue
			}

			name := entry.Name()
			if strings.HasPrefix(name, "task_") && strings.HasSuffix(name, ".md") && !strings.Contains(name, ".done.") {
				fullPath := filepath.Join(dir, name)
				if seen[name] {
					continue
				}
				seen[name] = true

				data, err := os.ReadFile(fullPath)
				if err != nil {
					continue
				}

				pending = append(pending, TaskFile{
					Path:     fullPath,
					FileName: name,
					Content:  string(data),
				})
			}
		}
	}

	sort.Slice(pending, func(i, j int) bool {
		return pending[i].FileName < pending[j].FileName
	})

	return pending, nil
}

// RunPendingTasks executes all pending specification files sequentially via local subagent loops
func RunPendingTasks(ctx context.Context, lctx *agent.LoopContext) error {
	pending, err := DiscoverPendingTasks()
	if err != nil {
		return fmt.Errorf("failed discovering tasks: %w", err)
	}

	if len(pending) == 0 {
		fmt.Println("\033[33m💡 No pending tasks found in .gobot/.tasks/\033[0m")
		return nil
	}

	taskDirective := ""
	if lctx.PromptManager != nil {
		if loaded, err := lctx.PromptManager.LoadTaskPrompt(); err == nil {
			taskDirective = loaded + "\n\n"
		}
	}

	fmt.Printf("\n\033[35m📋 Found %d pending task specification(s) in queue:\033[0m\n", len(pending))
	for i, t := range pending {
		fmt.Printf("  %d. %s\n", i+1, t.FileName)
	}
	fmt.Println()

	for i, t := range pending {
		fmt.Printf("\033[36m🚀 [Task Queue %d/%d] Executing: %s\033[0m\n", i+1, len(pending), t.FileName)

		taskPrompt := fmt.Sprintf("%s[EXECUTING TASK SPECIFICATION FILE: %s]\n\n%s", taskDirective, t.FileName, t.Content)
		*lctx.Messages = append(*lctx.Messages, types.Message{
			Role:    "user",
			Content: taskPrompt,
		})

		var activeLoop agent.AgentLoop
		if lctx.Security != nil && lctx.Security.GetMode() == agent.ModePlan {
			activeLoop = agent.NewPlanExecuteLoop(10)
		} else {
			activeLoop = agent.NewHierarchicalLoop(10, 6)
		}

		if err := runTaskAndMarkDone(ctx, lctx, t, activeLoop); err != nil {
			return err
		}
	}

	fmt.Println("\033[32m🎉 All task queue items executed successfully!\033[0m")
	return nil
}

func runTaskAndMarkDone(ctx context.Context, lctx *agent.LoopContext, task TaskFile, activeLoop agent.AgentLoop) error {
	if err := activeLoop.Run(ctx, lctx); err != nil {
		fmt.Printf("\033[31m❌ Task %s failed: %v\033[0m\n", task.FileName, err)
		return fmt.Errorf("task %s execution failed: %w", task.FileName, err)
	}
	if lctx != nil && lctx.TaskState != nil {
		state, err := lctx.TaskState.Load()
		if err != nil {
			return fmt.Errorf("task %s has no durable completion state: %w", task.FileName, err)
		}
		if state.Status != agent.TaskCompleted {
			return fmt.Errorf("task %s remains %s and was not marked done", task.FileName, state.Status)
		}
		marker := "[EXECUTING TASK SPECIFICATION FILE: " + task.FileName + "]"
		if !strings.Contains(state.Goal, marker) {
			return fmt.Errorf("task %s completion record belongs to a different goal", task.FileName)
		}
		if state.SessionID != "" && lctx.SessionID != "" && state.SessionID != lctx.SessionID {
			return fmt.Errorf("task %s completion record belongs to a different session", task.FileName)
		}
	}
	donePath := strings.TrimSuffix(task.Path, ".md") + ".done.md"
	if _, err := os.Lstat(donePath); err == nil {
		return fmt.Errorf("task completion file already exists: %s", donePath)
	} else if !os.IsNotExist(err) {
		return fmt.Errorf("check task completion file: %w", err)
	}
	if err := os.Rename(task.Path, donePath); err != nil {
		fmt.Printf("\033[33m⚠️ Could not rename task file to .done.md: %v\033[0m\n", err)
		return fmt.Errorf("mark task %s done: %w", task.FileName, err)
	}
	fmt.Printf("\033[32m✔ Completed task marked as done: %s\033[0m\n\n", donePath)
	return nil
}
