package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// TaskStatus is the persisted lifecycle state for the active task in a session.
type TaskStatus string

const (
	TaskPending    TaskStatus = "pending"
	TaskRunning    TaskStatus = "running"
	TaskCompleted  TaskStatus = "completed"
	TaskNeedsInput TaskStatus = "needs_input"
	TaskBlocked    TaskStatus = "blocked"
	TaskFailed     TaskStatus = "failed"
	TaskCanceled   TaskStatus = "canceled"
)

// TaskStepState keeps the result of each planned step so an interrupted task can be resumed.
type TaskStepState struct {
	Description string     `json:"description"`
	Status      TaskStatus `json:"status"`
	Reason      string     `json:"reason,omitempty"`
	Evidence    string     `json:"evidence,omitempty"`
}

// TaskState is durable, session-scoped task progress. Updates replace the state file atomically.
type TaskState struct {
	Version   int              `json:"version"`
	SessionID string           `json:"session_id,omitempty"`
	Goal      string           `json:"goal"`
	Status    TaskStatus       `json:"status"`
	Reason    string           `json:"reason,omitempty"`
	Evidence  string           `json:"evidence,omitempty"`
	Question  *QuestionRequest `json:"question,omitempty"`
	Steps     []TaskStepState  `json:"steps,omitempty"`
	UpdatedAt time.Time        `json:"updated_at"`
}

// QuestionRequest is an explicit request for user input; it is never inferred from prose.
type QuestionRequest struct {
	ID      string   `json:"id,omitempty"`
	Prompt  string   `json:"prompt"`
	Options []string `json:"options,omitempty"`
}

type BlockedReport struct {
	Reason   string `json:"reason"`
	Evidence string `json:"evidence,omitempty"`
}

// TaskStateStore persists one active task for a session.
type TaskStateStore struct {
	Path  string
	mu    sync.Mutex
	state TaskState
}

func NewTaskStateStore(sessionDir string) *TaskStateStore {
	if strings.TrimSpace(sessionDir) == "" {
		return nil
	}
	return &TaskStateStore{Path: filepath.Join(sessionDir, "task_state.json")}
}

func (s *TaskStateStore) Load() (TaskState, error) {
	if s == nil || s.Path == "" {
		return TaskState{}, errors.New("task state path is unavailable")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	b, err := os.ReadFile(s.Path)
	if err != nil {
		return TaskState{}, err
	}
	var state TaskState
	if err := json.Unmarshal(b, &state); err != nil {
		return TaskState{}, fmt.Errorf("decode task state: %w", err)
	}
	s.state = state
	return cloneTaskState(state), nil
}

func (s *TaskStateStore) Snapshot() TaskState {
	if s == nil {
		return TaskState{}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return cloneTaskState(s.state)
}

func (s *TaskStateStore) Start(sessionID, goal string) error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	original := cloneTaskState(s.state)
	var previous TaskState
	if b, err := os.ReadFile(s.Path); err == nil {
		if err := json.Unmarshal(b, &previous); err != nil {
			return fmt.Errorf("decode existing task state: %w", err)
		}
		original = cloneTaskState(previous)
	} else if !errors.Is(err, os.ErrNotExist) {
		return fmt.Errorf("read existing task state: %w", err)
	}
	if previous.Goal == strings.TrimSpace(goal) && previous.Goal != "" && (previous.Status == TaskRunning || previous.Status == TaskNeedsInput || previous.Status == TaskBlocked || previous.Status == TaskFailed || previous.Status == TaskCanceled) {
		s.state = previous
		s.state.SessionID = sessionID
		s.state.Status, s.state.Reason, s.state.Question = TaskRunning, "", nil
		for i := range s.state.Steps {
			if s.state.Steps[i].Status == TaskRunning || s.state.Steps[i].Status == TaskFailed {
				s.state.Steps[i].Status = TaskPending
			}
		}
		if err := s.saveLocked(); err != nil {
			s.state = original
			return err
		}
		return nil
	}
	s.state = TaskState{Version: 1, SessionID: sessionID, Goal: strings.TrimSpace(goal), Status: TaskRunning}
	if err := s.saveLocked(); err != nil {
		s.state = original
		return err
	}
	return nil
}

func (s *TaskStateStore) SetPlan(steps []string) error {
	return s.Update(func(state *TaskState) {
		previous := make(map[string]TaskStepState, len(state.Steps))
		for _, step := range state.Steps {
			if step.Status == TaskCompleted {
				previous[step.Description] = step
			}
		}
		state.Steps = make([]TaskStepState, len(steps))
		for i, step := range steps {
			state.Steps[i] = TaskStepState{Description: step, Status: TaskPending}
			if old, ok := previous[step]; ok {
				state.Steps[i] = old
			}
		}
	})
}

func (s *TaskStateStore) SetStep(index int, status TaskStatus, reason, evidence string) error {
	return s.Update(func(state *TaskState) {
		if index >= 0 && index < len(state.Steps) {
			state.Steps[index].Status = status
			state.Steps[index].Reason = reason
			state.Steps[index].Evidence = evidence
		}
	})
}

func (s *TaskStateStore) Update(change func(*TaskState)) error {
	if s == nil {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	original := cloneTaskState(s.state)
	change(&s.state)
	if err := s.saveLocked(); err != nil {
		s.state = original
		return err
	}
	return nil
}

func (s *TaskStateStore) saveLocked() error {
	if s.Path == "" {
		return nil
	}
	s.state.UpdatedAt = time.Now().UTC()
	if err := os.MkdirAll(filepath.Dir(s.Path), 0700); err != nil {
		return fmt.Errorf("create task state directory: %w", err)
	}
	data, err := json.MarshalIndent(s.state, "", "  ")
	if err != nil {
		return fmt.Errorf("encode task state: %w", err)
	}
	f, err := os.CreateTemp(filepath.Dir(s.Path), ".task-state-*.tmp")
	if err != nil {
		return fmt.Errorf("create task state temp file: %w", err)
	}
	tmp := f.Name()
	defer os.Remove(tmp)
	if err := f.Chmod(0600); err != nil {
		f.Close()
		return err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		f.Close()
		return err
	}
	if err := f.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmp, s.Path); err != nil {
		return fmt.Errorf("replace task state: %w", err)
	}
	return nil
}

func cloneTaskState(state TaskState) TaskState {
	state.Steps = append([]TaskStepState(nil), state.Steps...)
	if state.Question != nil {
		q := *state.Question
		q.Options = append([]string(nil), q.Options...)
		state.Question = &q
	}
	return state
}

// LoopOutcomeError preserves why a loop stopped while retaining the Run error contract.
type LoopOutcomeError struct {
	State    TaskStatus
	Question *QuestionRequest
	Evidence string
	Err      error
}

func (e *LoopOutcomeError) Error() string {
	if e == nil {
		return ""
	}
	if e.Err != nil {
		return fmt.Sprintf("task %s: %v", e.State, e.Err)
	}
	return fmt.Sprintf("task %s", e.State)
}

func (e *LoopOutcomeError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Err
}

func IsNeedsInput(err error) bool {
	var outcome *LoopOutcomeError
	return errors.As(err, &outcome) && outcome.State == TaskNeedsInput
}

func beginLoopTask(lctx *LoopContext) error {
	if lctx == nil {
		return nil
	}
	ObserveLoopLLM(lctx)
	if lctx.SkipTaskLifecycle {
		return nil
	}
	if err := ConfigureSessionRuntime(lctx, ""); err != nil {
		return err
	}
	if lctx.TaskState == nil {
		return nil
	}
	if previous, err := lctx.TaskState.Load(); err == nil && previous.Status == TaskNeedsInput {
		lctx.PendingQuestion = nil
		return lctx.TaskState.Update(func(state *TaskState) { state.Status, state.Reason, state.Question = TaskRunning, "", nil })
	}
	goal := ""
	if lctx.Messages != nil {
		for i := len(*lctx.Messages) - 1; i >= 0; i-- {
			if (*lctx.Messages)[i].Role == "user" {
				goal = (*lctx.Messages)[i].Content
				break
			}
		}
	}
	return lctx.TaskState.Start(lctx.SessionID, goal)
}

// withLoopTask wraps a loop run in the shared durable-task lifecycle:
// begin before the body executes, finalize with the body's terminal error.
func withLoopTask(ctx context.Context, lctx *LoopContext, body func() error) error {
	if err := beginLoopTask(lctx); err != nil {
		return &LoopOutcomeError{State: TaskFailed, Err: err}
	}
	return finishLoopTask(ctx, lctx, body())
}

// finishLoopTask finalizes the durable task record and runs the configured completion gate.
func finishLoopTask(ctx context.Context, lctx *LoopContext, err error) error {
	if lctx == nil || lctx.SkipTaskLifecycle {
		return err
	}
	status := TaskCompleted
	var question *QuestionRequest
	if err == nil {
		if lctx.Hooks != nil {
			if hookErr := lctx.Hooks.Run(ctx, "before_complete"); hookErr != nil {
				if ctx.Err() != nil {
					err = ctx.Err()
				} else {
					err = &LoopOutcomeError{State: TaskBlocked, Err: hookErr}
					status = TaskBlocked
				}
			}
		}
	}
	if err != nil {
		var outcome *LoopOutcomeError
		if errors.As(err, &outcome) {
			status = outcome.State
			question = outcome.Question
		} else if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || ctx.Err() != nil {
			status = TaskCanceled
		} else {
			status = TaskFailed
		}
	}
	if lctx.PendingQuestion != nil {
		question = lctx.PendingQuestion
		if err == nil || status != TaskBlocked {
			status = TaskNeedsInput
		}
	}
	if lctx.TaskState != nil {
		reason := ""
		if err != nil {
			reason = err.Error()
		}
		if saveErr := lctx.TaskState.Update(func(state *TaskState) {
			state.Status, state.Reason, state.Question = status, reason, question
			var outcome *LoopOutcomeError
			if errors.As(err, &outcome) {
				state.Evidence = outcome.Evidence
			}
		}); saveErr != nil {
			if err != nil {
				err = errors.Join(err, fmt.Errorf("persist task outcome: %w", saveErr))
			} else {
				err = fmt.Errorf("persist task outcome: %w", saveErr)
			}
		}
	}
	if err == nil && status == TaskNeedsInput {
		err = &LoopOutcomeError{State: TaskNeedsInput, Question: question}
	}
	if err != nil {
		var outcome *LoopOutcomeError
		if errors.As(err, &outcome) {
			return err
		}
		return &LoopOutcomeError{State: status, Question: question, Err: err}
	}
	return nil
}

// RunWithTaskLifecycle runs an external task through the same durable task
// state and completion-hook gates used by the agent loops.
func RunWithTaskLifecycle(ctx context.Context, lctx *LoopContext, run func() error) (runErr error) {
	if run == nil {
		return errors.New("task lifecycle callback is required")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := beginLoopTask(lctx); err != nil {
		return &LoopOutcomeError{State: TaskFailed, Err: err}
	}
	defer func() { runErr = finishLoopTask(ctx, lctx, runErr) }()
	return run()
}
