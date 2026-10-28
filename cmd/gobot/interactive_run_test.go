package main

import (
	"context"
	"errors"
	"testing"
	"time"

	"gobot/pkg/agent"
	"gobot/pkg/types"
)

func TestApprovalRequestAfterCancellationDoesNotWaitForReader(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	done := make(chan struct{})
	approvals := make(chan approvalPrompt)
	decision := awaitInteractiveApproval(ctx, done, approvals, agent.ApprovalRequest{ToolName: "shell_exec"}, cancel)
	if decision != agent.ApprovalDeny {
		t.Fatalf("decision after cancellation = %v, want deny", decision)
	}
	select {
	case <-approvals:
		t.Fatal("canceled approval was sent to a reader that is no longer active")
	default:
	}
}

func TestApprovalWaitUsesOperationContextWithoutCancelingOuterTurn(t *testing.T) {
	outerCtx := context.Background()
	operationCtx, cancelOperation := context.WithCancel(context.Background())
	approvals := make(chan approvalPrompt, 1)
	decision := make(chan agent.ApprovalDecision, 1)
	done := make(chan struct{})
	go func() {
		decision <- awaitInteractiveApproval(outerCtx, done, approvals, agent.ApprovalRequest{
			ToolName: "shell_exec", Context: operationCtx,
		}, func() {})
	}()
	queued := <-approvals
	cancelOperation()
	select {
	case got := <-decision:
		if got != agent.ApprovalDeny {
			t.Fatalf("canceled operation decision=%v, want deny", got)
		}
	case <-time.After(time.Second):
		t.Fatal("approval wait did not follow operation-context cancellation")
	}
	if !replyCanceledApproval(queued) {
		t.Fatal("canceled queued approval was not recognized before rendering")
	}
	if got := <-queued.response; got != agent.ApprovalDeny {
		t.Fatalf("stale queued approval response=%v, want deny", got)
	}
}

func TestApprovalCanceledBeforeQueueDoesNotLeavePrompt(t *testing.T) {
	operationCtx, cancel := context.WithCancel(context.Background())
	cancel()
	approvals := make(chan approvalPrompt, 1)
	got := awaitInteractiveApproval(context.Background(), make(chan struct{}), approvals,
		agent.ApprovalRequest{ToolName: "shell_exec", Context: operationCtx}, func() {})
	if got != agent.ApprovalDeny || len(approvals) != 0 {
		t.Fatalf("pre-canceled approval: decision=%v queued=%d", got, len(approvals))
	}
}

func TestLegacyApprovalPromptStillFollowsOuterTurnCancellation(t *testing.T) {
	turnCtx, cancelTurn := context.WithCancel(context.Background())
	approvals := make(chan approvalPrompt, 1)
	decision := make(chan agent.ApprovalDecision, 1)
	go func() {
		decision <- awaitInteractiveApproval(turnCtx, make(chan struct{}), approvals,
			agent.ApprovalRequest{ToolName: "shell_exec"}, cancelTurn)
	}()
	queued := <-approvals
	if queued.request.Context != turnCtx {
		t.Fatal("legacy approval request did not inherit the active turn context")
	}
	cancelTurn()
	select {
	case got := <-decision:
		if got != agent.ApprovalDeny {
			t.Fatalf("turn-canceled approval decision=%v, want deny", got)
		}
	case <-time.After(time.Second):
		t.Fatal("legacy approval wait did not stop when the turn was canceled")
	}
}

func TestRunInteractiveTaskAsksFreshQuestionOnceThenResumes(t *testing.T) {
	question := &agent.QuestionRequest{Prompt: "Choose a target", Options: []string{"one", "two"}}
	messages := []types.Message{{Role: "system", Content: "instructions"}}
	loopCtx := &agent.LoopContext{Messages: &messages}
	controller := newTurnController(nil, nil)
	const draft = "unfinished draft: café 🧩"
	runs, prompts := 0, 0
	err, pending := runInteractiveTaskWith(loopCtx, true,
		func() (error, []string) {
			runs++
			if runs == 1 {
				loopCtx.PendingQuestion = question
				controller.SetDraft(draft)
				return &agent.LoopOutcomeError{State: agent.TaskNeedsInput, Question: question}, []string{"queued"}
			}
			if got := takeTurnInitialDraft(controller); got != draft {
				t.Fatalf("resumed turn draft = %q, want exact %q", got, draft)
			}
			if loopCtx.PendingQuestion != nil {
				t.Fatal("answered question remained pending before resumed turn")
			}
			if len(messages) != 2 || messages[1].Role != "user" || messages[1].Content != "two" {
				t.Fatalf("answer was not appended as the resumed user message: %+v", messages)
			}
			return nil, nil
		},
		func(got *agent.QuestionRequest) error {
			prompts++
			if got != question {
				t.Fatalf("prompted question = %p, want %p", got, question)
			}
			messages = append(messages, types.Message{Role: "user", Content: "two"})
			return nil
		},
	)
	if err != nil || runs != 2 || prompts != 1 || len(pending) != 1 || pending[0] != "queued" {
		t.Fatalf("run returned err=%v runs=%d prompts=%d pending=%v", err, runs, prompts, pending)
	}
}

func TestRunInteractiveTaskAnswersPersistedQuestionOnceThenRuns(t *testing.T) {
	question := &agent.QuestionRequest{Prompt: "Question restored from session"}
	loopCtx := &agent.LoopContext{PendingQuestion: question, Messages: &[]types.Message{{Role: "system"}}}
	runs, prompts := 0, 0
	err, _ := runInteractiveTaskWith(loopCtx, true,
		func() (error, []string) {
			runs++
			if runs != 1 || loopCtx.PendingQuestion != nil {
				t.Fatalf("resumed run=%d pending=%p", runs, loopCtx.PendingQuestion)
			}
			return nil, nil
		},
		func(got *agent.QuestionRequest) error {
			prompts++
			if got != question {
				t.Fatalf("resumed question = %p, want %p", got, question)
			}
			*loopCtx.Messages = append(*loopCtx.Messages, types.Message{Role: "user", Content: "answer"})
			return nil
		},
	)
	if err != nil || runs != 1 || prompts != 1 {
		t.Fatalf("resumed question returned err=%v runs=%d prompts=%d", err, runs, prompts)
	}
}

func TestRunInteractiveTaskHandlesResumedQuestionAndPreservesItOnAnswerError(t *testing.T) {
	question := &agent.QuestionRequest{Prompt: "Persisted question"}
	loopCtx := &agent.LoopContext{PendingQuestion: question, Messages: &[]types.Message{{Role: "system"}}}
	runs, prompts := 0, 0
	readErr := errors.New("question input read failed")
	err, _ := runInteractiveTaskWith(loopCtx, true,
		func() (error, []string) {
			runs++
			return nil, nil
		},
		func(got *agent.QuestionRequest) error {
			prompts++
			if got != question {
				t.Fatalf("resumed question = %p, want %p", got, question)
			}
			return readErr
		},
	)
	if !errors.Is(err, readErr) || loopCtx.PendingQuestion != question || prompts != 1 || runs != 0 {
		t.Fatalf("failed read state: err=%v pending=%p prompts=%d runs=%d", err, loopCtx.PendingQuestion, prompts, runs)
	}
}

func TestRunInteractiveTaskPreservesQuestionOnPersistError(t *testing.T) {
	question := &agent.QuestionRequest{Prompt: "Question requiring persistence"}
	loopCtx := &agent.LoopContext{Messages: &[]types.Message{{Role: "system"}}}
	persistErr := errors.New("persist question answer failed")
	runs, prompts := 0, 0
	err, _ := runInteractiveTaskWith(loopCtx, true,
		func() (error, []string) {
			runs++
			if runs == 1 {
				return &agent.LoopOutcomeError{State: agent.TaskNeedsInput, Question: question}, nil
			}
			t.Fatal("turn resumed after answer persistence failed")
			return nil, nil
		},
		func(*agent.QuestionRequest) error {
			prompts++
			return persistErr
		},
	)
	if !errors.Is(err, persistErr) || loopCtx.PendingQuestion != question || prompts != 1 || runs != 1 {
		t.Fatalf("failed persistence state: err=%v pending=%p prompts=%d runs=%d", err, loopCtx.PendingQuestion, prompts, runs)
	}
}

func TestTurnDraftCanBeCarriedIntoQuestionResumption(t *testing.T) {
	controller := newTurnController(nil, nil)
	const draft = "unfinished unicode draft: café 🧩"
	controller.SetDraft(draft)
	if got := takeTurnInitialDraft(controller); got != draft {
		t.Fatalf("resumed turn draft = %q, want exact %q", got, draft)
	}
	if got := takeTurnInitialDraft(controller); got != "" {
		t.Fatalf("turn draft was consumed more than once: %q", got)
	}
}
