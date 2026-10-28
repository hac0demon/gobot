package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"gobot/pkg/agent"
	"gobot/pkg/types"

	"golang.org/x/term"
)

func runInteractiveLoop(loop agent.AgentLoop, loopCtx *agent.LoopContext, reader *bufio.Reader, security *agent.SecurityGuard, controller *turnController) (error, []string) {
	if loop == nil || loopCtx == nil {
		return errors.New("agent loop is unavailable"), nil
	}
	if !term.IsTerminal(int(os.Stdin.Fd())) || !term.IsTerminal(int(os.Stdout.Fd())) {
		return loop.Run(context.Background(), loopCtx), nil
	}
	if controller == nil {
		controller = newTurnController(nil, os.Stdout)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	streamedContent := false
	previousDelta := loopCtx.OnDelta
	loopCtx.OnDelta = func(delta types.StreamDelta) {
		if delta.Content != "" {
			streamedContent = true
			_, _ = fmt.Fprint(os.Stdout, delta.Content)
		}
		if previousDelta != nil {
			previousDelta(delta)
		}
	}
	defer func() { loopCtx.OnDelta = previousDelta }()
	done := make(chan struct{})
	result := make(chan error, 1)
	approvals := make(chan approvalPrompt, 1)
	security.SetApprovalCallback(func(request agent.ApprovalRequest) agent.ApprovalDecision {
		return awaitInteractiveApproval(ctx, done, approvals, request, cancel)
	})
	defer security.SetApprovalCallback(nil)
	go func() {
		result <- loop.Run(ctx, loopCtx)
		close(done)
	}()
	initialDraft := takeTurnInitialDraft(controller)
	for {
		input, err, _ := readInputDuringTurn(reader, security, initialDraft, done, approvals)
		initialDraft = ""
		if errors.Is(err, errTurnFinished) {
			controller.SetDraft(input)
			break
		}
		if errors.Is(err, errTurnInterrupted) {
			controller.SetDraft(input)
			cancel()
			break
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				cancel()
				break
			}
			fmt.Printf("\nInput stopped: %v\n", err)
			cancel()
			break
		}
		if strings.TrimSpace(input) == "" {
			continue
		}
		if err := controller.QueueInput(input); err != nil {
			fmt.Printf("\nCould not queue input: %v\n", err)
			continue
		}
		if err := rememberTerminalInput(input); err != nil {
			fmt.Printf("\nCould not save input history: %v\n", err)
		}
	}
	loopErr := <-result
	if ctx.Err() != nil {
		loopErr = ctx.Err()
	}
	if streamedContent {
		fmt.Fprintln(os.Stdout)
	}
	var pending []string
	if controller != nil {
		pending = controller.Pending()
	}
	if errors.Is(loopErr, context.Canceled) {
		fmt.Println("Active turn canceled. Session history preserved.")
	}
	return loopErr, pending
}

func awaitInteractiveApproval(ctx context.Context, done <-chan struct{}, approvals chan<- approvalPrompt, request agent.ApprovalRequest, cancel context.CancelFunc) agent.ApprovalDecision {
	if ctx == nil {
		ctx = context.Background()
	}
	operationCtx := request.Context
	if operationCtx == nil {
		operationCtx = ctx
	}
	if ctx.Err() != nil || operationCtx.Err() != nil {
		return agent.ApprovalDeny
	}
	pendingRequest := request
	pendingRequest.Context = operationCtx
	pending := approvalPrompt{request: pendingRequest, response: make(chan agent.ApprovalDecision, 1), cancel: cancel}
	select {
	case approvals <- pending:
	case <-operationCtx.Done():
		return agent.ApprovalDeny
	case <-ctx.Done():
		return agent.ApprovalDeny
	case <-done:
		return agent.ApprovalDeny
	}
	select {
	case decision := <-pending.response:
		return decision
	case <-operationCtx.Done():
		return agent.ApprovalDeny
	case <-ctx.Done():
		return agent.ApprovalDeny
	case <-done:
		return agent.ApprovalDeny
	}
}

func takeTurnInitialDraft(controller *turnController) string {
	if controller == nil {
		return ""
	}
	return controller.TakeDraft()
}

func runInteractiveTask(loop agent.AgentLoop, loopCtx *agent.LoopContext, reader *bufio.Reader, security *agent.SecurityGuard, controller *turnController) (error, []string) {
	interactive := term.IsTerminal(int(os.Stdin.Fd())) && term.IsTerminal(int(os.Stdout.Fd()))
	return runInteractiveTaskWith(loopCtx, interactive,
		func() (error, []string) {
			return runInteractiveLoop(loop, loopCtx, reader, security, controller)
		},
		func(question *agent.QuestionRequest) error {
			return promptAndAppendQuestionAnswer(loopCtx, reader, security, question)
		},
	)
}

func runInteractiveTaskWith(
	loopCtx *agent.LoopContext,
	interactive bool,
	runTurn func() (error, []string),
	answerQuestion func(*agent.QuestionRequest) error,
) (error, []string) {
	var pending []string
	for {
		if loopCtx.PendingQuestion != nil {
			if !interactive {
				return &agent.LoopOutcomeError{State: agent.TaskNeedsInput, Question: loopCtx.PendingQuestion}, pending
			}
			if answerQuestion == nil {
				return errors.New("question answer handler is unavailable"), pending
			}
			if err := answerQuestion(loopCtx.PendingQuestion); err != nil {
				return err, pending
			}
			loopCtx.PendingQuestion = nil
		}
		if runTurn == nil {
			return errors.New("interactive turn handler is unavailable"), pending
		}
		err, queued := runTurn()
		pending = append(pending, queued...)
		var outcome *agent.LoopOutcomeError
		if !errors.As(err, &outcome) || outcome.State != agent.TaskNeedsInput || outcome.Question == nil {
			return err, pending
		}
		loopCtx.PendingQuestion = outcome.Question
		if !interactive {
			return err, pending
		}
	}
}

func promptAndAppendQuestionAnswer(loopCtx *agent.LoopContext, reader *bufio.Reader, security *agent.SecurityGuard, question *agent.QuestionRequest) error {
	if question == nil || loopCtx == nil || loopCtx.Messages == nil {
		return errors.New("question request is incomplete")
	}
	fmt.Printf("\n\033[36m%s\033[0m\n", question.Prompt)
	for i, option := range question.Options {
		fmt.Printf("  %d. %s\n", i+1, option)
	}
	if len(question.Options) > 0 {
		fmt.Print("Answer with an option number or your own response: ")
	} else {
		fmt.Print("Answer: ")
	}
	answer, readErr := readInputWithInitial(reader, security, "")
	if readErr != nil {
		return readErr
	}
	enriched, _, err := agent.EnrichPromptWithFileContextChecked(context.Background(), loopCtx, answer)
	if err != nil {
		return fmt.Errorf("question answer does not fit context: %w", err)
	}
	proposed := append(append([]types.Message(nil), (*loopCtx.Messages)...), types.Message{Role: "user", Content: enriched})
	definitions, err := loopCtx.ToolDefinitions()
	if err != nil {
		return err
	}
	reserve := min(4096, loopCtx.MaxContextLength/3)
	if loopCtx.MaxContextLength <= 0 {
		reserve = 4096
	}
	if reserve < 1 {
		reserve = 1
	}
	if _, err := agent.CalculateDynamicMaxTokens(proposed, definitions, loopCtx.MaxContextLength, reserve); err != nil {
		return fmt.Errorf("question answer does not fit context: %w", err)
	}
	*loopCtx.Messages = proposed
	if loopCtx.SessionDir != "" {
		if err := agent.SaveSessionHistory(loopCtx.SessionDir, *loopCtx.Messages); err != nil {
			*loopCtx.Messages = (*loopCtx.Messages)[:len(*loopCtx.Messages)-1]
			return fmt.Errorf("persist question answer: %w", err)
		}
	}
	if err := rememberTerminalInput(answer); err != nil {
		fmt.Printf("Could not save answer history: %v\n", err)
	}
	return nil
}
