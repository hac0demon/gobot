package tools

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
)

// AskUserTool produces an explicit needs_input outcome consumed by the agent loop.
// The UI owns rendering and answer collection; this tool never fabricates a user message.
type AskUserTool struct{}

func (t *AskUserTool) Name() string      { return "ask_user" }
func (t *AskUserTool) IsDangerous() bool { return false }
func (t *AskUserTool) Definition() ToolDefinition {
	return ToolDefinition{Type: "function", Function: FunctionDef{
		Name:        t.Name(),
		Description: "Pause this task only when a required decision or missing information cannot be safely inferred. Provide one clear structured question and optional distinct answer choices.",
		Parameters:  json.RawMessage(`{"type":"object","properties":{"prompt":{"type":"string","description":"The question to present to the user."},"options":{"type":"array","items":{"type":"string"},"description":"Optional choices for the user."}},"required":["prompt"]}`),
	}}
}

// ReportBlockedTool lets the model explicitly stop a task that cannot proceed.
// It intentionally has no completed status; completion is controlled by the loop.
type ReportBlockedTool struct{}

func (t *ReportBlockedTool) Name() string      { return "report_task_status" }
func (t *ReportBlockedTool) IsDangerous() bool { return false }
func (t *ReportBlockedTool) Definition() ToolDefinition {
	return ToolDefinition{Type: "function", Function: FunctionDef{
		Name:        t.Name(),
		Description: "Explicitly mark the task blocked when it cannot proceed. The only allowed status is blocked; this tool cannot mark a task complete or verified.",
		Parameters:  json.RawMessage(`{"type":"object","properties":{"status":{"type":"string","enum":["blocked"]},"reason":{"type":"string"},"evidence":{"type":"string"}},"required":["status","reason"]}`),
	}}
}
func (t *ReportBlockedTool) Execute(_ context.Context, raw json.RawMessage) (string, error) {
	var args struct {
		Status   string `json:"status"`
		Reason   string `json:"reason"`
		Evidence string `json:"evidence"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", err
	}
	if args.Status != "blocked" {
		return "", errors.New("status must be blocked")
	}
	args.Reason = strings.TrimSpace(args.Reason)
	if args.Reason == "" {
		return "", errors.New("reason is required")
	}
	if len(args.Reason) > 4000 || len(args.Evidence) > 8000 {
		return "", errors.New("reason or evidence exceeds the size limit")
	}
	b, err := json.Marshal(map[string]string{"status": "blocked", "reason": args.Reason, "evidence": args.Evidence})
	return string(b), err
}

func (t *AskUserTool) Execute(_ context.Context, raw json.RawMessage) (string, error) {
	var args struct {
		Prompt  string   `json:"prompt"`
		Options []string `json:"options"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", err
	}
	args.Prompt = strings.TrimSpace(args.Prompt)
	if args.Prompt == "" {
		return "", errors.New("prompt is required")
	}
	if len(args.Prompt) > 4000 {
		return "", errors.New("prompt exceeds 4000 characters")
	}
	if len(args.Options) > 12 {
		return "", errors.New("at most 12 options are allowed")
	}
	for i := range args.Options {
		args.Options[i] = strings.TrimSpace(args.Options[i])
		if args.Options[i] == "" {
			return "", errors.New("options must not be empty")
		}
		if len(args.Options[i]) > 500 {
			return "", errors.New("an option exceeds 500 characters")
		}
	}
	out := struct {
		Status   string `json:"status"`
		Question struct {
			Prompt  string   `json:"prompt"`
			Options []string `json:"options,omitempty"`
		} `json:"question"`
	}{Status: "needs_input"}
	out.Question.Prompt, out.Question.Options = args.Prompt, args.Options
	b, err := json.Marshal(out)
	return string(b), err
}
