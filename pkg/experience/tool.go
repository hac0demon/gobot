package experience

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"

	"gobot/pkg/tools"
)

type Tool struct {
	store *Store
}

func NewTool(store *Store) *Tool {
	return &Tool{store: store}
}

func (t *Tool) Name() string {
	return "experience"
}

func (t *Tool) IsDangerous() bool {
	return false
}

func (t *Tool) Definition() tools.ToolDefinition {
	return tools.ToolDefinition{
		Type: "function",
		Function: tools.FunctionDef{
			Name:        t.Name(),
			Description: "Access or store positive/negative lessons in GoBot persistent experience memory.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"action": map[string]any{
						"type":        "string",
						"description": "Operation type: 'record' (store a new lesson) or 'query' (search past experiences).",
						"enum":        []string{"record", "query"},
					},
					"task_category": map[string]any{
						"type":        "string",
						"description": "Category for the lesson (e.g., 'go_build', 'git_rebase', 'regex_replace').",
					},
					"outcome": map[string]any{
						"type":        "string",
						"description": "Lesson type: 'positive' (successful technique) or 'negative' (mistake post-mortem).",
						"enum":        []string{"positive", "negative"},
					},
					"trigger": map[string]any{
						"type":        "string",
						"description": "What situation or error triggered this learning?",
					},
					"lesson": map[string]any{
						"type":        "string",
						"description": "The exact rule or solution to remember in future sessions.",
					},
					"query": map[string]any{
						"type":        "string",
						"description": "Search string when action is 'query'.",
					},
				},
				"required": []string{"action"},
			},
		},
	}
}

func (t *Tool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Action       string `json:"action"`
		TaskCategory string `json:"task_category"`
		Outcome      string `json:"outcome"`
		Trigger      string `json:"trigger"`
		Lesson       string `json:"lesson"`
		Query        string `json:"query"`
	}

	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", fmt.Errorf("invalid experience tool arguments: %w", err)
	}

	switch strings.ToLower(args.Action) {
	case "record":
		if args.Lesson == "" {
			return "Error: 'lesson' field is required when recording an experience.", nil
		}
		if args.Outcome == "" {
			args.Outcome = "positive"
		}
		if args.TaskCategory == "" {
			args.TaskCategory = "general"
		}

		item, err := t.store.Add(args.TaskCategory, args.Outcome, args.Trigger, args.Lesson)
		if err != nil {
			return fmt.Sprintf("Failed recording experience: %v", err), nil
		}

		return fmt.Sprintf("✔ Experience recorded successfully [%s] (ID: %s)", item.Outcome, item.ID), nil

	case "query":
		items := t.store.Query(args.Query)
		if len(items) == 0 {
			return "No matching experiences found in memory.", nil
		}

		var sb strings.Builder
		sb.WriteString(fmt.Sprintf("Found %d relevant experience record(s):\n\n", len(items)))
		for _, item := range items {
			sb.WriteString(fmt.Sprintf("- [%s] (%s)\n  Trigger: %s\n  Lesson: %s\n",
				strings.ToUpper(item.Outcome), item.TaskCategory, item.Trigger, item.Lesson))
		}
		return sb.String(), nil

	default:
		return fmt.Sprintf("Unknown action '%s'. Use 'record' or 'query'.", args.Action), nil
	}
}
