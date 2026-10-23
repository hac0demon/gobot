package main

import (
	"fmt"
	"strings"
)

type branchCommandHandlers struct {
	fork     func(label string) error
	worktree func(path string, options WorktreeOptions) error
}

// dispatchBranchCommand handles the actual interactive command route so
// branching commands remain independently testable from the long-running CLI.
func dispatchBranchCommand(input string, handlers branchCommandHandlers) (bool, error) {
	input = strings.TrimSpace(input)
	parts := strings.Fields(input)
	if len(parts) == 0 {
		return false, nil
	}
	switch strings.ToLower(parts[0]) {
	case "/fork":
		label := strings.TrimSpace(strings.TrimPrefix(input, parts[0]))
		if handlers.fork == nil {
			return true, fmt.Errorf("fork command handler is unavailable")
		}
		return true, handlers.fork(label)
	case "/worktree":
		arguments, err := parseCommandArgs(commandArgument(input, input))
		if err != nil {
			return true, fmt.Errorf("parse /worktree arguments: %w", err)
		}
		if len(arguments) < 1 || len(arguments) > 3 {
			return true, fmt.Errorf("usage: /worktree <path> [branch] | /worktree <path> --new <branch>")
		}
		options := WorktreeOptions{}
		if len(arguments) == 2 {
			options.Branch = arguments[1]
		} else if len(arguments) == 3 {
			if arguments[1] != "--new" {
				return true, fmt.Errorf("usage: /worktree <path> --new <branch>")
			}
			options.Branch, options.CreateBranch = arguments[2], true
		}
		if handlers.worktree == nil {
			return true, fmt.Errorf("worktree command handler is unavailable")
		}
		return true, handlers.worktree(arguments[0], options)
	default:
		return false, nil
	}
}

func popDeferredInput(queue []string, draft string) (input string, remaining []string, preservedDraft string, ok bool) {
	if len(queue) == 0 {
		return "", queue, draft, false
	}
	return queue[0], queue[1:], draft, true
}
