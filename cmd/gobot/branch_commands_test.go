package main

import (
	"testing"
)

func TestBranchCommandDispatchReachesForkAndWorktreeHandlers(t *testing.T) {
	t.Run("fork label", func(t *testing.T) {
		called := false
		handled, err := dispatchBranchCommand("/fork feature branch", branchCommandHandlers{
			fork: func(label string) error {
				called = true
				if label != "feature branch" {
					t.Fatalf("fork label = %q", label)
				}
				return nil
			},
		})
		if !handled || err != nil || !called {
			t.Fatalf("fork dispatch handled=%t called=%t err=%v", handled, called, err)
		}
	})

	t.Run("new worktree", func(t *testing.T) {
		called := false
		handled, err := dispatchBranchCommand("/worktree ../gobot-feature --new feature-branch", branchCommandHandlers{
			worktree: func(path string, options WorktreeOptions) error {
				called = true
				if path != "../gobot-feature" || options.Branch != "feature-branch" || !options.CreateBranch {
					t.Fatalf("worktree args path=%q options=%+v", path, options)
				}
				return nil
			},
		})
		if !handled || err != nil || !called {
			t.Fatalf("worktree dispatch handled=%t called=%t err=%v", handled, called, err)
		}
	})

	t.Run("quoted path with spaces", func(t *testing.T) {
		called := false
		handled, err := dispatchBranchCommand(`/worktree "/tmp/work tree" main`, branchCommandHandlers{
			worktree: func(path string, options WorktreeOptions) error {
				called = true
				if path != "/tmp/work tree" || options.Branch != "main" || options.CreateBranch {
					t.Fatalf("quoted worktree args path=%q options=%+v", path, options)
				}
				return nil
			},
		})
		if !handled || err != nil || !called {
			t.Fatalf("quoted worktree dispatch handled=%t called=%t err=%v", handled, called, err)
		}
	})

	t.Run("malformed quoted worktree argument", func(t *testing.T) {
		handled, err := dispatchBranchCommand(`/worktree "unterminated`, branchCommandHandlers{})
		if !handled || err == nil {
			t.Fatalf("malformed quote handled=%t err=%v", handled, err)
		}
	})

	t.Run("malformed worktree command stays on command route", func(t *testing.T) {
		handled, err := dispatchBranchCommand("/worktree", branchCommandHandlers{})
		if !handled || err == nil {
			t.Fatalf("malformed worktree handled=%t err=%v", handled, err)
		}
	})

	t.Run("unknown command falls through", func(t *testing.T) {
		handled, err := dispatchBranchCommand("/last", branchCommandHandlers{})
		if handled || err != nil {
			t.Fatalf("unknown command handled=%t err=%v", handled, err)
		}
	})
}

func TestDeferredInputDrainPreservesUnsentDraft(t *testing.T) {
	queue := []string{"first queued prompt", "second queued prompt"}
	draft := "unfinished draft 🧩"
	for _, expected := range []string{"first queued prompt", "second queued prompt"} {
		input, remaining, preserved, ok := popDeferredInput(queue, draft)
		if !ok || input != expected || preserved != draft {
			t.Fatalf("pop = (%q, %v, %q, %t), want %q and preserved draft", input, remaining, preserved, ok, expected)
		}
		queue = remaining
	}
	input, remaining, preserved, ok := popDeferredInput(queue, draft)
	if ok || input != "" || len(remaining) != 0 || preserved != draft {
		t.Fatalf("empty drain = (%q, %v, %q, %t)", input, remaining, preserved, ok)
	}
}
