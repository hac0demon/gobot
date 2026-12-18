package main

import (
	"context"
	"testing"

	"gobot/pkg/agent"
)

func TestHeadlessFusionApprovesOnlyDelegateDispatch(t *testing.T) {
	security := agent.NewSecurityGuard()
	security.SetNonInteractive(true)
	allowHeadlessFusionDelegation(security)
	if allowed, reason := security.AuthorizeExecutionContext(context.Background(), agent.FusionDelegateToolName, true, "bounded subtask"); !allowed {
		t.Fatalf("delegate dispatch should be approved once: %s", reason)
	}
	if allowed, _ := security.AuthorizeExecutionContext(context.Background(), "run_terminal_command", true, "rm -rf /tmp/x"); allowed {
		t.Fatal("other dangerous tools must still fail closed")
	}
}
