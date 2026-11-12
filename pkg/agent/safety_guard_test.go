package agent

import (
	"testing"

	"gobot/pkg/config"
	"gobot/pkg/types"
)

func guardBouncer(client types.LLMClient) *SafetyBouncer {
	route := AuxRoute{Client: client, ModelID: "micro", Slot: string(config.AuxSafety)}
	return NewSafetyBouncer(route, func() string { return "clean up the build" }, nil)
}

func TestGuardBouncerNoSkipsPromptWithoutCallback(t *testing.T) {
	guard := NewSecurityGuard()
	guard.SetMode(ModeManual)
	called := false
	guard.SetApprovalCallback(func(ApprovalRequest) ApprovalDecision { called = true; return ApprovalDeny })
	guard.SetSafetyBouncer(guardBouncer(&bouncerTestClient{content: "NO"}))

	allowed, reason := guard.AuthorizeExecution("run_terminal_command", true, "rm -rf build")
	if !allowed {
		t.Fatalf("confident NO should auto-execute: allowed=%v reason=%q", allowed, reason)
	}
	if called {
		t.Fatal("bouncer NO must not invoke the human prompt callback")
	}

	// No persistent grant: with the bouncer removed, the same call prompts again.
	guard.SetSafetyBouncer(nil)
	allowed, _ = guard.AuthorizeExecution("run_terminal_command", true, "rm -rf build")
	if allowed || !called {
		t.Fatalf("bouncer NO must not create a persistent grant: allowed=%v called=%v", allowed, called)
	}
}

func TestGuardBouncerYesPromptsHuman(t *testing.T) {
	guard := NewSecurityGuard()
	guard.SetMode(ModeManual)
	called := false
	guard.SetApprovalCallback(func(ApprovalRequest) ApprovalDecision { called = true; return ApprovalAllowOnce })
	guard.SetSafetyBouncer(guardBouncer(&bouncerTestClient{content: "YES"}))

	allowed, _ := guard.AuthorizeExecution("run_terminal_command", true, "rm -rf /")
	if !allowed || !called {
		t.Fatalf("YES should prompt the human: allowed=%v called=%v", allowed, called)
	}
}

func TestGuardHeadlessBouncerNoStillBlocked(t *testing.T) {
	guard := NewSecurityGuard()
	guard.SetMode(ModeManual)
	guard.SetNonInteractive(true)
	client := &bouncerTestClient{content: "NO"}
	guard.SetSafetyBouncer(guardBouncer(client))

	allowed, _ := guard.AuthorizeExecution("run_terminal_command", true, "rm -rf build")
	if allowed {
		t.Fatal("headless must fail closed even on a bouncer NO")
	}
	if client.calls != 0 {
		t.Fatalf("headless must not consult the bouncer: calls=%d", client.calls)
	}
}

func TestGuardBouncerNeverApprovesBlockedCall(t *testing.T) {
	guard := NewSecurityGuard()
	guard.SetMode(ModePlan) // PLAN blocks file edits regardless of the bouncer.
	client := &bouncerTestClient{content: "NO"}
	guard.SetSafetyBouncer(guardBouncer(client))

	allowed, _ := guard.AuthorizeExecution("write_file", true, "overwrite main.go")
	if allowed {
		t.Fatal("bouncer must never approve a call the guard blocked")
	}
	if client.calls != 0 {
		t.Fatalf("bouncer must not run in PLAN mode: calls=%d", client.calls)
	}
}

func TestGuardDoesNotConsultBouncerForAutoAuthorizedCalls(t *testing.T) {
	guard := NewSecurityGuard()
	guard.SetMode(ModeAuto)
	client := &bouncerTestClient{content: "NO"}
	guard.SetSafetyBouncer(guardBouncer(client))

	allowed, _ := guard.AuthorizeExecution("run_terminal_command", false, "git status")
	if !allowed {
		t.Fatal("read-only command should auto-authorize")
	}
	if client.calls != 0 {
		t.Fatalf("bouncer must not run for auto-authorized calls: calls=%d", client.calls)
	}
}
