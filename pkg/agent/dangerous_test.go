package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
)

func TestAuthorizeExecutionContextCancelsApprovalWithoutGranting(t *testing.T) {
	guard := NewSecurityGuard()
	guard.SetMode(ModeManual)
	ctx, cancel := context.WithCancel(context.Background())
	callbacks := 0
	guard.SetApprovalCallback(func(request ApprovalRequest) ApprovalDecision {
		callbacks++
		if callbacks == 1 && request.Context != ctx {
			t.Errorf("approval request context = %v, want operation context", request.Context)
		}
		if callbacks == 1 {
			cancel()
			return ApprovalAllowSession
		}
		return ApprovalDeny
	})
	if allowed, _ := guard.AuthorizeExecutionContext(ctx, "write_file", true, "target.txt"); allowed {
		t.Fatal("canceled approval was granted")
	}
	if allowed, _ := guard.AuthorizeExecutionContext(context.Background(), "write_file", true, "target.txt"); allowed || callbacks != 2 {
		t.Fatalf("canceled approval created a reusable grant: allowed=%v callbacks=%d", allowed, callbacks)
	}
}

func TestSecurityGuardModeCanCycleDuringAuthorization(t *testing.T) {
	guard := NewSecurityGuard()
	guard.SetApprovalCallback(func(request ApprovalRequest) ApprovalDecision {
		if request.Mode < ModeAuto || request.Mode > ModeManual {
			t.Errorf("approval request captured invalid mode %v", request.Mode)
		}
		return ApprovalAllowOnce
	})
	var workers sync.WaitGroup
	workers.Add(2)
	go func() {
		defer workers.Done()
		for i := 0; i < 2000; i++ {
			guard.CycleMode()
		}
	}()
	go func() {
		defer workers.Done()
		for i := 0; i < 2000; i++ {
			guard.AuthorizeExecution("write_file", true, "target.txt")
			_ = guard.GetMode()
		}
	}()
	workers.Wait()
}

func TestShellJobStartUsesTerminalCommandPolicy(t *testing.T) {
	const command = "rm -rf ./danger-zone"
	guard := NewSecurityGuard()
	guard.SetMode(ModeAuto)
	var approval ApprovalRequest
	guard.SetApprovalCallback(func(request ApprovalRequest) ApprovalDecision {
		approval = request
		return ApprovalAllowOnce
	})
	args, _ := json.Marshal(map[string]string{"command": command})
	if got := extractToolDetail("shell_job_start", args); got != command {
		t.Fatalf("shell_job_start detail = %q, want exact command %q", got, command)
	}
	if allowed, _ := guard.AuthorizeExecution("shell_job_start", true, command); !allowed {
		t.Fatal("explicit one-time approval should authorize the job")
	}
	if approval.ToolName != "shell_job_start" || approval.Detail != command || approval.SafeguardReason == "" {
		t.Fatalf("approval did not include exact shell command/safeguard: %+v", approval)
	}
}

func TestPlanModeAllowsReadOnlyShellJobAndBlocksMutation(t *testing.T) {
	guard := NewSecurityGuard()
	guard.SetMode(ModePlan)
	called := false
	guard.SetApprovalCallback(func(ApprovalRequest) ApprovalDecision {
		called = true
		return ApprovalAllowOnce
	})
	if allowed, reason := guard.AuthorizeExecution("shell_job_start", true, "git status --short"); !allowed {
		t.Fatalf("read-only shell job blocked in plan mode: %s", reason)
	}
	if allowed, _ := guard.AuthorizeExecution("shell_job_start", true, "touch marker"); allowed {
		t.Fatal("mutating shell job allowed in plan mode")
	}
	if called {
		t.Fatal("plan mode should block a mutating command without an approval callback")
	}
}

func TestApplyPatchFollowsAcceptEditsMode(t *testing.T) {
	guard := NewSecurityGuard()
	guard.SetMode(ModeAcceptEdits)
	guard.SetApprovalCallback(func(ApprovalRequest) ApprovalDecision {
		t.Fatal("apply_patch should not prompt in accept-edits mode")
		return ApprovalDeny
	})
	if allowed, reason := guard.AuthorizeExecution("apply_patch", true, "patch contents"); !allowed {
		t.Fatalf("apply_patch blocked in accept-edits mode: %s", reason)
	}
}

func TestIsSafeReadCommandConservativeClassification(t *testing.T) {
	allowed := []string{
		"ls -la", "cat README.md", "grep -n TODO pkg/agent", "find . -type f",
		"git status --short", "git log -n5 --oneline", "git diff --cached -- file.go",
		"git branch --list", "git tag --list", "git remote -v",
	}
	for _, command := range allowed {
		t.Run("allow/"+strings.ReplaceAll(command, " ", "_"), func(t *testing.T) {
			if !IsSafeReadCommand(command) {
				t.Errorf("IsSafeReadCommand(%q)=false, want true", command)
			}
		})
	}
	rejected := []string{
		"cat README.md; touch marker", "cat README.md && touch marker", "cat $(touch marker)",
		"find . -exec touch marker \\;", "find . -delete", "find . -execdir rm -f {} \\;",
		"git branch new-branch", "git branch -D old-branch", "git tag v1.2.3",
		"git tag -d v1.2.3", "git diff --output=patch.txt", "git diff --output patch.txt",
		"git diff --ext-diff", "git diff --ext-diff=tool", "git diff --textconv=tool",
		"git -c core.pager=touch status", "git remote add origin url", "git help -w status",
		"file -C magic.mgc",
		"/tmp/ls -la", "ls -la | cat", "echo safe > output.txt", "cat `touch marker`",
	}
	for _, command := range rejected {
		t.Run("reject/"+strings.ReplaceAll(command, " ", "_"), func(t *testing.T) {
			if IsSafeReadCommand(command) {
				t.Errorf("IsSafeReadCommand(%q)=true, want false", command)
			}
		})
	}
}

func newSecurityGuardForTest(mode OperatingMode) *SecurityGuard {
	return &SecurityGuard{
		mode: mode, sessionAllowed: make(map[string]bool), projectAllowed: make(map[string]bool),
		whitelistFile: filepath.Join(os.TempDir(), "gobot-security-test-whitelist.json"),
	}
}

func TestPlanModeReadOnlyRestrictionsPrecedeGrants(t *testing.T) {
	guard := newSecurityGuardForTest(ModePlan)
	guard.sessionAllowed["run_terminal_command:rm -rf /tmp/example"] = true
	guard.projectAllowed["modify_file_regex"] = true
	guard.projectAllowed["git_commit"] = true
	if allowed, reason := guard.AuthorizeExecution("run_terminal_command", true, "rm -rf /tmp/example"); allowed || reason == "" {
		t.Fatalf("mutating terminal command allowed in plan mode: reason=%q", reason)
	}
	if allowed, reason := guard.AuthorizeExecution("modify_file_regex", false, "file edit"); allowed || reason == "" {
		t.Fatalf("mutating typed tool allowed in plan mode: reason=%q", reason)
	}
	if allowed, reason := guard.AuthorizeExecution("git_commit", true, "commit message"); allowed || reason == "" {
		t.Fatalf("git commit allowed in plan mode: reason=%q", reason)
	}
	if allowed, reason := guard.AuthorizeExecution("run_terminal_command", true, "git status --short"); !allowed || reason != "" {
		t.Fatalf("read-only command denied in plan mode: allowed=%t reason=%q", allowed, reason)
	}
}

func TestTerminalPermissionsAreExactAndScoped(t *testing.T) {
	guard := newSecurityGuardForTest(ModeManual)
	first := "go test ./pkg/agent"
	guard.sessionAllowed["run_terminal_command:"+first] = true
	guard.sessionAllowed["run_terminal_command"] = true
	guard.sessionAllowed["run_terminal_command:go"] = true
	guard.SetNonInteractive(true)
	if allowed, reason := guard.AuthorizeExecution("run_terminal_command", true, first); !allowed || reason != "" {
		t.Fatalf("exact session permission denied: allowed=%t reason=%q", allowed, reason)
	}
	if allowed, _ := guard.AuthorizeExecution("run_terminal_command", true, "go test ./pkg/tools"); allowed {
		t.Fatal("session permission for one command granted a different command")
	}
}

func TestDangerousTypedToolRequiresApproval(t *testing.T) {
	guard := newSecurityGuardForTest(ModeAcceptEdits)
	guard.SetNonInteractive(true)
	if allowed, reason := guard.AuthorizeExecution("git_commit", true, "commit message"); allowed || !strings.Contains(reason, "non-interactive") {
		t.Fatalf("git commit authorization=(%t,%q), want fail closed", allowed, reason)
	}
}

func TestAcceptEditsAllowsTypedFileEditsButPromptsForCommit(t *testing.T) {
	guard := newSecurityGuardForTest(ModeAcceptEdits)
	guard.SetNonInteractive(true)
	for _, toolName := range []string{"write_file", "code_editor", "batch_write_files"} {
		if allowed, reason := guard.AuthorizeExecution(toolName, true, "edit details"); !allowed || reason != "" {
			t.Errorf("%s authorization=(%t,%q), want auto-approved edit", toolName, allowed, reason)
		}
	}
	if allowed, reason := guard.AuthorizeExecution("git_commit", true, "commit message"); allowed || !strings.Contains(reason, "non-interactive") {
		t.Fatalf("git commit authorization=(%t,%q), want approval denial", allowed, reason)
	}
}

func TestProjectCommandPermissionPersistsExactly(t *testing.T) {
	guard := newSecurityGuardForTest(ModeManual)
	guard.whitelistFile = filepath.Join(t.TempDir(), ".gobot", "whitelist.json")
	guard.SetApprovalCallback(func(ApprovalRequest) ApprovalDecision { return ApprovalAllowProject })
	command := "go test ./pkg/agent"
	if allowed, reason := guard.AuthorizeExecution("run_terminal_command", true, command); !allowed || reason != "" {
		t.Fatalf("approval callback denied command: allowed=%t reason=%q", allowed, reason)
	}
	reloaded := newSecurityGuardForTest(ModeManual)
	reloaded.whitelistFile = guard.whitelistFile
	reloaded.loadProjectWhitelist()
	reloaded.SetNonInteractive(true)
	if allowed, reason := reloaded.AuthorizeExecution("run_terminal_command", true, command); !allowed || reason != "" {
		t.Fatalf("persisted exact command grant denied: allowed=%t reason=%q", allowed, reason)
	}
	if allowed, _ := reloaded.AuthorizeExecution("run_terminal_command", true, "go test ./pkg/tools"); allowed {
		t.Fatal("project grant for one command authorized a different command")
	}
}

func TestApprovalDefaultsFailClosedOnNoninteractiveAndEOF(t *testing.T) {
	t.Run("noninteractive", func(t *testing.T) {
		guard := newSecurityGuardForTest(ModeManual)
		guard.SetNonInteractive(true)
		if allowed, reason := guard.AuthorizeExecution("run_terminal_command", true, "go test ./..."); allowed || !strings.Contains(reason, "non-interactive") {
			t.Fatalf("authorization=(%t,%q), want fail closed", allowed, reason)
		}
	})
	t.Run("eof", func(t *testing.T) {
		readEnd, writeEnd, err := os.Pipe()
		if err != nil {
			t.Fatal(err)
		}
		_ = writeEnd.Close()
		previous := os.Stdin
		os.Stdin = readEnd
		defer func() {
			os.Stdin = previous
			_ = readEnd.Close()
		}()
		guard := newSecurityGuardForTest(ModeManual)
		if allowed, reason := guard.AuthorizeExecution("run_terminal_command", true, "go test ./..."); allowed || !strings.Contains(reason, "approval was not received") {
			t.Fatalf("authorization=(%t,%q), want EOF denial", allowed, reason)
		}
	})
}

func TestPlanModeFailsClosedForUnclassifiedAndUntrustedTools(t *testing.T) {
	guard := newSecurityGuardForTest(ModePlan)
	for _, name := range []string{"write_file", "batch_write_files", "apply_patch", "code_editor", "modify_file_regex"} {
		if allowed, _ := guard.AuthorizeExecution(name, false, "x"); allowed {
			t.Fatalf("%s allowed in PLAN mode despite IsDangerous=false", name)
		}
	}
	if allowed, _ := guard.AuthorizeExecution("third_party_mcp_tool", false, "{}"); allowed {
		t.Fatal("unclassified tool allowed in PLAN mode; plan mode must fail closed")
	}
	if allowed, reason := guard.AuthorizeExecution("read_local_file", false, "file"); !allowed || reason != "" {
		t.Fatalf("classified read-only tool blocked: allowed=%t reason=%q", allowed, reason)
	}
	if allowed, _ := guard.AuthorizeExecution("ask_user", false, "q"); !allowed {
		t.Fatal("ask_user blocked in PLAN mode")
	}
}

func TestValidateCommandCatchesPathedExecutablesAndTightRedirects(t *testing.T) {
	guard := NewSecurityGuard()
	for _, command := range []string{"/bin/rm -rf /tmp/x", "/usr/bin/mv a b", "echo x>/etc/y", "echo x > /etc/y", "echo x>>/etc/z"} {
		if safe, _ := guard.ValidateCommand(command); safe {
			t.Errorf("ValidateCommand(%q)=safe, want blocked", command)
		}
	}
	for _, command := range []string{"ls -la", "go test ./pkg/agent", "echo x > ./out.txt"} {
		if safe, reason := guard.ValidateCommand(command); !safe {
			t.Errorf("ValidateCommand(%q) blocked: %s", command, reason)
		}
	}
}

func TestTruncateStringIsRuneSafeAndHandlesTinyLimits(t *testing.T) {
	if got := TruncateString("héllo wörld", 6); got != "hél..." {
		t.Fatalf("rune truncation=%q, want hél...", got)
	}
	if got := TruncateString("日本語テキスト", 2); got != "日本" {
		t.Fatalf("tiny limit truncation=%q, want 日本 without panic", got)
	}
	if got := TruncateString("abc", 0); got != "" {
		t.Fatalf("zero limit truncation=%q, want empty", got)
	}
	if got := TruncateString("日本語", 3); got != "日本語" {
		t.Fatalf("exact fit truncation=%q, want unchanged", got)
	}
}

func TestCycleModeFollowsOperatingModesSlice(t *testing.T) {
	guard := NewSecurityGuard()
	for step, want := range []OperatingMode{ModeAcceptEdits, ModePlan, ModeManual, ModeAuto} {
		if got := guard.CycleMode(); got != want {
			t.Fatalf("cycle step %d = %v, want %v", step, got, want)
		}
	}
}

func TestSecurityGuardConcurrentAuthorizationIsRaceClean(t *testing.T) {
	guard := newSecurityGuardForTest(ModeManual)
	guard.SetApprovalCallback(func(ApprovalRequest) ApprovalDecision { return ApprovalAllowSession })
	var workers sync.WaitGroup
	workers.Add(8)
	for worker := 0; worker < 8; worker++ {
		go func(worker int) {
			defer workers.Done()
			for round := 0; round < 25; round++ {
				detail := fmt.Sprintf("op-%d-%d", worker, round)
				if allowed, reason := guard.AuthorizeExecutionContext(context.Background(), fmt.Sprintf("tool-%d", worker%3), true, detail); !allowed {
					t.Errorf("concurrent authorization denied: %s", reason)
					return
				}
			}
			guard.SetNonInteractive(worker%2 == 0)
			_ = guard.IsNonInteractive()
			_ = guard.GetMode()
		}(worker)
	}
	workers.Wait()
}
