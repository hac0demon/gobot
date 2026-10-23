package agent

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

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
