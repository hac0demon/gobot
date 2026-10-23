package agent

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func writeHooksConfig(t *testing.T, project string, config HookConfig) {
	t.Helper()
	dir := filepath.Join(project, ".gobot")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "hooks.json"), b, 0600); err != nil {
		t.Fatal(err)
	}
}

func approvedHookSecurity() *SecurityGuard {
	guard := NewSecurityGuard()
	guard.SetApprovalCallback(func(ApprovalRequest) ApprovalDecision { return ApprovalAllowOnce })
	return guard
}

func hookTestProgram(t *testing.T, name string) string {
	t.Helper()
	path, err := exec.LookPath(name)
	if err != nil {
		t.Skipf("required helper %q unavailable: %v", name, err)
	}
	return path
}

func TestHooksDefaultOffWithoutConfiguration(t *testing.T) {
	project, session := t.TempDir(), t.TempDir()
	runner := NewHookRunner(project, session, nil)
	if err := runner.Run(context.Background(), "after_edit"); err != nil {
		t.Fatalf("missing hooks config should be a no-op: %v", err)
	}
	if _, err := os.Stat(filepath.Join(session, "hook_runs.jsonl")); !os.IsNotExist(err) {
		t.Fatalf("unexpected hook log: %v", err)
	}
}

func TestHookSuccessRecordsArgvCWDAndExit(t *testing.T) {
	project, session := t.TempDir(), t.TempDir()
	writeHooksConfig(t, project, HookConfig{Hooks: []HookDefinition{{Event: "after_edit", Command: []string{hookTestProgram(t, "pwd")}, CWD: ".", TimeoutSeconds: 5}}})
	runner := NewHookRunner(project, session, approvedHookSecurity())
	if err := runner.Run(context.Background(), "after_edit"); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(session, "hook_runs.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var record HookRunRecord
	if err := json.Unmarshal([]byte(strings.TrimSpace(string(b))), &record); err != nil {
		t.Fatal(err)
	}
	if record.ExitCode != 0 || record.CWD != project || !strings.Contains(record.Output, project) || len(record.Command) != 1 || record.Command[0] != hookTestProgram(t, "pwd") {
		t.Fatalf("incomplete run record: %#v", record)
	}
}

func TestHookFailureBlocksAndRecordsExit(t *testing.T) {
	project, session := t.TempDir(), t.TempDir()
	writeHooksConfig(t, project, HookConfig{Hooks: []HookDefinition{{Event: "before_complete", Command: []string{hookTestProgram(t, "false")}, TimeoutSeconds: 5}}})
	runner := NewHookRunner(project, session, approvedHookSecurity())
	err := runner.Run(context.Background(), "before_complete")
	if err == nil || !strings.Contains(err.Error(), "before_complete hook") {
		t.Fatalf("expected blocking hook error, got %v", err)
	}
	b, readErr := os.ReadFile(filepath.Join(session, "hook_runs.jsonl"))
	if readErr != nil {
		t.Fatal(readErr)
	}
	var record HookRunRecord
	if err := json.Unmarshal([]byte(strings.TrimSpace(string(b))), &record); err != nil {
		t.Fatal(err)
	}
	if record.ExitCode != 1 || record.Error == "" {
		t.Fatalf("failed hook outcome missing: %#v", record)
	}
}

func TestHookTimeoutKillsCommandAndLogsIt(t *testing.T) {
	project, session := t.TempDir(), t.TempDir()
	writeHooksConfig(t, project, HookConfig{Hooks: []HookDefinition{{Event: "after_edit", Command: []string{hookTestProgram(t, "sh"), "-c", "sleep 30 & wait"}, TimeoutSeconds: 1}}})
	runner := NewHookRunner(project, session, approvedHookSecurity())
	started := time.Now()
	err := runner.Run(context.Background(), "after_edit")
	if elapsed := time.Since(started); elapsed > 3*time.Second {
		t.Fatalf("timed out hook did not return promptly: %s", elapsed)
	}
	if err == nil || !strings.Contains(err.Error(), "failed") {
		t.Fatalf("expected timeout failure, got %v", err)
	}
	b, readErr := os.ReadFile(filepath.Join(session, "hook_runs.jsonl"))
	if readErr != nil {
		t.Fatal(readErr)
	}
	var record HookRunRecord
	if err := json.Unmarshal([]byte(strings.TrimSpace(string(b))), &record); err != nil {
		t.Fatal(err)
	}
	if !record.TimedOut {
		t.Fatalf("timeout not recorded: %#v", record)
	}
}

func TestHookAuthorizationFailsClosedWithoutApproval(t *testing.T) {
	project := t.TempDir()
	writeHooksConfig(t, project, HookConfig{Hooks: []HookDefinition{{Event: "before_complete", Command: []string{hookTestProgram(t, "true")}}}})
	guard := NewSecurityGuard()
	guard.SetNonInteractive(true)
	runner := NewHookRunner(project, t.TempDir(), guard)
	err := runner.Run(context.Background(), "before_complete")
	if err == nil || !strings.Contains(err.Error(), "security policy") {
		t.Fatalf("expected fail-closed authorization, got %v", err)
	}
}

func TestHookInvalidConfigurationDoesNotDisappearOnSecondRun(t *testing.T) {
	project := t.TempDir()
	if err := os.MkdirAll(filepath.Join(project, ".gobot"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(project, ".gobot", "hooks.json"), []byte(`{"hooks":[{"event":"unknown","command":["true"]}]}`), 0600); err != nil {
		t.Fatal(err)
	}
	runner := NewHookRunner(project, t.TempDir(), approvedHookSecurity())
	first := runner.Run(context.Background(), "unknown")
	second := runner.Run(context.Background(), "unknown")
	if first == nil || second == nil || !errors.Is(second, first) && second.Error() != first.Error() {
		t.Fatalf("invalid config result changed: %v then %v", first, second)
	}
}

func TestHookInvalidCWDBlocks(t *testing.T) {
	project := t.TempDir()
	writeHooksConfig(t, project, HookConfig{Hooks: []HookDefinition{{Event: "after_edit", Command: []string{hookTestProgram(t, "true")}, CWD: "missing"}}})
	runner := NewHookRunner(project, t.TempDir(), approvedHookSecurity())
	if err := runner.Run(context.Background(), "after_edit"); err == nil || !strings.Contains(err.Error(), "invalid cwd") {
		t.Fatalf("expected cwd failure, got %v", err)
	}
}
