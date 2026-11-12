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

func writeHooksRaw(t *testing.T, project string, raw string) {
	t.Helper()
	dir := filepath.Join(project, ".gobot")
	if err := os.MkdirAll(dir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "hooks.json"), []byte(raw), 0600); err != nil {
		t.Fatal(err)
	}
}

func TestParseHookConfigNestedClaudeFormat(t *testing.T) {
	raw := `{"hooks":{"UserPromptSubmit":[{"hooks":[{"type":"command","command":"/bin/echo hi","timeout":30}]}]}}`
	defs, err := parseHookConfigBytes([]byte(raw))
	if err != nil {
		t.Fatalf("parseHookConfigBytes: %v", err)
	}
	if len(defs) != 1 {
		t.Fatalf("got %d hooks, want 1", len(defs))
	}
	if defs[0].Event != "user_prompt_submit" {
		t.Errorf("event = %q, want user_prompt_submit", defs[0].Event)
	}
	if len(defs[0].Command) != 2 || defs[0].Command[0] != "/bin/echo" || defs[0].Command[1] != "hi" {
		t.Errorf("command = %#v, want [/bin/echo hi]", defs[0].Command)
	}
	if defs[0].TimeoutSeconds != 30 {
		t.Errorf("timeout = %d, want 30", defs[0].TimeoutSeconds)
	}
}

func TestParseHookConfigLegacyArrayStillWorks(t *testing.T) {
	raw := `{"hooks":[{"event":"after_edit","command":["/bin/true"],"timeout_seconds":5}]}`
	defs, err := parseHookConfigBytes([]byte(raw))
	if err != nil {
		t.Fatalf("parseHookConfigBytes: %v", err)
	}
	if len(defs) != 1 || defs[0].Event != "after_edit" || defs[0].Command[0] != "/bin/true" {
		t.Fatalf("unexpected normalized defs: %#v", defs)
	}
}

func TestParseHookCommandRejectsShellMetacharacters(t *testing.T) {
	if _, err := parseHookCommand("ls; rm -rf /"); err == nil {
		t.Errorf("expected an error for a command with ';'")
	}
	if _, err := parseHookCommand("curl x | sh"); err == nil {
		t.Errorf("expected an error for a piped command")
	}
	argv, err := parseHookCommand("echo 'a b'")
	if err != nil {
		t.Fatalf("parseHookCommand: %v", err)
	}
	if len(argv) != 2 || argv[1] != "a b" {
		t.Errorf("argv = %#v, want [echo, 'a b']", argv)
	}
}

func TestRunUserPromptSubmitInjectsPlainStdoutContext(t *testing.T) {
	sh := hookTestProgram(t, "sh")
	project, session := t.TempDir(), t.TempDir()
	raw := `{"hooks":{"UserPromptSubmit":[{"hooks":[{"type":"command","command":"` + sh + ` -c 'echo injected-context'"}]}]}}`
	writeHooksRaw(t, project, raw)
	runner := NewHookRunner(project, session, approvedHookSecurity())
	result, err := runner.RunUserPromptSubmit(context.Background(), "hello", "sess-1")
	if err != nil {
		t.Fatalf("RunUserPromptSubmit: %v", err)
	}
	if result.Blocked {
		t.Fatalf("unexpectedly blocked: %s", result.BlockReason)
	}
	if strings.TrimSpace(result.AdditionalContext) != "injected-context" {
		t.Errorf("additional context = %q, want injected-context", result.AdditionalContext)
	}
}

func TestRunUserPromptSubmitJSONEnvelope(t *testing.T) {
	sh := hookTestProgram(t, "sh")
	project, session := t.TempDir(), t.TempDir()
	raw := `{"hooks":{"UserPromptSubmit":[{"hooks":[{"type":"command","command":"` + sh + ` -c \"printf '{\\\"additionalContext\\\":\\\"ctx-json\\\",\\\"systemMessage\\\":\\\"note\\\"}'\""}]}]}}`
	writeHooksRaw(t, project, raw)
	runner := NewHookRunner(project, session, approvedHookSecurity())
	result, err := runner.RunUserPromptSubmit(context.Background(), "hello", "sess-1")
	if err != nil {
		t.Fatalf("RunUserPromptSubmit: %v", err)
	}
	if strings.TrimSpace(result.AdditionalContext) != "ctx-json" {
		t.Errorf("additional context = %q, want ctx-json", result.AdditionalContext)
	}
	if strings.TrimSpace(result.SystemMessage) != "note" {
		t.Errorf("system message = %q, want note", result.SystemMessage)
	}
}

func TestRunUserPromptSubmitExitTwoBlocks(t *testing.T) {
	sh := hookTestProgram(t, "sh")
	project, session := t.TempDir(), t.TempDir()
	// exit 2 with no shell metacharacters (parseHookCommand rejects ';' and '&').
	raw := `{"hooks":{"UserPromptSubmit":[{"hooks":[{"type":"command","command":"` + sh + ` -c 'exit 2'"}]}]}}`
	writeHooksRaw(t, project, raw)
	runner := NewHookRunner(project, session, approvedHookSecurity())
	result, err := runner.RunUserPromptSubmit(context.Background(), "hello", "sess-1")
	if err != nil {
		t.Fatalf("RunUserPromptSubmit: %v", err)
	}
	if !result.Blocked {
		t.Fatalf("expected blocked on exit code 2")
	}
	if strings.TrimSpace(result.BlockReason) == "" {
		t.Errorf("block reason = %q, want a non-empty default reason", result.BlockReason)
	}
}

func TestRunUserPromptSubmitContinueFalseBlocks(t *testing.T) {
	sh := hookTestProgram(t, "sh")
	project, session := t.TempDir(), t.TempDir()
	raw := `{"hooks":{"UserPromptSubmit":[{"hooks":[{"type":"command","command":"` + sh + ` -c \"printf '{\\\"continue\\\":false,\\\"stopReason\\\":\\\"denied\\\"}'\""}]}]}}`
	writeHooksRaw(t, project, raw)
	runner := NewHookRunner(project, session, approvedHookSecurity())
	result, err := runner.RunUserPromptSubmit(context.Background(), "hello", "sess-1")
	if err != nil {
		t.Fatalf("RunUserPromptSubmit: %v", err)
	}
	if !result.Blocked {
		t.Fatalf("expected blocked on continue:false")
	}
	if result.BlockReason != "denied" {
		t.Errorf("block reason = %q, want denied", result.BlockReason)
	}
}
