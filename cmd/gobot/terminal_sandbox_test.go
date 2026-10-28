package main

import (
	"io"
	"os"
	"strings"
	"testing"

	"gobot/pkg/agent"
	"gobot/pkg/config"
)

func TestAutoDetectedDirectCommandRunsInsideConfiguredSandbox(t *testing.T) {
	workspace, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	sandbox, err := newShellSandbox(config.ShellSandboxConfig{Enabled: true}, workspace)
	if err != nil {
		t.Skipf("macOS shell sandbox unavailable: %v", err)
	}

	readEnd, writeEnd, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	originalStdout := os.Stdout
	os.Stdout = writeEnd
	defer func() { os.Stdout = originalStdout }()

	if !tryDirectExecutionWithSandbox("pwd", agent.NewSecurityGuard(), sandbox) {
		_ = writeEnd.Close()
		t.Fatal("auto-detected pwd command was not handled")
	}
	if err := writeEnd.Close(); err != nil {
		t.Fatal(err)
	}
	output, err := io.ReadAll(readEnd)
	if err != nil {
		t.Fatal(err)
	}
	_ = readEnd.Close()
	if !strings.Contains(string(output), sandbox.WorkspaceRoot()) {
		t.Fatalf("sandboxed pwd output %q does not include workspace %q", output, sandbox.WorkspaceRoot())
	}
}
