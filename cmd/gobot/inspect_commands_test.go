package main

import (
	"bytes"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"gobot/pkg/agent"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func TestWriteBoundedPreservesUTF8AndIncludesTruncationMarkerWithinLimit(t *testing.T) {
	var output strings.Builder
	input := strings.Repeat("界🙂", 30)
	const limit = 37
	if err := writeBounded(&output, input, limit); err != nil {
		t.Fatal(err)
	}
	got := output.String()
	if !utf8.ValidString(got) || len(got) > limit || !strings.Contains(got, "[output truncated]") {
		t.Fatalf("bounded output is invalid or over limit: bytes=%d valid=%t output=%q", len(got), utf8.ValidString(got), got)
	}
}

func TestInspectCommandsContextPinsAndProfiles(t *testing.T) {
	workspace := t.TempDir()
	session := filepath.Join(workspace, ".session")
	if err := os.MkdirAll(session, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(workspace, "a file.go"), []byte("package x\nfunc f() {}\n"), 0600); err != nil {
		t.Fatal(err)
	}
	state, err := agent.NewSessionContextState(workspace, session, 2048)
	if err != nil {
		t.Fatal(err)
	}
	profiles, err := tools.NewToolProfileState(tools.ToolProfileFull, session)
	if err != nil {
		t.Fatal(err)
	}
	registry := tools.NewRegistry()
	registry.Register(&tools.ReadLocalFileTool{})
	commands := &inspectCommands{
		workspace: workspace, sessionID: "s1", model: "model-x", context: 8192,
		messages: &[]types.Message{{Role: "system", Content: "instructions"}, {Role: "user", Content: "inspect"}},
		registry: registry, profiles: profiles, contexts: state, metrics: &agent.SessionMetrics{},
	}
	var output bytes.Buffer
	if handled, err := commands.handleInput(`/pin @"a file.go":L1-L2`, &output); !handled || err != nil {
		t.Fatalf("pin: handled=%v err=%v", handled, err)
	}
	if got := state.Pins(); len(got) != 1 || got[0].Path != "a file.go" || got[0].StartLine != 1 || got[0].EndLine != 2 {
		t.Fatalf("unexpected pins: %#v", got)
	}
	output.Reset()
	if handled, err := commands.handleInput("/tools compact", &output); !handled || err != nil {
		t.Fatalf("compact: handled=%v err=%v", handled, err)
	}
	if profiles.Profile() != tools.ToolProfileCompact {
		t.Fatalf("profile = %q", profiles.Profile())
	}
	output.Reset()
	if handled, err := commands.handleInput("/context", &output); !handled || err != nil {
		t.Fatalf("context: handled=%v err=%v", handled, err)
	}
	if !strings.Contains(output.String(), `"estimated": true`) || !strings.Contains(output.String(), `"tool_schema_tokens"`) {
		t.Fatalf("context output is incomplete: %s", output.String())
	}
	output.Reset()
	if handled, err := commands.handleInput("/status", &output); !handled || err != nil {
		t.Fatalf("status: handled=%v err=%v", handled, err)
	}
	if len(output.String()) > maxInspectOutput+32 || !strings.Contains(output.String(), `"session_id": "s1"`) {
		t.Fatalf("status output is invalid or unbounded: %s", output.String())
	}
	output.Reset()
	if handled, err := commands.handleInput(`/unpin @"a file.go":L1-L2`, &output); !handled || err != nil {
		t.Fatalf("unpin: handled=%v err=%v", handled, err)
	}
	if got := state.Pins(); len(got) != 0 {
		t.Fatalf("pins remain after unpin: %#v", got)
	}
}

func TestInspectDiffSummarizesGitChanges(t *testing.T) {
	dir := t.TempDir()
	gitRun(t, dir, "init", "-q")
	gitRun(t, dir, "config", "user.email", "test@example.com")
	gitRun(t, dir, "config", "user.name", "Test")
	file := filepath.Join(dir, "tracked.txt")
	if err := os.WriteFile(file, []byte("before\n"), 0600); err != nil {
		t.Fatal(err)
	}
	gitRun(t, dir, "add", "tracked.txt")
	gitRun(t, dir, "commit", "-qm", "initial")
	if err := os.WriteFile(file, []byte("after\n"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "new.txt"), []byte("new\n"), 0600); err != nil {
		t.Fatal(err)
	}
	commands := &inspectCommands{workspace: dir}
	var output bytes.Buffer
	if handled, err := commands.handleInput("/diff", &output); !handled || err != nil {
		t.Fatalf("diff: handled=%v err=%v", handled, err)
	}
	for _, want := range []string{"Workspace changes", "Unstaged", "tracked.txt", "?? new.txt", "Checkpoint available:"} {
		if !strings.Contains(output.String(), want) {
			t.Fatalf("diff output missing %q: %s", want, output.String())
		}
	}
}

func gitRun(t *testing.T, dir string, args ...string) {
	t.Helper()
	cmd := exec.Command("git", args...)
	cmd.Dir = dir
	if output, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("git %s: %v: %s", strings.Join(args, " "), err, output)
	}
}
