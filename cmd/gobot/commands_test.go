package main

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gobot/pkg/agent"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func TestLoadProjectInstructionsCanonicalFileAndFallback(t *testing.T) {
	root := t.TempDir()
	previous, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(root); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(previous) })

	if err := os.WriteFile("AGENTS.md", []byte("canonical instructions"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile("AGENT.md", []byte("legacy instructions"), 0600); err != nil {
		t.Fatal(err)
	}
	loaded := loadProjectInstructions()
	if !strings.Contains(loaded, "canonical instructions") || strings.Contains(loaded, "legacy instructions") {
		t.Fatalf("canonical instructions not preferred: %q", loaded)
	}

	if err := os.Remove("AGENTS.md"); err != nil {
		t.Fatal(err)
	}
	loaded = loadProjectInstructions()
	if !strings.Contains(loaded, "legacy instructions") {
		t.Fatalf("legacy fallback not loaded: %q", loaded)
	}
	if _, err := os.Stat(filepath.Join(root, "AGENT.md")); err != nil {
		t.Fatal(err)
	}
}

func TestInitPromptTargetsCanonicalInstructionsFile(t *testing.T) {
	prompt := buildInitPrompt("- **read**: reads files", "./main.go")
	if !strings.Contains(prompt, "generate a production-grade AGENTS.md file") || !strings.Contains(prompt, "Generate an AGENTS.md document") {
		t.Fatalf("init prompt does not target AGENTS.md: %q", prompt)
	}
	if strings.Contains(prompt, "AGENT.md") {
		t.Fatalf("init prompt still references legacy AGENT.md: %q", prompt)
	}
	if !strings.Contains(prompt, "- **read**: reads files") || !strings.Contains(prompt, "./main.go") {
		t.Fatalf("init prompt omitted supplied workspace context: %q", prompt)
	}
}

type initTestLLMClient struct{ content string }

func (c initTestLLMClient) CallLLM(context.Context, types.ChatRequest) (*types.ChatResponse, error) {
	return &types.ChatResponse{Choices: []types.ChatChoice{{Message: types.Message{Role: "assistant", Content: c.content}}}}, nil
}

func TestInitCommandFailsClosedInPlanMode(t *testing.T) {
	root := t.TempDir()
	previous, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(root); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(previous) })

	guard := agent.NewSecurityGuard()
	guard.SetMode(agent.ModePlan)
	guard.SetNonInteractive(true)
	messages := []types.Message{}
	handleInitCommand(context.Background(), initTestLLMClient{content: "# AGENTS"}, "mock-model",
		tools.NewRegistry(), guard, nil, &messages, 8192, types.RequestIdentity{SessionID: "init-plan"}, nil)

	if _, err := os.Stat(filepath.Join(root, "AGENTS.md")); !os.IsNotExist(err) {
		t.Fatalf("plan mode /init wrote AGENTS.md despite the read-only guard: err=%v", err)
	}
}

func TestInitCommandWritesThroughGuardAndRunsAfterEditHooks(t *testing.T) {
	root := t.TempDir()
	previous, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(root); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(previous) })

	marker := filepath.Join(root, "hook-marker")
	hooksDir := filepath.Join(root, ".gobot")
	if err := os.MkdirAll(hooksDir, 0700); err != nil {
		t.Fatal(err)
	}
	hookConfig := fmt.Sprintf(`{"hooks":[{"event":"after_edit","command":["/usr/bin/touch","%s"],"cwd":".","timeout_seconds":5}]}`, marker)
	if err := os.WriteFile(filepath.Join(hooksDir, "hooks.json"), []byte(hookConfig), 0600); err != nil {
		t.Fatal(err)
	}
	sessionDir := filepath.Join(root, ".gobot", "sessions", "init")
	if err := os.MkdirAll(sessionDir, 0700); err != nil {
		t.Fatal(err)
	}

	guard := agent.NewSecurityGuard()
	guard.SetMode(agent.ModeAcceptEdits)
	guard.SetApprovalCallback(func(agent.ApprovalRequest) agent.ApprovalDecision { return agent.ApprovalAllowOnce })
	hooks := agent.NewHookRunner(root, sessionDir, guard)

	messages := []types.Message{}
	handleInitCommand(context.Background(), initTestLLMClient{content: "# Generated AGENTS"}, "mock-model",
		tools.NewRegistry(), guard, nil, &messages, 8192, types.RequestIdentity{SessionID: "init-ok"}, hooks)

	written, err := os.ReadFile(filepath.Join(root, "AGENTS.md"))
	if err != nil {
		t.Fatalf("accept-edits /init did not write AGENTS.md: %v", err)
	}
	if !strings.Contains(string(written), "Generated AGENTS") {
		t.Fatalf("AGENTS.md content missing: %q", written)
	}
	if _, err := os.Stat(marker); err != nil {
		t.Fatalf("after_edit hook did not run after the /init write: %v", err)
	}
}

func TestCollectInitTreeSkipsHeavyDirs(t *testing.T) {
	root := t.TempDir()
	heavy := []string{".git", "node_modules", "sessions", "vendor", "target", "dist", "bin"}
	for _, name := range heavy {
		if err := os.MkdirAll(filepath.Join(root, name), 0700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(root, name, "junk.txt"), []byte("junk"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(root, "main.go"), []byte("package main"), 0600); err != nil {
		t.Fatal(err)
	}
	tree, truncated := collectInitTree(root)
	if truncated {
		t.Fatal("a small tree must not truncate")
	}
	if !strings.Contains(tree, "main.go") {
		t.Fatalf("kept file missing from tree: %q", tree)
	}
	for _, name := range heavy {
		if strings.Contains(tree, filepath.Join(root, name)) {
			t.Fatalf("tree must skip heavy dir %s: %q", name, tree)
		}
	}
}

func TestCollectInitTreeBoundsWalk(t *testing.T) {
	root := t.TempDir()
	// Create more entries than the cap so the walk must stop and report truncation.
	for i := 0; i < initTreeMaxEntries+50; i++ {
		if err := os.WriteFile(filepath.Join(root, fmt.Sprintf("f%05d.go", i)), []byte("x"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	tree, truncated := collectInitTree(root)
	if !truncated {
		t.Fatal("a tree larger than the entry cap must report truncation")
	}
	lines := strings.Split(strings.TrimRight(tree, "\n"), "\n")
	if len(lines) > initTreeMaxEntries {
		t.Fatalf("tree kept %d entries, exceeding the %d cap", len(lines), initTreeMaxEntries)
	}
	if len(tree) > initTreeMaxBytes {
		t.Fatalf("tree text exceeded the %d-byte budget", initTreeMaxBytes)
	}
}
