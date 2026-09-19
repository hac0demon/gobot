package agent

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"gobot/pkg/types"
)

func TestEnrichPromptWithFileContext_DirectoryBundling(t *testing.T) {
	tmpDir := t.TempDir()
	origWd, _ := os.Getwd()
	_ = os.Chdir(tmpDir)
	defer func() { _ = os.Chdir(origWd) }()

	// Create test structure:
	// target/manifests/ (2 yaml files)
	// bazel-out/manifests/ (5 yaml files - SHOULD BE IGNORED)
	// other/manifests/ (1 yaml file - SHOULD BE IGNORED)
	targetDir := filepath.Join("platform", "helm-charts", "vmsp", "nwf-upgrade-plugin", "manifests")
	_ = os.MkdirAll(targetDir, 0755)
	_ = os.WriteFile(filepath.Join(targetDir, "package.yaml"), []byte("kind: Package"), 0644)
	_ = os.WriteFile(filepath.Join(targetDir, "version.yaml"), []byte("version: 1.0"), 0644)

	bazelDir := filepath.Join("bazel-out", "manifests")
	_ = os.MkdirAll(bazelDir, 0755)
	for i := 0; i < 5; i++ {
		_ = os.WriteFile(filepath.Join(bazelDir, fmt.Sprintf("gen%d.yaml", i)), []byte("generated"), 0644)
	}

	otherDir := filepath.Join("other", "manifests")
	_ = os.MkdirAll(otherDir, 0755)
	_ = os.WriteFile(filepath.Join(otherDir, "wrong.yaml"), []byte("wrong"), 0644)

	ctx := context.Background()

	t.Run("Exact Directory Match Bundles Only Target Files", func(t *testing.T) {
		prompt := "Look at platform/helm-charts/vmsp/nwf-upgrade-plugin/manifests for changes"
		enriched := EnrichPromptWithFileContext(ctx, nil, prompt)

		if !strings.Contains(enriched, "[ATTACHED PACKAGE BUNDLE: platform/helm-charts/vmsp/nwf-upgrade-plugin/manifests (2 files,") {
			t.Errorf("expected bundle for targetDir with 2 files, got:\n%s", enriched)
		}
		if strings.Contains(enriched, "gen0.yaml") || strings.Contains(enriched, "wrong.yaml") {
			t.Errorf("auto-context leaked files from ignored/unrelated directories:\n%s", enriched)
		}
	})

	t.Run("Fallback Matching Suffix Verification", func(t *testing.T) {
		// Prompt referencing partial path that doesn't exist directly via os.Stat from CWD
		prompt := "Look at vmsp/nwf-upgrade-plugin/manifests"
		enriched := EnrichPromptWithFileContext(ctx, nil, prompt)

		if !strings.Contains(enriched, "package.yaml") || !strings.Contains(enriched, "version.yaml") {
			t.Errorf("fallback suffix matching failed to locate target manifests:\n%s", enriched)
		}
	})
}

func TestFormatSessionResumePreview(t *testing.T) {
	messages := []types.Message{
		{Role: "system", Content: "System prompt... (should be hidden)"},
		{Role: "user", Content: "Look at this file.\n\n[ATTACHED PACKAGE BUNDLE: platform/nps (10 files)]\n```go\nfoo\n```"},
		{Role: "assistant", Content: "I will read it now.", ToolCalls: []types.ToolCall{
			{Function: types.ToolCallFunction{Name: "read_files_batch", Arguments: `{"filepaths":["foo.go"]}`}},
		}},
		{Role: "tool", Content: "package foo\nfunc main() {\nfmt.Println(\"hello\")\n}"},
		{Role: "user", Content: "[SYSTEM WARNING] Tool failed. Try again."},
	}

	out := FormatSessionResumePreview(messages, 10)

	// 1. Assert System prompt is excluded
	if strings.Contains(out, "System prompt") {
		t.Errorf("failed to exclude system prompt from transcript")
	}

	// 2. Assert User messages are included and auto-context bloat is successfully stripped
	if !strings.Contains(out, "Look at this file.") {
		t.Errorf("missing user content")
	}
	if strings.Contains(out, "[ATTACHED PACKAGE") {
		t.Errorf("failed to strip attached context bloat from user prompt")
	}
	if !strings.Contains(out, "[... Attached Context Omitted ...]") {
		t.Errorf("missing omit marker for stripped context")
	}

	// 3. Assert Assistant / Tool Calls / Tool Results format correctly
	if !strings.Contains(out, "I will read it now.") {
		t.Errorf("missing assistant text content")
	}
	if !strings.Contains(out, "read_files_batch") {
		t.Errorf("missing tool execution tag")
	}
	if !strings.Contains(out, "package foo ... [Output Truncated]") {
		t.Errorf("failed to truncate multiline tool output to a single line preview")
	}

	// 4. Assert distinct styling for System Warnings
	// (Check for the emoji prefix and ensure it wasn't formatted as a standard User message)
	if !strings.Contains(out, "⚙️  System:") {
		t.Errorf("failed to format [SYSTEM WARNING] with the System emoji prefix")
	}
	if strings.Contains(out, "🧑 User: [SYSTEM WARNING]") {
		t.Errorf("System warning was incorrectly formatted as a standard user message")
	}
}
