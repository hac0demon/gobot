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
		prompt := "Look at vmsp/nwf-upgrade-plugin/manifests"
		enriched := EnrichPromptWithFileContext(ctx, nil, prompt)

		if !strings.Contains(enriched, "package.yaml") || !strings.Contains(enriched, "version.yaml") {
			t.Errorf("fallback suffix matching failed to locate target manifests:\n%s", enriched)
		}
	})
}

func TestEnrichPromptWithFileContext_NoFalsePositiveDirectories(t *testing.T) {
	tmpDir := t.TempDir()
	origWd, _ := os.Getwd()
	_ = os.Chdir(tmpDir)
	defer func() { _ = os.Chdir(origWd) }()

	// Create directories that match common English words
	_ = os.MkdirAll(filepath.Join("controller", "ccp", "script", "fjp_common_pool_issue"), 0755)
	_ = os.WriteFile(filepath.Join("controller", "ccp", "script", "fjp_common_pool_issue", "script.sh"), []byte("echo test"), 0644)

	_ = os.MkdirAll(filepath.Join("cluster-boot-manager", "cbm", "src", "test", "java", "com", "vmware", "nsx", "cbm", "object"), 0755)
	_ = os.WriteFile(filepath.Join("cluster-boot-manager", "cbm", "src", "test", "java", "com", "vmware", "nsx", "cbm", "object", "Dto.java"), []byte("package dto;"), 0644)

	ctx := context.Background()

	// Prompt contains words "issue" and "object", but NO slashes in those words
	prompt := "Fix this issue: Bad casts of object references in the application."
	enriched := EnrichPromptWithFileContext(ctx, nil, prompt)

	if strings.Contains(enriched, "fjp_common_pool_issue") {
		t.Errorf("single word 'issue' incorrectly triggered directory bundle:\n%s", enriched)
	}
	if strings.Contains(enriched, "cbm/object") {
		t.Errorf("single word 'object' incorrectly triggered directory bundle:\n%s", enriched)
	}
}

func TestEnrichPromptWithFileContext_XMLTagParsing(t *testing.T) {
	tmpDir := t.TempDir()
	origWd, _ := os.Getwd()
	_ = os.Chdir(tmpDir)
	defer func() { _ = os.Chdir(origWd) }()

	subDir := filepath.Join("mp", "policy", "model")
	_ = os.MkdirAll(subDir, 0755)
	filePath := filepath.Join(subDir, "PolicyResource.java")
	_ = os.WriteFile(filePath, []byte("package com.vmware; public class PolicyResource {}"), 0644)

	ctx := context.Background()

	xmlPrompt := `
	<checker>FB.BC_UNCONFIRMED_CAST</checker>
	<file>mp/policy/model/PolicyResource.java</file>
	<line>86</line>
	`

	enriched := EnrichPromptWithFileContext(ctx, nil, xmlPrompt)

	if !strings.Contains(enriched, "[ATTACHED FILE CONTEXT: mp/policy/model/PolicyResource.java]") {
		t.Errorf("failed to parse file path wrapped inside XML tags:\n%s", enriched)
	}
}

func TestEnrichPromptWithFileContext_StackTraceParsing(t *testing.T) {
	tmpDir := t.TempDir()
	origWd, _ := os.Getwd()
	_ = os.Chdir(tmpDir)
	defer func() { _ = os.Chdir(origWd) }()

	subDir := filepath.Join("mp", "policy", "service")
	_ = os.MkdirAll(subDir, 0755)
	filePath := filepath.Join(subDir, "BasePolicyPathUtil.java")
	_ = os.WriteFile(filePath, []byte("package com.vmware; public class BasePolicyPathUtil {}"), 0644)

	_ = os.MkdirAll("datapath", 0755)
	_ = os.WriteFile(filepath.Join("datapath", "data.json"), []byte("{}"), 0644)

	ctx := context.Background()

	stackTraceInput := `
	Caused by: com.vmware.nsx.management.common.exceptions.ValidationException
		at com.vmware.nsx.management.policy.policyframework.service.BasePolicyPathUtil.populatePolicyPaths(BasePolicyPathUtil.java:453)
		at com.vmware.nsx.management.policy.policyframework.service.BasePolicyPathUtil.init(BasePolicyPathUtil.java:392)
	`

	enriched := EnrichPromptWithFileContext(ctx, nil, stackTraceInput)

	if !strings.Contains(enriched, "[ATTACHED FILE CONTEXT: mp/policy/service/BasePolicyPathUtil.java]") {
		t.Errorf("failed to attach BasePolicyPathUtil.java from stack trace:\n%s", enriched)
	}

	if strings.Contains(enriched, "ATTACHED PACKAGE") && strings.Contains(enriched, "datapath") {
		t.Errorf("incorrectly matched 'datapath' as a directory bundle from stack trace word")
	}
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

	if strings.Contains(out, "System prompt") {
		t.Errorf("failed to exclude system prompt from transcript")
	}

	if !strings.Contains(out, "Look at this file.") {
		t.Errorf("missing user content")
	}
	if strings.Contains(out, "[ATTACHED PACKAGE") {
		t.Errorf("failed to strip attached context bloat from user prompt")
	}
	if !strings.Contains(out, "[... Attached Context Omitted ...]") {
		t.Errorf("missing omit marker for stripped context")
	}

	if !strings.Contains(out, "I will read it now.") {
		t.Errorf("missing assistant text content")
	}
	if !strings.Contains(out, "read_files_batch") {
		t.Errorf("missing tool execution tag")
	}
	if !strings.Contains(out, "package foo ... [Output Truncated]") {
		t.Errorf("failed to truncate multiline tool output to a single line preview")
	}

	if !strings.Contains(out, "⚙️  System:") {
		t.Errorf("failed to format [SYSTEM WARNING] with the System emoji prefix")
	}
	if strings.Contains(out, "🧑 User: [SYSTEM WARNING]") {
		t.Errorf("System warning was incorrectly formatted as a standard user message")
	}
}

func TestCleanModelResponseContent(t *testing.T) {
	input := `<|channel|>thought
Thinking process here...
<|channel|>
Hello world!`

	cleaned := CleanModelResponseContent(input)
	if strings.Contains(cleaned, "thought") || strings.Contains(cleaned, "Thinking process") {
		t.Errorf("failed to clean Gemma 4 channel thought tags, got: %s", cleaned)
	}
	if cleaned != "Hello world!" {
		t.Errorf("expected 'Hello world!', got: %s", cleaned)
	}
}

func TestCleanModelResponseContentPreservesCodeAndThinkExamples(t *testing.T) {
	input := "Example <think>literal</think>\n```text\n<|channel|>thought\nkeep this code\n<|channel|>\n```"
	if got := CleanModelResponseContent(input); got != input {
		t.Fatalf("code or literal tags were changed: %q", got)
	}
}

func TestRepairToolCallArgumentsPreservesCanonicalAndMalformedInput(t *testing.T) {
	for _, input := range []string{` {"filepaths": "single/file/path.go"} `, `{"command":`} {
		if got := RepairToolCallArguments(input); got != input {
			t.Errorf("arguments changed from %q to %q", input, got)
		}
	}
}

func TestTrimOldToolResults(t *testing.T) {
	messages := []types.Message{
		{Role: "user", Content: "Run tests"},
		{Role: "tool", Content: strings.Repeat("A", 1000)}, // Old tool output
		{Role: "user", Content: "Run again"},
		{Role: "tool", Content: strings.Repeat("B", 1000)}, // Recent tool output
	}

	trimmed := TrimOldToolResults(messages, 1)

	if !strings.Contains(trimmed[1].Content, "superseded") {
		t.Errorf("failed to truncate old tool output: %s", trimmed[1].Content)
	}
	if trimmed[3].Content != strings.Repeat("B", 1000) {
		t.Errorf("incorrectly truncated recent tool output")
	}
}
