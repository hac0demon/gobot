package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	gobotContext "gobot/pkg/context"
	"gobot/pkg/prompts"
	"gobot/pkg/types"
)

func TestEnrichPromptWithFileContext_DoesNotBundleDirectories(t *testing.T) {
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

	t.Run("directory mention is left for explicit file selection", func(t *testing.T) {
		prompt := "Look at platform/helm-charts/vmsp/nwf-upgrade-plugin/manifests for changes"
		enriched := EnrichPromptWithFileContext(ctx, nil, prompt)

		if enriched != prompt || strings.Contains(enriched, "ATTACHED PACKAGE") || strings.Contains(enriched, "package.yaml") {
			t.Errorf("directory mentions must not trigger bulk attachment:\n%s", enriched)
		}
	})

	t.Run("directory suffix mention does not search and bundle", func(t *testing.T) {
		prompt := "Look at vmsp/nwf-upgrade-plugin/manifests"
		enriched := EnrichPromptWithFileContext(ctx, nil, prompt)

		if enriched != prompt {
			t.Errorf("directory suffix unexpectedly attached files:\n%s", enriched)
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
		got, _ := RepairToolCallArguments(input)
		if input == `{"command":` {
			if got != input {
				t.Errorf("unrepairably malformed input was changed from %q to %q", input, got)
			}
			return
		}
		var check map[string]interface{}
		if err := json.Unmarshal([]byte(got), &check); err != nil {
			t.Errorf("repaired output is not valid JSON: %q", got)
		}
	}
}

func TestFirstFailedToolIsDeterministic(t *testing.T) {
	failed := map[string]failedCallRecord{
		"call-z": {Name: "zeta", Text: "z failed"},
		"call-a": {Name: "alpha", Text: "a failed"},
		"call-m": {Name: "mid", Text: "m failed"},
	}
	first := firstFailedTool(failed)
	for i := 0; i < 64; i++ {
		if got := firstFailedTool(failed); got != first {
			t.Fatalf("firstFailedTool unstable: %q then %q", first, got)
		}
	}
	if !strings.HasPrefix(first, "alpha") {
		t.Fatalf("firstFailedTool=%q, want the lowest call ID reported first", first)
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

	if trimmed[1].Content != messages[1].Content || trimmed[3].Content != messages[3].Content {
		t.Fatal("compatibility helper must not destructively mask tool output")
	}
}

func TestArchiveSessionHistoryIsAtomicAndPreservesFullMessages(t *testing.T) {
	dir := t.TempDir()
	messages := []types.Message{
		{Role: "assistant", ToolCalls: []types.ToolCall{{ID: "call-1", Type: "function", Function: types.ToolCallFunction{Name: "read", Arguments: `{"path":"x"}`}}}},
		{Role: "tool", ToolCallID: "call-1", Content: strings.Repeat("full output ", 4000)},
	}
	if err := ArchiveSessionHistory(dir, messages); err != nil {
		t.Fatal(err)
	}
	archives, err := filepath.Glob(filepath.Join(dir, "history-archive-*.json"))
	if err != nil || len(archives) != 1 {
		t.Fatalf("expected one immutable archive, got %v (err=%v)", archives, err)
	}
	data, err := os.ReadFile(archives[0])
	if err != nil {
		t.Fatal(err)
	}
	var restored []types.Message
	if err := json.Unmarshal(data, &restored); err != nil {
		t.Fatal(err)
	}
	if restored[1].Content != messages[1].Content || restored[0].ToolCalls[0].ID != "call-1" || restored[1].ToolCallID != "call-1" {
		t.Fatal("archive changed or dropped tool history")
	}
	if err := SaveSessionHistory(dir, messages); err != nil {
		t.Fatalf("atomic current history save failed: %v", err)
	}
}

func TestPruneContextArchivesBeforeSummarizingAndRetainsHistoryOnFailure(t *testing.T) {
	dir := t.TempDir()
	promptManager := prompts.NewManager(filepath.Join(dir, "prompts"))
	if err := promptManager.EnsureDefaults(); err != nil {
		t.Fatal(err)
	}
	model := "model"
	messages := []types.Message{{Role: "system", Content: "system"}, {Role: "user", Content: strings.Repeat("goal ", 9000)}}
	original := append([]types.Message(nil), messages...)
	client := &scriptedLLM{errors: []error{fmt.Errorf("summary unavailable")}}
	manager := gobotContext.NewContextManager(20, 8192, nil, "", promptManager)
	lctx := &LoopContext{Messages: &messages, ModelID: &model, MaxContextLength: 8192, CtxManager: manager, LLMClient: client, SessionDir: filepath.Join(dir, "session")}
	err := PruneContextIfNecessary(context.Background(), lctx)
	if err == nil || !strings.Contains(err.Error(), "original history retained") {
		t.Fatalf("expected a reported summary error, got %v", err)
	}
	if len(messages) != len(original) || messages[1].Content != original[1].Content {
		t.Fatal("failed summary mutated active history")
	}
	archives, err := filepath.Glob(filepath.Join(lctx.SessionDir, "history-archive-*.json"))
	if err != nil || len(archives) != 1 {
		t.Fatalf("pre-compaction history was not archived: %v (err=%v)", archives, err)
	}
}

func TestPruneContextReportsArchiveFailureWithoutChangingHistory(t *testing.T) {
	dir := t.TempDir()
	blocker := filepath.Join(dir, "not-a-directory")
	if err := os.WriteFile(blocker, []byte("x"), 0600); err != nil {
		t.Fatal(err)
	}
	promptManager := prompts.NewManager(filepath.Join(dir, "prompts"))
	if err := promptManager.EnsureDefaults(); err != nil {
		t.Fatal(err)
	}
	model := "model"
	messages := []types.Message{{Role: "system", Content: "s"}, {Role: "user", Content: strings.Repeat("goal ", 9000)}}
	original := messages[1].Content
	lctx := &LoopContext{Messages: &messages, ModelID: &model, MaxContextLength: 8192, CtxManager: gobotContext.NewContextManager(20, 8192, nil, "", promptManager), LLMClient: &scriptedLLM{}, SessionDir: filepath.Join(blocker, "session")}
	err := PruneContextIfNecessary(context.Background(), lctx)
	if err == nil || !strings.Contains(err.Error(), "archive history") {
		t.Fatalf("expected reported archive error, got %v", err)
	}
	if messages[1].Content != original {
		t.Fatal("archive failure changed active history")
	}
}
