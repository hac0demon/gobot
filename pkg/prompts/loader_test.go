package prompts

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const (
	legacyNativeJSON       = `- **Native JSON Schema Only**: ALWAYS invoke tools using standard OpenAI function call schemas. NEVER print raw text markers like '<|tool_call>', 'call:gobot:...', or 'call:grep'.`
	legacyCodeEditor       = `- **Code Editor Syntax**: When editing code via 'code_editor' or 'write_file', pass standard JSON strings only. Do NOT use template delimiters like '<|"|>' or 'content:<|"|>'.`
	legacyDisableReasoning = `- **Disable Reasoning**: Do NOT generate '<think>' blocks or reasoning tokens for routine tool execution or file reads. Output tool calls or answers immediately.`
	legacySafeRecovery     = `- **Safe Recovery**: If a file modification mangles formatting, deletes unintended code, or results in a broken state, DO NOT try to fix it with more regex patches. Use 'run_terminal_command' with 'git restore <filepath>' to reset the file to a clean state before attempting the edit again.`
	legacyDuplicateRead    = `- **Zero Duplicate File Reads**: If file contents exist in the context transcript or auto-attached package bundles, DO NOT invoke 'read_local_file' or 'find_files'.`
)

func TestMigrateLegacyPromptContentIsExactAndIdempotent(t *testing.T) {
	input := strings.Join([]string{
		"Keep this custom instruction.",
		legacyNativeJSON,
		legacyCodeEditor,
		legacyDisableReasoning,
		legacySafeRecovery,
		legacyDuplicateRead,
		"Custom text mentioning Native JSON Schema Only stays because it is not the exact legacy line.",
	}, "\n")
	got := MigrateLegacyPromptContent(input)
	if strings.Contains(got, legacyNativeJSON) || strings.Contains(got, legacyCodeEditor) || strings.Contains(got, legacyDisableReasoning) || strings.Contains(got, "git restore") || strings.Contains(got, legacyDuplicateRead) {
		t.Fatalf("legacy directive survived migration: %q", got)
	}
	for _, preserved := range []string{
		"Keep this custom instruction.",
		"Custom text mentioning Native JSON Schema Only stays because it is not the exact legacy line.",
		"Inspect the current diff and repair only the affected work, preserving unrelated changes.",
		"Re-read after edits, generated artifact pages",
	} {
		if !strings.Contains(got, preserved) {
			t.Errorf("expected migrated output to preserve/add %q: %s", preserved, got)
		}
	}
	if again := MigrateLegacyPromptContent(got); again != got {
		t.Fatalf("migration is not idempotent:\nfirst: %q\nagain: %q", got, again)
	}
}

func TestLoadPromptMigratesInMemoryAndKeepsSourceUnchanged(t *testing.T) {
	dir := t.TempDir()
	manager := NewManager(dir)
	content := strings.Join([]string{
		"Project instruction: preserve existing artifacts.",
		legacyNativeJSON,
		legacyCodeEditor,
		legacyDisableReasoning,
		legacySafeRecovery,
	}, "\n")
	path := filepath.Join(dir, DefaultCommonPromptFilename)
	if err := os.WriteFile(path, []byte(content), 0600); err != nil {
		t.Fatal(err)
	}
	loaded, err := manager.LoadCommonPrompt()
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(loaded, legacyNativeJSON) || strings.Contains(loaded, legacyCodeEditor) || strings.Contains(loaded, legacyDisableReasoning) || strings.Contains(loaded, "git restore") {
		t.Fatalf("loaded prompt contains obsolete directives: %s", loaded)
	}
	if !strings.Contains(loaded, "Project instruction: preserve existing artifacts.") {
		t.Fatalf("custom project instruction was lost: %s", loaded)
	}
	stored, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if string(stored) != content {
		t.Fatal("load-time migration rewrote the user's prompt file")
	}
}

func TestCreateSessionPromptMigratesCompositionOnly(t *testing.T) {
	dir := t.TempDir()
	manager := NewManager(filepath.Join(dir, "prompts"))
	if err := manager.EnsureDefaults(); err != nil {
		t.Fatal(err)
	}
	commonPath := filepath.Join(manager.promptsDir, DefaultCommonPromptFilename)
	common, err := os.ReadFile(commonPath)
	if err != nil {
		t.Fatal(err)
	}
	custom := string(common) + "\n" + legacyNativeJSON + "\nCustom constraint."
	if err := os.WriteFile(commonPath, []byte(custom), 0600); err != nil {
		t.Fatal(err)
	}
	sessionDir := filepath.Join(dir, "session")
	sessionPath, err := manager.CreateSessionPrompt(sessionDir)
	if err != nil {
		t.Fatal(err)
	}
	session, err := os.ReadFile(sessionPath)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(session), legacyNativeJSON) || !strings.Contains(string(session), "Custom constraint.") {
		t.Fatalf("session composition missed migration or dropped custom content: %s", session)
	}
	stored, err := os.ReadFile(commonPath)
	if err != nil || string(stored) != custom {
		t.Fatal("session composition rewrote the source prompt")
	}
}

func TestDefaultPromptAllowsRefreshAndDependentSteps(t *testing.T) {
	content := defaultCommonPromptContent + "\n" + defaultSystemPromptContent
	for _, want := range []string{"Re-read after edits", "Run dependent steps in order", "active model's protocol instructions"} {
		if !strings.Contains(content, want) {
			t.Errorf("default prompt lacks %q", want)
		}
	}
}
