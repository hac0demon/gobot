package agent

import (
	"strings"
	"testing"

	"gobot/pkg/types"
)

func TestInjectAdapterInstructionsIsStableWhenSwitchingProfiles(t *testing.T) {
	const priorSeparator = "========================================="
	messages := []types.Message{{Role: "system", Content: "base prompt\n" + priorSeparator + "\ncustom separator must stay"}}
	InjectAdapterInstructions(&messages, &GemmaAdapter{})
	InjectAdapterInstructions(&messages, &HermesAdapter{})
	result := messages[0].Content
	if !strings.Contains(result, "base prompt\n"+priorSeparator+"\ncustom separator must stay") {
		t.Fatalf("existing system prompt content was removed: %q", result)
	}
	start := strings.LastIndex(result, "=== DYNAMIC MODEL-SPECIFIC TOOL RULES ===")
	if strings.Count(result, "=== DYNAMIC MODEL-SPECIFIC TOOL RULES ===") != 1 || strings.Count(result[start:], "=========================================\n") != 1 {
		t.Fatalf("adapter block duplicated: %q", result)
	}
	if strings.Contains(result, "Gemma Native") || !strings.Contains(result, "Mellum / Hermes") {
		t.Fatalf("adapter switch left stale rules: %q", result)
	}
	InjectAdapterInstructions(&messages, &HermesAdapter{})
	if messages[0].Content != result {
		t.Fatal("repeated injection changed the prompt")
	}
}
