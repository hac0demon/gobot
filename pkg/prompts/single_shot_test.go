package prompts

import (
	"strings"
	"testing"
)

func TestSingleShotPromptsExistAndAreZeroTool(t *testing.T) {
	roles := map[string]struct {
		prompt   string
		contains []string
	}{
		"reducer":   {ReducerSingleShotPrompt(), []string{"NO_ERROR", "verbatim"}},
		"safety":    {SafetySingleShotPrompt(), []string{"YES", "NO", "Never call a tool"}},
		"compactor": {CompactorSingleShotPrompt(), []string{"files_modified", "current_objective", "errors_encountered"}},
		"router":    {RouterSingleShotPrompt(), []string{"default", "complex", "claude"}},
	}
	for role, tc := range roles {
		if strings.TrimSpace(tc.prompt) == "" {
			t.Fatalf("%s single-shot prompt is empty", role)
		}
		for _, want := range tc.contains {
			if !strings.Contains(tc.prompt, want) {
				t.Errorf("%s prompt missing %q", role, want)
			}
		}
		// Zero-tool: none of these prompts may carry a tool-schema block.
		if strings.Contains(tc.prompt, `"type":"function"`) || strings.Contains(strings.ToLower(tc.prompt), "tool_calls") {
			t.Errorf("%s prompt must not embed tool schemas", role)
		}
	}
}
