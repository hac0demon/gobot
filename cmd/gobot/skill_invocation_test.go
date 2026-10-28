package main

import (
	"strings"
	"testing"

	"gobot/pkg/skills"
)

func TestExpandSkillInvocationUsesExactCommandAndSkillContent(t *testing.T) {
	available := []skills.Skill{{
		Name:     "review",
		FilePath: ".gobot/skills/review.md",
		Content:  "Review the requested change carefully.",
	}}

	got, matched := expandSkillInvocation("/review inspect pkg/agent", available)
	if matched == nil || matched.Name != "review" {
		t.Fatalf("matched skill = %v, want review", matched)
	}
	for _, want := range []string{
		"[SKILL INVOCATION: /review]",
		"Source: .gobot/skills/review.md",
		"Arguments: inspect pkg/agent",
		"[INSTRUCTIONS]:\nReview the requested change carefully.",
	} {
		if !strings.Contains(got, want) {
			t.Errorf("expanded prompt %q does not contain %q", got, want)
		}
	}

	// Matching follows the interactive command path's case-insensitive name
	// comparison, while still requiring the complete command token.
	got, matched = expandSkillInvocation("/REVIEW now", available)
	if matched == nil || !strings.Contains(got, "Arguments: now") {
		t.Fatalf("case-insensitive exact command was not expanded: %q, %v", got, matched)
	}
}

func TestExpandSkillInvocationLeavesUnknownOrPrefixCommandsUnchanged(t *testing.T) {
	available := []skills.Skill{{Name: "review", FilePath: "review.md", Content: "instructions"}}
	for _, prompt := range []string{
		"/unknown do something",
		"/reviewer do something",
		"ordinary prompt mentioning /review",
	} {
		got, matched := expandSkillInvocation(prompt, available)
		if matched != nil {
			t.Errorf("prompt %q unexpectedly matched skill %q", prompt, matched.Name)
		}
		if got != prompt {
			t.Errorf("unknown/non-leading command changed: got %q, want %q", got, prompt)
		}
	}
}
