package main

import (
	"fmt"
	"strings"

	"gobot/pkg/skills"
)

// expandSkillInvocation turns an explicit leading /skill-name token into the
// same user instruction used by the interactive slash-command path. Unknown
// commands are returned unchanged so ordinary prompts keep their meaning.
func expandSkillInvocation(input string, available []skills.Skill) (string, *skills.Skill) {
	trimmed := strings.TrimSpace(input)
	if trimmed == "" || !strings.HasPrefix(trimmed, "/") {
		return input, nil
	}

	fields := strings.Fields(trimmed)
	if len(fields) == 0 {
		return input, nil
	}
	command := fields[0]
	for i := range available {
		if strings.ToLower(command) != "/"+strings.ToLower(available[i].Name) {
			continue
		}
		skill := available[i]
		args := strings.TrimSpace(strings.TrimPrefix(trimmed, command))
		return buildSkillInvocationPrompt(&skill, args), &skill
	}
	return input, nil
}

func buildSkillInvocationPrompt(skill *skills.Skill, args string) string {
	if skill == nil {
		return ""
	}
	prompt := fmt.Sprintf("[SKILL INVOCATION: /%s]\nSource: %s\n", skill.Name, skill.FilePath)
	if args != "" {
		prompt += fmt.Sprintf("Arguments: %s\n", args)
	}
	return prompt + fmt.Sprintf("\n[INSTRUCTIONS]:\n%s", skill.Content)
}
