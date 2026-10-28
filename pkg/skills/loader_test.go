package skills

import (
	"os"
	"path/filepath"
	"testing"
)

func TestParseSkillFileFoldsMultilineDescription(t *testing.T) {
	data := []byte(`---
name: ub-mode
description: >
  Use this skill to review a change with the requested
  engineering workflow and report concrete findings.
argument-hint: [topic]
---
Skill instructions.
`)

	skill := parseSkillFile("/tmp/.claude/skills/ub-mode/SKILL.md", data)
	if skill.Name != "ub-mode" {
		t.Fatalf("Name = %q, want ub-mode", skill.Name)
	}
	wantDescription := "Use this skill to review a change with the requested engineering workflow and report concrete findings."
	if skill.Description != wantDescription {
		t.Fatalf("Description = %q, want %q", skill.Description, wantDescription)
	}
	if skill.ArgumentHint != "[topic]" {
		t.Fatalf("ArgumentHint = %q, want [topic]", skill.ArgumentHint)
	}
	if skill.Content != "Skill instructions." {
		t.Fatalf("Content = %q, want skill body", skill.Content)
	}
}

func TestDiscoverGobotSkillsFindsWorkspaceRootSkill(t *testing.T) {
	workspace := t.TempDir()
	t.Chdir(workspace)
	path := filepath.Join(".gobot", "skills", "ub-mode", "SKILL.md")
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, []byte("---\nname: ub-mode\ndescription: review mode\n---\nInstructions."), 0o600); err != nil {
		t.Fatal(err)
	}

	var discovered []Skill
	NewLoader().discoverGobotSkills(&discovered, make(map[string]bool))
	if len(discovered) != 1 {
		t.Fatalf("discovered %d skills, want 1: %#v", len(discovered), discovered)
	}
	if discovered[0].Name != "ub-mode" {
		t.Fatalf("discovered skill name = %q, want ub-mode", discovered[0].Name)
	}
}
