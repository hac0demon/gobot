package skills

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

type Loader struct {
	workspaceRoot string
}

func NewLoader() *Loader {
	cwd, err := os.Getwd()
	if err != nil {
		cwd = "."
	}
	return &Loader{
		workspaceRoot: filepath.ToSlash(filepath.Clean(cwd)),
	}
}

// Discover scans skills in order of priority:
// 1. Local Project .gobot/skills (Root and nested subdirectories)
// 2. Global ~/.gobot/skills
// 3. Local Project .claude/skills & .claude/commands
// 4. Global ~/.claude/skills & ~/.claude/commands
//
// If a Gobot skill shares the same name as a Claude skill, the Gobot skill shadows it.
func (l *Loader) Discover() ([]Skill, error) {
	var discovered []Skill
	seenNames := make(map[string]bool)
	home, _ := os.UserHomeDir()

	// 1. Local Project .gobot/skills (Root & Nested in subdirectories)
	l.discoverGobotSkills(&discovered, seenNames)

	// 2. Global ~/.gobot/skills
	if home != "" {
		globalGobotPath := filepath.Join(home, ".gobot", "skills")
		l.scanSkillDir(globalGobotPath, false, &discovered, seenNames)
	}

	// 3. Local Project .claude/skills and .claude/commands
	l.scanSkillDir(".claude/skills", true, &discovered, seenNames)
	l.scanSkillDir(".claude/commands", true, &discovered, seenNames)

	// 4. Global ~/.claude/skills and ~/.claude/commands
	if home != "" {
		l.scanSkillDir(filepath.Join(home, ".claude", "skills"), false, &discovered, seenNames)
		l.scanSkillDir(filepath.Join(home, ".claude", "commands"), false, &discovered, seenNames)
	}

	return discovered, nil
}

// discoverGobotSkills walks the entire workspace tree looking for any .gobot/skills directories
func (l *Loader) discoverGobotSkills(discovered *[]Skill, seenNames map[string]bool) {
	_ = filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}

		if d.IsDir() {
			name := d.Name()
			if name == ".git" || name == "node_modules" || name == "vendor" || name == "sessions" {
				return filepath.SkipDir
			}
			return nil
		}

		normalized := filepath.ToSlash(path)
		if strings.Contains(normalized, "/.gobot/skills/") && strings.HasSuffix(strings.ToLower(normalized), ".md") {
			data, err := os.ReadFile(path)
			if err == nil {
				skill := parseSkillFile(path, data)
				if skill.Name != "" && !seenNames[skill.Name] {
					seenNames[skill.Name] = true
					*discovered = append(*discovered, skill)
				}
			}
		}
		return nil
	})
}

func (l *Loader) scanSkillDir(basePath string, isProjectRelative bool, discovered *[]Skill, seenNames map[string]bool) {
	if _, err := os.Stat(basePath); os.IsNotExist(err) {
		return
	}

	_ = filepath.WalkDir(basePath, func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}

		normalized := filepath.ToSlash(path)
		isSkillMD := strings.HasSuffix(normalized, "/SKILL.md") || strings.HasSuffix(normalized, "/skill.md")
		isCommandMD := strings.Contains(normalized, "/commands/") && strings.HasSuffix(strings.ToLower(normalized), ".md")
		isGobotSkill := strings.Contains(normalized, "/.gobot/skills/") && strings.HasSuffix(strings.ToLower(normalized), ".md")

		if !isSkillMD && !isCommandMD && !isGobotSkill {
			return nil
		}

		data, err := os.ReadFile(path)
		if err != nil {
			return nil
		}

		skill := parseSkillFile(path, data)
		if skill.Name != "" && !seenNames[skill.Name] {
			seenNames[skill.Name] = true
			*discovered = append(*discovered, skill)
		}

		return nil
	})
}

func (l *Loader) BuildSkillsContext(skills []Skill) string {
	if len(skills) == 0 {
		return ""
	}

	var sb strings.Builder
	sb.WriteString("\n\n[AVAILABLE SKILLS & SLASH COMMANDS]:\n")
	sb.WriteString("You have access to the following project and global skills. Users may invoke them using slash commands (e.g. /<name>), or you may reference them when a user request matches their purpose:\n\n")

	for _, s := range skills {
		cmdName := "/" + strings.ToLower(s.Name)
		scopeInfo := ""
		if idx := strings.Index(s.FilePath, "/.gobot/skills/"); idx > 0 {
			baseDir := s.FilePath[:idx]
			scopeInfo = fmt.Sprintf(" [Path Scoped: %s/**]", baseDir)
		}

		if s.Description != "" {
			sb.WriteString(fmt.Sprintf("- **%s** (%s%s): %s\n", cmdName, s.FilePath, scopeInfo, s.Description))
		} else {
			sb.WriteString(fmt.Sprintf("- **%s** (%s%s)\n", cmdName, s.FilePath, scopeInfo))
		}
	}

	return sb.String()
}

func parseSkillFile(filePath string, data []byte) Skill {
	content := string(data)
	normalized := filepath.ToSlash(filePath)

	defaultName := ""
	if strings.HasSuffix(normalized, "/SKILL.md") || strings.HasSuffix(normalized, "/skill.md") {
		dir := filepath.Dir(normalized)
		defaultName = filepath.Base(dir)
	} else {
		defaultName = strings.TrimSuffix(filepath.Base(normalized), filepath.Ext(normalized))
	}

	skill := Skill{
		Name:         defaultName,
		FilePath:     normalized,
		Content:      content,
		IsClaudeCode: strings.Contains(normalized, ".claude"),
	}

	if strings.HasPrefix(strings.TrimSpace(content), "---") {
		parts := strings.SplitN(content, "---", 3)
		if len(parts) >= 3 {
			frontmatter := parts[1]
			skill.Content = strings.TrimSpace(parts[2])

			lines := strings.Split(frontmatter, "\n")
			for _, line := range lines {
				trimmed := strings.TrimSpace(line)
				if strings.HasPrefix(trimmed, "name:") {
					skill.Name = strings.Trim(strings.TrimPrefix(trimmed, "name:"), ` "'`)
				} else if strings.HasPrefix(trimmed, "description:") {
					skill.Description = strings.Trim(strings.TrimPrefix(trimmed, "description:"), ` "'`)
				} else if strings.HasPrefix(trimmed, "argument-hint:") {
					skill.ArgumentHint = strings.Trim(strings.TrimPrefix(trimmed, "argument-hint:"), ` "'`)
				}
			}
		}
	}

	return skill
}
