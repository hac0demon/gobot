package rules

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

type ScopedRule struct {
	FilePath string
	Scope    string // Subdirectory prefix (e.g., "services/auth/")
	Body     string
}

type Registry struct {
	rules []ScopedRule
}

func NewRegistry() *Registry {
	reg := &Registry{}
	reg.IndexRules()
	return reg
}

func (r *Registry) IndexRules() {
	_ = filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return nil
		}
		norm := filepath.ToSlash(path)
		if strings.Contains(norm, "/.claude/rules/") && strings.HasSuffix(norm, ".md") {
			// Extract folder scope prior to .claude/rules
			if idx := strings.Index(norm, "/.claude/rules/"); idx > 0 {
				scope := norm[:idx]
				data, err := os.ReadFile(path)
				if err == nil {
					r.rules = append(r.rules, ScopedRule{
						FilePath: norm,
						Scope:    scope,
						Body:     string(data),
					})
				}
			}
		}
		return nil
	})
}

// GetMatchingRules returns path-scoped rule directives for a target file
func (r *Registry) GetMatchingRules(targetPath string) string {
	normTarget := filepath.ToSlash(filepath.Clean(targetPath))
	var matches []string

	for _, rule := range r.rules {
		if strings.HasPrefix(normTarget, rule.Scope+"/") {
			matches = append(matches, fmt.Sprintf("--- Path Rule (%s) ---\n%s", rule.FilePath, rule.Body))
		}
	}

	if len(matches) == 0 {
		return ""
	}
	return fmt.Sprintf("\n\n[SCOPED CLAUDE RULES FOR %s]:\n%s\n", targetPath, strings.Join(matches, "\n\n"))
}
