package experience

import (
	"fmt"
	"strings"
)

type Injector struct {
	store *Store
}

func NewInjector(store *Store) *Injector {
	return &Injector{store: store}
}

// BuildMemoryContext checks stored lessons for terms present in userQuery and formats context rules.
func (inj *Injector) BuildMemoryContext(userQuery string) string {
	matches := inj.store.Query(userQuery)
	if len(matches) == 0 {
		return ""
	}

	// Cap injected items to avoid clogging context
	if len(matches) > 5 {
		matches = matches[:5]
	}

	var sb strings.Builder
	sb.WriteString("\n\n[PAST EXPERIENCE & MEMORY LESSONS - APPLY WHEN RELEVANT]:\n")
	for _, m := range matches {
		icon := "💡"
		if m.Outcome == "negative" {
			icon = "⚠️"
		}
		sb.WriteString(fmt.Sprintf("%s [%s - %s]\n  Trigger: %s\n  Lesson: %s\n",
			icon, strings.ToUpper(m.Outcome), m.TaskCategory, m.Trigger, m.Lesson))
	}

	return sb.String()
}
