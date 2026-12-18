package config

import (
	"fmt"
	"os"
	"os/exec"
	"strings"
)

// AgentAdapterEnv names the delegated ACP adapter explicitly. models.json
// "agent_adapter" is the persisted form; the environment wins over it.
const AgentAdapterEnv = "GOBOT_AGENT_ADAPTER"

// DefaultAgentAdapters is the preference order Gobot uses when no adapter is
// configured: Claude first (the historical delegation target), then Codex.
var DefaultAgentAdapters = []string{"claude-agent-acp", "codex-acp", "gemini-acp"}

// ResolveAgentAdapter returns a delegated adapter that exists on PATH. An
// explicit adapter that is missing is an error rather than a silent fallback.
func (c ModelsConfig) ResolveAgentAdapter() (string, error) {
	explicit := strings.TrimSpace(os.Getenv(AgentAdapterEnv))
	if explicit == "" {
		explicit = strings.TrimSpace(c.AgentAdapter)
	}
	if explicit != "" {
		if _, err := exec.LookPath(explicit); err != nil {
			return "", fmt.Errorf("delegated agent adapter %q was not found on PATH; install it or set %s", explicit, AgentAdapterEnv)
		}
		return explicit, nil
	}
	for _, candidate := range DefaultAgentAdapters {
		if _, err := exec.LookPath(candidate); err == nil {
			return candidate, nil
		}
	}
	return "", fmt.Errorf("no delegated ACP adapter was found on PATH (tried %s); install one or set %s",
		strings.Join(DefaultAgentAdapters, ", "), AgentAdapterEnv)
}
