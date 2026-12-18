package main

import (
	"os"
	"strings"

	"gobot/pkg/agent"
)

// OrchestratorEnv enables Fusion orchestration for a run without a CLI flag, so
// a wrapper or CI invocation can select the same mode. Values are explicit; an
// unrecognized value is treated as off rather than guessed.
const OrchestratorEnv = "GOBOT_ORCHESTRATOR"

// allowHeadlessFusionDelegation installs the narrow approval headless Fusion can
// use: Gobot's own delegate dispatch is allowed once, and every other operation
// still fails closed. Worker tool calls keep their own guard, so this does not
// approve host mutations. Interactive sessions keep the human approval prompt.
func allowHeadlessFusionDelegation(security *agent.SecurityGuard) {
	if security == nil {
		return
	}
	security.SetApprovalCallback(func(request agent.ApprovalRequest) agent.ApprovalDecision {
		if request.ToolName == agent.FusionDelegateToolName {
			return agent.ApprovalAllowOnce
		}
		return agent.ApprovalDeny
	})
}

func orchestratorRequested(flagValue bool) bool {
	if flagValue {
		return true
	}
	switch strings.ToLower(strings.TrimSpace(os.Getenv(OrchestratorEnv))) {
	case "1", "on", "true", "yes":
		return true
	default:
		return false
	}
}
