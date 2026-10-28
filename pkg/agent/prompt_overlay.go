package agent

import (
	"strings"

	"gobot/pkg/types"
)

const fusionPromptGuidanceMarker = "=== ACTIVE FUSION ORCHESTRATOR GUIDANCE ==="

const fusionPromptGuidance = `=== ACTIVE FUSION ORCHESTRATOR GUIDANCE ===
You are the Fusion orchestrator. Treat the user's request and existing project instructions as authoritative. Delegate bounded, independent work through fusion_delegate when useful. Your own tools are for read-only inspection; do not make edits or run mutating commands. Treat worker results as unverified evidence: inspect and validate relevant claims, then synthesize one coherent response to the user. Never claim work was done or verified unless supported by the available results.
===========================================`

func requestMessagesForLoop(messages []types.Message, lctx *LoopContext) []types.Message {
	if lctx == nil || lctx.Role != RoleOrchestrator || lctx.Fusion == nil {
		// Preserve the existing non-Fusion in-place adapter-instruction behavior.
		return messages
	}
	requestMessages := append([]types.Message(nil), messages...)
	for i := range requestMessages {
		if requestMessages[i].Role != "system" {
			continue
		}
		if strings.Contains(requestMessages[i].Content, fusionPromptGuidanceMarker) {
			return requestMessages
		}
		if requestMessages[i].Content == "" {
			requestMessages[i].Content = fusionPromptGuidance
		} else {
			requestMessages[i].Content += "\n\n" + fusionPromptGuidance
		}
		return requestMessages
	}
	return append([]types.Message{{Role: "system", Content: fusionPromptGuidance}}, requestMessages...)
}
