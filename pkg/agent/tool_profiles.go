package agent

import (
	"fmt"

	"gobot/pkg/config"
	"gobot/pkg/tools"
)

// RecommendedToolProfileForModel returns the compact-profile recommendation for
// Gemma and Mellum. Callers still choose the profile explicitly per session.
func RecommendedToolProfileForModel(modelID string) tools.ToolProfile {
	switch config.ProfileForModel(modelID).ToolProtocol {
	case "gemma", "hermes":
		return tools.ToolProfileCompact
	default:
		return tools.ToolProfileFull
	}
}

// ToolDefinitions returns the stable per-session schema set selected on LoopContext.
func (lctx *LoopContext) ToolDefinitions() ([]tools.ToolDefinition, error) {
	if lctx == nil || lctx.Registry == nil {
		return nil, nil
	}
	if lctx.ToolProfileState != nil {
		definitions, err := lctx.ToolProfileState.Definitions(lctx.Registry)
		if err != nil {
			return nil, err
		}
		return filterFusionDefinitions(definitions, lctx), nil
	}
	profile := lctx.ToolProfile
	if profile == "" {
		profile = tools.ToolProfileFull
	}
	definitions, err := lctx.Registry.GetDefinitionsForProfile(profile, lctx.EnabledTools)
	if err != nil {
		return nil, fmt.Errorf("select %s tool profile: %w", profile, err)
	}
	definitions = filterFusionDefinitions(definitions, lctx)
	return definitions, nil
}
