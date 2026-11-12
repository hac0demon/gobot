package main

import (
	"bufio"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"

	"gobot/pkg/agent"
	"gobot/pkg/config"
	gobotCtx "gobot/pkg/context"
)

const fallbackContextLength = 32768

// requestTimeoutForContext scales the HTTP request timeout with a model's
// context window so a manual /model selection does not keep a stale (possibly
// short) startup timeout that would cut off long generations. It is clamped to
// the tier timeout range used by the router.
func requestTimeoutForContext(contextLength int) time.Duration {
	const (
		minTimeout = 60 * time.Second
		maxTimeout = 1200 * time.Second
	)
	if contextLength <= 0 {
		return 420 * time.Second
	}
	timeout := time.Duration(contextLength) * time.Millisecond
	if timeout < minTimeout {
		return minTimeout
	}
	if timeout > maxTimeout {
		return maxTimeout
	}
	return timeout
}

// resolveProviderTiers asks the connected provider which models it can serve and
// rewrites modelsCfg so every tier points at a model that actually exists there.
// A provider exposing a single model uses that model for every tier, which turns
// routing and tier escalation into no-ops instead of requests for absent models.
func resolveProviderTiers(client *http.Client, modelsCfg *config.ModelsConfig) (agent.ModelTiers, []agent.ProviderModel, error) {
	available, err := agent.DiscoverProviderModels(client, agent.GetBaseURL())
	if err != nil {
		if modelsCfg == nil || modelsCfg.DefaultLocalModel == "" {
			return agent.ModelTiers{}, nil, err
		}
		// The provider publishes no model list; keep the configured model and let
		// the first chat request decide whether it is servable.
		return agent.ModelTiers{ActiveModel: modelsCfg.DefaultLocalModel, ContextLength: fallbackContextLength}, nil, nil
	}

	tiers := agent.ResolveModelTiers(modelsCfg, available)
	if tiers.ContextLength <= 0 {
		tiers.ContextLength = fallbackContextLength
	}
	if modelsCfg != nil {
		modelsCfg.DefaultLocalModel = tiers.ActiveModel
		modelsCfg.RoutingModel = tiers.RoutingModel
		modelsCfg.ComplexLocalModel = tiers.ComplexModel
	}
	return tiers, available, nil
}

// applyReasoningEnvOverride lets an operator pin the starting thinking level.
// Only levels the connected provider actually offers are accepted.
func applyReasoningEnvOverride(state *agent.ReasoningState) error {
	override := strings.TrimSpace(os.Getenv("GOBOT_REASONING_EFFORT"))
	if override == "" {
		return nil
	}
	if state.SetEffort(override) {
		return nil
	}
	return fmt.Errorf("GOBOT_REASONING_EFFORT=%q is not offered by [%s] (available: %s)",
		override, state.ModelID, strings.Join(state.Ladder(), ", "))
}

// handleModelCommand lists the provider's models and, when the user picks one,
// updates the active model and context budget. It reads the selection from the
// caller's shared stdin reader (never a second reader, which would steal bytes
// already buffered by the main input loop) and returns the freshly discovered
// provider models so the caller can refresh tier metadata, timeout, and the
// thinking ladder. The second result reports whether the active model changed.
func handleModelCommand(client *http.Client, currentModelID *string, currentMaxContext *int, ctxManager *gobotCtx.ContextManager, stdinReader *bufio.Reader) ([]agent.ProviderModel, bool) {
	models, err := agent.DiscoverProviderModels(client, agent.GetBaseURL())
	if err != nil {
		fmt.Printf("\033[31mError fetching model list: %v\033[0m\n", err)
		return nil, false
	}

	fmt.Println("\n--- Available Models ---")
	for i, m := range models {
		label := m.ID
		if m.DisplayName != "" && m.DisplayName != m.ID {
			label = m.DisplayName
		}
		if m.Quantization != "" {
			label += ":" + m.Quantization
		}
		fmt.Printf("%d. %s (Context: %d)\n", i+1, label, m.ContextLength)
	}

	if choice, done := DoSelection(stdinReader, len(models)); !done {
		selected := models[choice-1]
		*currentModelID = selected.ID
		*currentMaxContext = selected.ContextLength
		if *currentMaxContext <= 0 {
			*currentMaxContext = fallbackContextLength
		}
		ctxManager.SetMaxTokens(*currentMaxContext)
		fmt.Printf("\033[32m✔ Active model updated to: %s (Max Context: %d tokens)\033[0m\n", *currentModelID, *currentMaxContext)
		return models, true
	}
	return models, false
}

func DoSelection(stdinReader *bufio.Reader, llmModelsCount int) (int, bool) {
	fmt.Println("----------------------------------")
	fmt.Print("Select model number to use (or Enter to cancel): ")

	input, _ := stdinReader.ReadString('\n')
	input = strings.TrimSpace(input)

	var choice int
	if _, err := fmt.Sscanf(input, "%d", &choice); err != nil || choice < 1 || choice > llmModelsCount {
		return 0, true
	}
	return choice, false
}
