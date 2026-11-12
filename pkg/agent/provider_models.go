package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
	"time"

	"gobot/pkg/config"
)

// modelDiscoveryTimeout bounds each model-list probe so an unresponsive provider
// cannot stall startup for the full chat-request timeout.
const modelDiscoveryTimeout = 15 * time.Second

// ProviderModel is one model a local provider reports that it can actually serve.
type ProviderModel struct {
	ID                  string
	DisplayName         string
	Quantization        string
	ContextLength       int
	ReasoningEfforts    []string
	ReasoningEffortName string
}

// ModelTiers is the provider-resolved view of the configured model tiers. Every
// tier is a model the connected provider can serve; tiers that cannot be served
// are emptied so callers skip routing and escalation instead of requesting a
// model that does not exist on that provider.
type ModelTiers struct {
	ActiveModel            string
	RoutingModel           string
	ComplexModel           string
	ContextLength          int
	AvailableModels        []string
	SingleModel            bool
	ReasoningEfforts       []string
	ReasoningEffortDefault string
}

// DiscoverProviderModels asks a provider which models it serves. The OpenAI-compatible
// list is tried first, then provider-specific native endpoints, and all results are
// merged by model ID so richer metadata (e.g. LM Studio loaded-instance context)
// still enriches models first seen on the generic endpoint.
func DiscoverProviderModels(client *http.Client, baseURL string) ([]ProviderModel, error) {
	if client == nil {
		client = http.DefaultClient
	}
	if baseURL == "" {
		baseURL = GetBaseURL()
	}

	root := strings.TrimSuffix(strings.TrimRight(baseURL, "/"), "/v1")
	probeTimeout := modelDiscoveryTimeout
	if client.Timeout > 0 && client.Timeout < probeTimeout {
		probeTimeout = client.Timeout
	}

	merged := make(map[string]ProviderModel)
	var order []string
	var failures []string

	for _, endpoint := range []string{root + "/v1/models", root + "/api/v1/models", root + "/api/tags"} {
		models, err := requestProviderModels(client, endpoint, probeTimeout)
		if err != nil {
			failures = append(failures, err.Error())
			continue
		}
		for _, model := range models {
			existing, seen := merged[model.ID]
			if !seen {
				merged[model.ID] = model
				order = append(order, model.ID)
				continue
			}
			if model.ContextLength > existing.ContextLength {
				existing.ContextLength = model.ContextLength
			}
			if existing.DisplayName == "" {
				existing.DisplayName = model.DisplayName
			}
			if existing.Quantization == "" {
				existing.Quantization = model.Quantization
			}
			merged[model.ID] = existing
		}
	}

	if len(order) == 0 {
		return nil, fmt.Errorf("could not list models from %s: %s", root, strings.Join(failures, "; "))
	}

	models := make([]ProviderModel, 0, len(order))
	for _, id := range order {
		models = append(models, merged[id])
	}
	return models, nil
}

func requestProviderModels(client *http.Client, endpoint string, timeout time.Duration) ([]ProviderModel, error) {
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", endpoint, err)
	}

	resp, err := client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", endpoint, err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: status code %d", endpoint, resp.StatusCode)
	}

	body, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("%s: failed reading response: %w", endpoint, err)
	}
	return parseProviderModels(body)
}

type providerModelEntry struct {
	ID              string `json:"id"`
	Name            string `json:"name"`
	ModelName       string `json:"model_name"`
	Key             string `json:"key"`
	DisplayName     string `json:"display_name"`
	SelectedVariant string `json:"selected_variant"`
	Type            string `json:"type"`
	Object          string `json:"object"`
	Quantization    struct {
		Name string `json:"name"`
	} `json:"quantization"`
	ContextLength int64 `json:"context_length"`
	ContextSize   int64 `json:"context_size"`
	MaxModelLen   int64 `json:"max_model_len"`
	MaxContextLen int64 `json:"max_context_length"`
	Reasoning     struct {
		Thinks  bool     `json:"thinks"`
		Efforts []string `json:"efforts"`
		Default string   `json:"default"`
	} `json:"reasoning"`
	LoadedInstances []struct {
		Config struct {
			ContextLength int `json:"context_length"`
		} `json:"config"`
	} `json:"loaded_instances"`
}

func parseProviderModels(body []byte) ([]ProviderModel, error) {
	var wrapper struct {
		Data   []providerModelEntry `json:"data"`
		Models []providerModelEntry `json:"models"`
	}
	var entries []providerModelEntry
	if err := json.Unmarshal(body, &wrapper); err == nil {
		entries = wrapper.Data
		if len(entries) == 0 {
			entries = wrapper.Models
		}
	}
	if len(entries) == 0 {
		var array []providerModelEntry
		if err := json.Unmarshal(body, &array); err == nil {
			entries = array
		}
	}

	// LM Studio-style listings describe every downloaded model. When at least one
	// model is actually resident in memory, only those can be served right now.
	loadedOnly := false
	for _, entry := range entries {
		if len(entry.LoadedInstances) > 0 {
			loadedOnly = true
			break
		}
	}

	var models []ProviderModel
	seen := make(map[string]bool, len(entries))
	for _, entry := range entries {
		id := entry.modelID()
		if id == "" || seen[id] {
			continue
		}
		if entry.Type != "" && entry.Type != "llm" {
			continue
		}
		// Descriptive catalogue entries are not servable models.
		if entry.Object != "" && entry.Object != "model" {
			continue
		}
		if strings.Contains(strings.ToLower(id), "embed") {
			continue
		}
		if loadedOnly && len(entry.LoadedInstances) == 0 {
			continue
		}

		seen[id] = true
		models = append(models, ProviderModel{
			ID:                  id,
			DisplayName:         entry.DisplayName,
			Quantization:        entry.Quantization.Name,
			ContextLength:       entry.contextLength(),
			ReasoningEfforts:    normalizeReasoningEfforts(entry.Reasoning.Efforts),
			ReasoningEffortName: strings.ToLower(strings.TrimSpace(entry.Reasoning.Default)),
		})
	}
	if len(models) == 0 {
		return nil, fmt.Errorf("no usable models reported")
	}
	return models, nil
}

func (e providerModelEntry) modelID() string {
	for _, candidate := range []string{e.ID, e.Name, e.ModelName, e.Key, e.SelectedVariant} {
		if id := strings.TrimSpace(candidate); id != "" {
			return id
		}
	}
	return ""
}

func (e providerModelEntry) contextLength() int {
	for _, instance := range e.LoadedInstances {
		if instance.Config.ContextLength > 0 {
			return instance.Config.ContextLength
		}
	}
	for _, value := range []int64{e.ContextLength, e.ContextSize, e.MaxModelLen, e.MaxContextLen} {
		if value > 0 {
			return int(value)
		}
	}
	return 0
}

// ResolveModelTiers maps the configured Gemma-style tiers onto the models the
// connected provider can actually serve. A provider with a single model uses
// that model for every tier, which disables routing and escalation.
func ResolveModelTiers(cfg *config.ModelsConfig, available []ProviderModel) ModelTiers {
	tiers := ModelTiers{SingleModel: len(available) == 1}
	if cfg != nil {
		tiers.ActiveModel = cfg.DefaultLocalModel
		tiers.RoutingModel = cfg.RoutingModel
		tiers.ComplexModel = cfg.ComplexLocalModel
	}

	if len(available) == 0 {
		return tiers
	}

	for _, model := range available {
		tiers.AvailableModels = append(tiers.AvailableModels, model.ID)
	}

	if !modelIDIn(tiers.AvailableModels, tiers.ActiveModel) {
		tiers.ActiveModel = pickActiveModel(cfg, tiers.AvailableModels, available)
	}
	for _, model := range available {
		if model.ID != tiers.ActiveModel {
			continue
		}
		tiers.ContextLength = model.ContextLength
		profile := config.ProfileForModel(model.ID)
		tiers.ReasoningEfforts = model.ReasoningEfforts
		if len(tiers.ReasoningEfforts) == 0 {
			tiers.ReasoningEfforts = normalizeReasoningEfforts(profile.ReasoningEfforts)
		}
		tiers.ReasoningEffortDefault = model.ReasoningEffortName
		if tiers.ReasoningEffortDefault == "" {
			tiers.ReasoningEffortDefault = profile.ReasoningEffortDefault
		}
		break
	}
	if !modelIDIn(tiers.AvailableModels, tiers.RoutingModel) || tiers.RoutingModel == tiers.ActiveModel {
		tiers.RoutingModel = ""
	}
	if !modelIDIn(tiers.AvailableModels, tiers.ComplexModel) || tiers.ComplexModel == tiers.ActiveModel {
		tiers.ComplexModel = ""
	}
	return tiers
}

// pickActiveModel chooses a working model when the configured default is not
// served. The escalation model is preferred (it is the strongest one available),
// and the small routing model is never used as the working model.
func pickActiveModel(cfg *config.ModelsConfig, available []string, models []ProviderModel) string {
	if cfg != nil && modelIDIn(available, cfg.ComplexLocalModel) {
		return cfg.ComplexLocalModel
	}
	if cfg != nil && cfg.RoutingModel != "" {
		for _, model := range models {
			if model.ID != cfg.RoutingModel {
				return model.ID
			}
		}
	}
	return models[0].ID
}

func modelIDIn(ids []string, target string) bool {
	if target == "" {
		return false
	}
	for _, id := range ids {
		if id == target {
			return true
		}
	}
	return false
}
