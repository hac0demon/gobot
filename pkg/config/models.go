package config

import (
	"encoding/json"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
)

type ExternalToolConfig struct {
	Command string   `json:"command"`
	Args    []string `json:"args"`
}

type ModelsConfig struct {
	RoutingModel      string             `json:"routing_model"`
	DefaultLocalModel string             `json:"default_local_model"`
	ComplexLocalModel string             `json:"complex_local_model"`
	ExternalTool      ExternalToolConfig `json:"external_tool"`
}

// FusionEndpointConfig describes one OpenAI-compatible endpoint used by the
// opt-in Fusion runtime. APIKey is deliberately excluded from JSON so the
// provider credential can never be serialized as part of ordinary config.
type FusionEndpointConfig struct {
	Endpoint      string `json:"endpoint,omitempty"`
	Model         string `json:"model,omitempty"`
	APIKey        string `json:"-"`
	ContextLength int    `json:"context_length,omitempty"`
}

// FusionProviderConfig keeps orchestrator and worker routing independent.
// It is loaded only from the process environment and is not persisted.
type FusionProviderConfig struct {
	Orchestrator FusionEndpointConfig `json:"orchestrator,omitempty"`
	Worker       FusionEndpointConfig `json:"worker,omitempty"`
}

// LoadFusionProviderConfigFromEnv reads opt-in Fusion provider settings. An
// endpoint is enabled only when its endpoint, model, and explicit positive
// context length are all supplied. Credentials are optional and never logged
// or persisted by this package.
func LoadFusionProviderConfigFromEnv() (*FusionProviderConfig, error) {
	cfg := &FusionProviderConfig{}
	var configured bool
	for _, item := range []struct {
		name   string
		target *FusionEndpointConfig
	}{
		{"ORCHESTRATOR", &cfg.Orchestrator},
		{"WORKER", &cfg.Worker},
	} {
		prefix := "GOBOT_FUSION_" + item.name + "_"
		endpoint := strings.TrimSpace(os.Getenv(prefix + "ENDPOINT"))
		model := strings.TrimSpace(os.Getenv(prefix + "MODEL"))
		apiKey := os.Getenv(prefix + "API_KEY")
		contextValue := strings.TrimSpace(os.Getenv(prefix + "CONTEXT_LENGTH"))
		if endpoint == "" && model == "" && apiKey == "" && contextValue == "" {
			continue
		}
		configured = true
		if endpoint == "" {
			return nil, fmt.Errorf("%sENDPOINT is required when Fusion %s settings are present", prefix, strings.ToLower(item.name))
		}
		if model == "" {
			return nil, fmt.Errorf("%sMODEL is required when a Fusion endpoint is configured", prefix)
		}
		if contextValue == "" {
			return nil, fmt.Errorf("%sCONTEXT_LENGTH is required when a Fusion endpoint is configured", prefix)
		}
		contextLength, err := strconv.Atoi(contextValue)
		if err != nil || contextLength <= 0 {
			return nil, fmt.Errorf("%sCONTEXT_LENGTH must be a positive integer", prefix)
		}
		validatedEndpoint, err := ValidateProviderEndpoint(endpoint)
		if err != nil {
			return nil, fmt.Errorf("%sENDPOINT: %w", prefix, err)
		}
		item.target.Endpoint = validatedEndpoint
		item.target.Model = model
		item.target.APIKey = strings.TrimSpace(apiKey)
		item.target.ContextLength = contextLength
	}
	if !configured {
		return nil, nil
	}
	return cfg, nil
}

// ValidateProviderEndpoint accepts a safe HTTP(S) base URL and normalizes
// trailing slashes. Query strings, fragments, and embedded credentials are
// rejected so endpoint configuration cannot smuggle request data or auth.
func ValidateProviderEndpoint(raw string) (string, error) {
	parsed, err := url.Parse(strings.TrimSpace(raw))
	if err != nil || parsed == nil {
		return "", fmt.Errorf("invalid URL")
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return "", fmt.Errorf("URL scheme must be http or https")
	}
	if parsed.Host == "" || parsed.User != nil || parsed.RawQuery != "" || parsed.Fragment != "" {
		return "", fmt.Errorf("URL must have a host and no credentials, query, or fragment")
	}
	return strings.TrimRight(parsed.String(), "/"), nil
}

// GetConfigPath returns the absolute path to ~/.gobot/models.json
func GetConfigPath() string {
	home, _ := os.UserHomeDir()
	return filepath.Join(home, ".gobot", "models.json")
}

// LoadModelsConfig loads ~/.gobot/models.json or auto-generates it with default models
func LoadModelsConfig() (*ModelsConfig, error) {
	configPath := GetConfigPath()
	dir := filepath.Dir(configPath)
	_ = os.MkdirAll(dir, 0755)

	if _, err := os.Stat(configPath); os.IsNotExist(err) {
		defaultCfg := &ModelsConfig{
			RoutingModel:      "broadcom/gemma-4-e2b",
			DefaultLocalModel: "broadcom/gemma-4-26b-a4b",
			ComplexLocalModel: "broadcom/gemma-4-31b",
			ExternalTool: ExternalToolConfig{
				Command: "claude",
				Args:    []string{"-p"},
			},
		}

		data, err := json.MarshalIndent(defaultCfg, "", "  ")
		if err == nil {
			_ = os.WriteFile(configPath, data, 0644)
		}
		return defaultCfg, nil
	}

	data, err := os.ReadFile(configPath)
	if err != nil {
		return nil, err
	}

	var cfg ModelsConfig
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, fmt.Errorf("failed parsing models.json: %w", err)
	}

	return &cfg, nil
}
