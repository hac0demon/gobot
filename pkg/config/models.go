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

// AuxEndpointConfig describes an optional OpenAI-compatible endpoint used for
// low-cost auxiliary work: the routing classifier, and (once the evidence
// reducer lands) compression of large build/test logs. It may point at a
// different host and port than the main model.
//
// APIKey is deliberately excluded from JSON so a credential can never be
// serialized into ordinary config; it is read from the matching
// GOBOT_<ROLE>_API_KEY environment variable instead, exactly like Fusion.
//
// A block that is absent entirely means "no separate route": callers must fall
// back to the main model rather than invent an endpoint.
type AuxEndpointConfig struct {
	Endpoint      string `json:"endpoint,omitempty"`
	Model         string `json:"model,omitempty"`
	ContextLength int    `json:"context_length,omitempty"`

	// APIKey is populated from the environment, never from models.json.
	APIKey string `json:"-"`
}

// AuxRole identifies which auxiliary consumer owns an endpoint block.
type AuxRole string

const (
	// AuxReducer compresses oversized build/test logs.
	AuxReducer AuxRole = "reducer"
	// AuxRouter classifies the incoming prompt for tier routing.
	AuxRouter AuxRole = "router"
	// AuxMicro is the shared micro-model endpoint that backs the auxiliary
	// slots when a role has no dedicated block of its own.
	AuxMicro AuxRole = "micro"
	// AuxSafety screens a pending tool call for destructiveness / task drift.
	AuxSafety AuxRole = "safety"
	// AuxCompactor produces the extractive state summary for compaction.
	AuxCompactor AuxRole = "compactor"
)

// EnvAPIKey returns the environment variable that carries the bearer token for
// an auxiliary endpoint. Credentials are kept out of models.json on purpose.
func (r AuxRole) EnvAPIKey() string {
	return "GOBOT_" + strings.ToUpper(string(r)) + "_API_KEY"
}

// IsConfigured reports whether the block names an endpoint at all. A block that
// exists but names no endpoint is treated as unconfigured so callers fall back
// to the main model instead of sending requests to an empty URL.
func (a *AuxEndpointConfig) IsConfigured() bool {
	return a != nil && strings.TrimSpace(a.Endpoint) != ""
}

type ModelsConfig struct {
	RoutingModel string `json:"routing_model"`
	// Dialect selects the wire protocol for the main model endpoint:
	// "openai" (default) or "anthropic". See api_dialect.go.
	Dialect string `json:"dialect,omitempty"`
	// AgentSandbox wraps delegated external agents (ACP adapters) in ai-jail.
	AgentSandbox AgentSandboxConfig `json:"agent_sandbox,omitempty"`
	// AgentAdapter names the delegated ACP adapter; empty prefers claude-agent-acp,
	// then codex-acp, then gemini-acp when installed. See agent_adapter.go.
	AgentAdapter      string             `json:"agent_adapter,omitempty"`
	DefaultLocalModel string             `json:"default_local_model"`
	ComplexLocalModel string             `json:"complex_local_model"`
	Reducer           *AuxEndpointConfig `json:"reducer,omitempty"`
	Router            *AuxEndpointConfig `json:"router,omitempty"`
	Micro             *AuxEndpointConfig `json:"micro,omitempty"`
	Safety            *AuxEndpointConfig `json:"safety,omitempty"`
	Compactor         *AuxEndpointConfig `json:"compactor,omitempty"`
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
	// Dialect selects the wire protocol for this Fusion role independently:
	// "openai" (default) or "anthropic".
	Dialect string `json:"dialect,omitempty"`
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
		dialectValue := strings.TrimSpace(os.Getenv(prefix + "DIALECT"))
		if endpoint == "" && model == "" && apiKey == "" && contextValue == "" && dialectValue == "" {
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
		dialect, err := NormalizeDialect(dialectValue)
		if err != nil {
			return nil, fmt.Errorf("%sDIALECT: %w", prefix, err)
		}
		item.target.Dialect = dialect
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
			Dialect:           DialectOpenAI,
			AgentSandbox:      DefaultAgentSandboxConfig(),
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

	if err := normalizeAuxEndpoint(cfg.Reducer, AuxReducer); err != nil {
		return nil, fmt.Errorf("models.json \"reducer\": %w", err)
	}
	if err := normalizeAuxEndpoint(cfg.Router, AuxRouter); err != nil {
		return nil, fmt.Errorf("models.json \"router\": %w", err)
	}
	if err := normalizeAuxEndpoint(cfg.Micro, AuxMicro); err != nil {
		return nil, fmt.Errorf("models.json \"micro\": %w", err)
	}
	if err := normalizeAuxEndpoint(cfg.Safety, AuxSafety); err != nil {
		return nil, fmt.Errorf("models.json \"safety\": %w", err)
	}
	if err := normalizeAuxEndpoint(cfg.Compactor, AuxCompactor); err != nil {
		return nil, fmt.Errorf("models.json \"compactor\": %w", err)
	}
	if err := normalizeDialect(&cfg); err != nil {
		return nil, err
	}
	if err := resolveAgentSandbox(&cfg.AgentSandbox); err != nil {
		return nil, fmt.Errorf("models.json \"agent_sandbox\": %w", err)
	}
	if adapter := strings.TrimSpace(os.Getenv(AgentAdapterEnv)); adapter != "" {
		cfg.AgentAdapter = adapter
	}

	return &cfg, nil
}

// normalizeAuxEndpoint validates one optional auxiliary block and attaches its
// bearer token from the environment. It accepts three shapes:
//
//   - absent / empty block  -> unconfigured; the caller must use the main model
//   - model only            -> main endpoint, different model (the shape that
//     matters on a provider which serves a single model and therefore has no
//     cheaper tier to escalate to)
//   - endpoint + model      -> a separate host/port, which also requires an
//     explicit positive context_length, mirroring Fusion's strictness
//
// A partial block is an error rather than a silent fallback, so a typo cannot
// quietly send auxiliary traffic to the wrong host.
func normalizeAuxEndpoint(block *AuxEndpointConfig, role AuxRole) error {
	if block == nil {
		return nil
	}

	block.Endpoint = strings.TrimSpace(block.Endpoint)
	block.Model = strings.TrimSpace(block.Model)

	if block.Endpoint == "" {
		// No dedicated endpoint: either nothing is configured, or this is the
		// model-only shape where the main provider's context applies. Either way a
		// configured context_length would be misleading, so it is cleared.
		block.ContextLength = 0
		return nil
	}

	validated, err := ValidateProviderEndpoint(block.Endpoint)
	if err != nil {
		return fmt.Errorf("endpoint: %w", err)
	}
	block.Endpoint = validated
	if block.Model == "" {
		return fmt.Errorf("model is required when endpoint is set")
	}
	if block.ContextLength <= 0 {
		return fmt.Errorf("context_length must be a positive integer when endpoint is set")
	}

	block.APIKey = strings.TrimSpace(os.Getenv(role.EnvAPIKey()))
	return nil
}
