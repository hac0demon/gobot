package config

import (
	"encoding/json"
	"strings"
	"testing"
)

func TestAuxRoleEnvAPIKeyNames(t *testing.T) {
	if got := AuxReducer.EnvAPIKey(); got != "GOBOT_REDUCER_API_KEY" {
		t.Fatalf("reducer env var = %q, want GOBOT_REDUCER_API_KEY", got)
	}
	if got := AuxRouter.EnvAPIKey(); got != "GOBOT_ROUTER_API_KEY" {
		t.Fatalf("router env var = %q, want GOBOT_ROUTER_API_KEY", got)
	}
}

func TestNormalizeAuxEndpointAcceptedShapes(t *testing.T) {
	cases := []struct {
		name         string
		block        *AuxEndpointConfig
		wantEndpoint string
		wantModel    string
		wantContext  int
		wantConfig   bool
	}{
		{
			name:  "nil block is unconfigured",
			block: nil,
		},
		{
			name:  "empty block is unconfigured",
			block: &AuxEndpointConfig{},
		},
		{
			name:  "model only keeps the main endpoint",
			block: &AuxEndpointConfig{Model: "small-model", ContextLength: 9999},
			// ContextLength is meaningless without an endpoint, so it is cleared
			// rather than silently overriding the main provider's context.
			wantModel:   "small-model",
			wantContext: 0,
		},
		{
			name:         "endpoint plus model normalizes the trailing slash",
			block:        &AuxEndpointConfig{Endpoint: "http://127.0.0.1:8081/v1/", Model: "small-model", ContextLength: 32768},
			wantEndpoint: "http://127.0.0.1:8081/v1",
			wantModel:    "small-model",
			wantContext:  32768,
			wantConfig:   true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if err := normalizeAuxEndpoint(tc.block, AuxReducer); err != nil {
				t.Fatalf("normalizeAuxEndpoint() = %v, want nil", err)
			}
			if tc.block == nil {
				return
			}
			if tc.block.Endpoint != tc.wantEndpoint {
				t.Errorf("Endpoint = %q, want %q", tc.block.Endpoint, tc.wantEndpoint)
			}
			if tc.block.Model != tc.wantModel {
				t.Errorf("Model = %q, want %q", tc.block.Model, tc.wantModel)
			}
			if tc.block.ContextLength != tc.wantContext {
				t.Errorf("ContextLength = %d, want %d", tc.block.ContextLength, tc.wantContext)
			}
			if tc.block.IsConfigured() != tc.wantConfig {
				t.Errorf("IsConfigured() = %v, want %v", tc.block.IsConfigured(), tc.wantConfig)
			}
		})
	}
}

func TestNormalizeAuxEndpointRejectsPartialBlocks(t *testing.T) {
	cases := []struct {
		name    string
		block   *AuxEndpointConfig
		wantSub string
	}{
		{
			name:    "endpoint without a model",
			block:   &AuxEndpointConfig{Endpoint: "http://127.0.0.1:8081/v1", ContextLength: 1024},
			wantSub: "model is required",
		},
		{
			name:    "endpoint without a positive context length",
			block:   &AuxEndpointConfig{Endpoint: "http://127.0.0.1:8081/v1", Model: "small-model"},
			wantSub: "context_length",
		},
		{
			name:    "non-http scheme",
			block:   &AuxEndpointConfig{Endpoint: "file:///tmp/x", Model: "small-model", ContextLength: 1024},
			wantSub: "endpoint",
		},
		{
			name:    "embedded credentials",
			block:   &AuxEndpointConfig{Endpoint: "http://user:pw@127.0.0.1:8081/v1", Model: "small-model", ContextLength: 1024},
			wantSub: "endpoint",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			err := normalizeAuxEndpoint(tc.block, AuxRouter)
			if err == nil {
				t.Fatalf("normalizeAuxEndpoint() = nil, want error containing %q", tc.wantSub)
			}
			if !strings.Contains(err.Error(), tc.wantSub) {
				t.Errorf("error = %q, want it to contain %q", err, tc.wantSub)
			}
		})
	}
}

func TestAuxAPIKeyComesFromEnvAndNeverSerializes(t *testing.T) {
	t.Setenv(AuxReducer.EnvAPIKey(), "secret-token")

	block := &AuxEndpointConfig{
		Endpoint:      "http://127.0.0.1:8081/v1",
		Model:         "small-model",
		ContextLength: 1024,
	}
	if err := normalizeAuxEndpoint(block, AuxReducer); err != nil {
		t.Fatalf("normalizeAuxEndpoint() = %v, want nil", err)
	}
	if block.APIKey != "secret-token" {
		t.Fatalf("APIKey = %q, want the value from %s", block.APIKey, AuxReducer.EnvAPIKey())
	}

	data, err := json.Marshal(block)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if strings.Contains(string(data), "secret-token") {
		t.Fatalf("credential leaked into serialized config: %s", data)
	}
}

func TestAuxEndpointConfigOmittedWhenAbsent(t *testing.T) {
	cfg := ModelsConfig{
		RoutingModel:      "r",
		DefaultLocalModel: "d",
		ComplexLocalModel: "c",
	}
	data, err := json.Marshal(cfg)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	for _, key := range []string{"reducer", "router", "micro", "safety", "compactor"} {
		if strings.Contains(string(data), key) {
			t.Errorf("default config should not mention %q, got %s", key, data)
		}
	}
}

func TestAuxMicroEnvKeyAndSerialization(t *testing.T) {
	t.Setenv(AuxMicro.EnvAPIKey(), "micro-secret")

	block := &AuxEndpointConfig{
		Endpoint:      "http://127.0.0.1:8081/v1",
		Model:         "micro-model",
		ContextLength: 262144,
	}
	if err := normalizeAuxEndpoint(block, AuxMicro); err != nil {
		t.Fatalf("normalizeAuxEndpoint() = %v, want nil", err)
	}
	if block.APIKey != "micro-secret" {
		t.Fatalf("APIKey = %q, want the value from %s", block.APIKey, AuxMicro.EnvAPIKey())
	}

	cfg := ModelsConfig{
		RoutingModel:      "r",
		DefaultLocalModel: "d",
		ComplexLocalModel: "c",
		Micro:             block,
	}
	data, err := json.Marshal(cfg)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if !strings.Contains(string(data), "\"micro\"") {
		t.Errorf("configured micro block should serialize, got %s", data)
	}
	if strings.Contains(string(data), "micro-secret") {
		t.Fatalf("credential leaked into serialized config: %s", data)
	}
}
