package config

import (
	"encoding/json"
	"os"
	"strings"
	"testing"
)

func setFusionEnv(t *testing.T, values map[string]string) {
	t.Helper()
	for _, role := range []string{"ORCHESTRATOR", "WORKER"} {
		for _, suffix := range []string{"ENDPOINT", "MODEL", "API_KEY", "CONTEXT_LENGTH"} {
			key := "GOBOT_FUSION_" + role + "_" + suffix
			old, exists := os.LookupEnv(key)
			_ = os.Unsetenv(key)
			t.Cleanup(func() {
				if exists {
					_ = os.Setenv(key, old)
				} else {
					_ = os.Unsetenv(key)
				}
			})
		}
	}
	for key, value := range values {
		if err := os.Setenv(key, value); err != nil {
			t.Fatal(err)
		}
	}
}

func TestLoadFusionProviderConfigFromEnvIsOptInAndIndependent(t *testing.T) {
	setFusionEnv(t, nil)
	cfg, err := LoadFusionProviderConfigFromEnv()
	if err != nil || cfg != nil {
		t.Fatalf("unset Fusion config = (%+v, %v), want (nil, nil)", cfg, err)
	}

	setFusionEnv(t, map[string]string{
		"GOBOT_FUSION_ORCHESTRATOR_ENDPOINT":       "https://orchestrator.example/v1/",
		"GOBOT_FUSION_ORCHESTRATOR_MODEL":          "planner-v2",
		"GOBOT_FUSION_ORCHESTRATOR_API_KEY":        "secret-orchestrator",
		"GOBOT_FUSION_ORCHESTRATOR_CONTEXT_LENGTH": "65536",
		"GOBOT_FUSION_WORKER_ENDPOINT":             "http://worker.example/v1",
		"GOBOT_FUSION_WORKER_MODEL":                "coder-v3",
		"GOBOT_FUSION_WORKER_CONTEXT_LENGTH":       "32768",
	})
	cfg, err = LoadFusionProviderConfigFromEnv()
	if err != nil {
		t.Fatal(err)
	}
	if cfg.Orchestrator.Endpoint != "https://orchestrator.example/v1" || cfg.Orchestrator.Model != "planner-v2" || cfg.Orchestrator.APIKey != "secret-orchestrator" || cfg.Orchestrator.ContextLength != 65536 {
		t.Fatalf("unexpected orchestrator config: %+v", cfg.Orchestrator)
	}
	if cfg.Worker.Endpoint != "http://worker.example/v1" || cfg.Worker.Model != "coder-v3" || cfg.Worker.APIKey != "" || cfg.Worker.ContextLength != 32768 {
		t.Fatalf("unexpected worker config: %+v", cfg.Worker)
	}
}

func TestLoadFusionProviderConfigRejectsIncompleteAndUnsafeValues(t *testing.T) {
	cases := []map[string]string{
		{"GOBOT_FUSION_WORKER_ENDPOINT": "https://worker.example/v1"},
		{"GOBOT_FUSION_WORKER_ENDPOINT": "https://worker.example/v1", "GOBOT_FUSION_WORKER_MODEL": "m"},
		{"GOBOT_FUSION_WORKER_ENDPOINT": "file:///tmp/model", "GOBOT_FUSION_WORKER_MODEL": "m", "GOBOT_FUSION_WORKER_CONTEXT_LENGTH": "1000"},
		{"GOBOT_FUSION_WORKER_ENDPOINT": "https://user:pass@worker.example/v1", "GOBOT_FUSION_WORKER_MODEL": "m", "GOBOT_FUSION_WORKER_CONTEXT_LENGTH": "1000"},
		{"GOBOT_FUSION_WORKER_ENDPOINT": "https://worker.example/v1?token=x", "GOBOT_FUSION_WORKER_MODEL": "m", "GOBOT_FUSION_WORKER_CONTEXT_LENGTH": "1000"},
		{"GOBOT_FUSION_WORKER_ENDPOINT": "https://worker.example/v1", "GOBOT_FUSION_WORKER_MODEL": "m", "GOBOT_FUSION_WORKER_CONTEXT_LENGTH": "0"},
	}
	for _, values := range cases {
		setFusionEnv(t, values)
		if cfg, err := LoadFusionProviderConfigFromEnv(); err == nil || cfg != nil {
			t.Fatalf("invalid settings accepted: %+v", values)
		}
	}
}

func TestFusionProviderConfigJSONOmitsCredential(t *testing.T) {
	data, err := json.Marshal(FusionProviderConfig{Worker: FusionEndpointConfig{Endpoint: "https://worker.example/v1", APIKey: "secret"}})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(data), "secret") || strings.Contains(string(data), "api_key") {
		t.Fatalf("credential appeared in serialized config: %s", data)
	}
}
