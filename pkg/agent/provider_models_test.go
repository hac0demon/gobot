package agent

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"gobot/pkg/config"
)

func TestParseProviderModels(t *testing.T) {
	cases := []struct {
		name    string
		body    string
		wantIDs []string
		wantCtx int
	}{
		{
			name:    "openai compatible list",
			body:    `{"object":"list","data":[{"id":"broadcom/gemma-4-26b-a4b","object":"model","context_length":32768}]}`,
			wantIDs: []string{"broadcom/gemma-4-26b-a4b"},
			wantCtx: 32768,
		},
		{
			name:    "single model provider with max_model_len",
			body:    `{"object":"list","data":[{"id":"ISTA-DASLab/Qwen3.8-Flash:Q2_0","object":"model","owned_by":"splash","max_model_len":262144}],"models":[{"name":"ISTA-DASLab/Qwen3.8-Flash:Q2_0","description":"Splash resident model"}]}`,
			wantIDs: []string{"ISTA-DASLab/Qwen3.8-Flash:Q2_0"},
			wantCtx: 262144,
		},
		{
			name:    "lm studio native list keeps resident models only",
			body:    `{"models":[{"type":"llm","key":"qwen3.8","display_name":"Qwen 3.8","quantization":{"name":"Q4_K_M"},"max_context_length":40960,"loaded_instances":[{"config":{"context_length":8192}}]},{"type":"llm","key":"never-loaded","max_context_length":32768,"loaded_instances":[]}]}`,
			wantIDs: []string{"qwen3.8"},
			wantCtx: 8192,
		},
		{
			name:    "ollama tag list",
			body:    `{"models":[{"name":"llama3.2:latest"},{"name":"embedder"}]}`,
			wantIDs: []string{"llama3.2:latest"},
			wantCtx: 0,
		},
		{
			name:    "bare array",
			body:    `[{"model_name":"mistral-7b","context_size":16384}]`,
			wantIDs: []string{"mistral-7b"},
			wantCtx: 16384,
		},
	}

	for _, tc := range cases {
		models, err := parseProviderModels([]byte(tc.body))
		if err != nil {
			t.Fatalf("%s: parse error: %v", tc.name, err)
		}
		if len(models) != len(tc.wantIDs) {
			t.Fatalf("%s: got %d models, want %d", tc.name, len(models), len(tc.wantIDs))
		}
		for i, want := range tc.wantIDs {
			if models[i].ID != want {
				t.Errorf("%s: model %d = %q, want %q", tc.name, i, models[i].ID, want)
			}
		}
		if models[0].ContextLength != tc.wantCtx {
			t.Errorf("%s: context length = %d, want %d", tc.name, models[0].ContextLength, tc.wantCtx)
		}
	}
}

func TestParseProviderModelsReadsReasoningLevels(t *testing.T) {
	models, err := parseProviderModels([]byte(`{"object":"list","data":[{"id":"ISTA-DASLab/Qwen3.8-Flash:Q2_0","object":"model","max_model_len":262144,"reasoning":{"thinks":true,"efforts":["xhigh","low","medium"],"default":"xhigh"}}]}`))
	if err != nil {
		t.Fatalf("parse error: %v", err)
	}
	if len(models) != 1 {
		t.Fatalf("got %d models, want 1", len(models))
	}
	model := models[0]
	if model.ReasoningEffortName != "xhigh" {
		t.Fatalf("default effort = %q, want xhigh", model.ReasoningEffortName)
	}
	want := []string{"low", "medium", "xhigh"}
	if len(model.ReasoningEfforts) != len(want) {
		t.Fatalf("efforts = %v, want %v", model.ReasoningEfforts, want)
	}
	for i, level := range want {
		if model.ReasoningEfforts[i] != level {
			t.Fatalf("efforts[%d] = %q, want %q", i, model.ReasoningEfforts[i], level)
		}
	}
}

func TestResolveModelTiersReportsThinkingLevels(t *testing.T) {
	tiers := ResolveModelTiers(nil, []ProviderModel{
		{ID: "qwen3.8-flash", ContextLength: 262144, ReasoningEfforts: []string{"low", "medium", "xhigh"}, ReasoningEffortName: "xhigh"},
	})

	if !tiers.SingleModel || tiers.ActiveModel != "qwen3.8-flash" {
		t.Fatalf("tiers = %+v, want the single model to be active", tiers)
	}
	if len(tiers.ReasoningEfforts) != 3 || tiers.ReasoningEffortDefault != "xhigh" {
		t.Fatalf("tiers = %+v, want the provider thinking levels", tiers)
	}
}

func TestParseProviderModelsRejectsNonModelResponses(t *testing.T) {
	for _, body := range []string{`{"object":"list","data":[]}`, `{"models":[]}`, `{"status":"ok"}`, `<html></html>`} {
		if _, err := parseProviderModels([]byte(body)); err == nil {
			t.Errorf("expected error for %q", body)
		}
	}
}

func TestResolveModelTiersCollapsesToSingleProviderModel(t *testing.T) {
	cfg := &config.ModelsConfig{
		RoutingModel:      "broadcom/gemma-4-e2b",
		DefaultLocalModel: "broadcom/gemma-4-26b-a4b",
		ComplexLocalModel: "broadcom/gemma-4-31b",
	}

	tiers := ResolveModelTiers(cfg, []ProviderModel{
		{ID: "ISTA-DASLab/Qwen3.8-Flash:Q2_0", ContextLength: 262144},
	})

	if tiers.ActiveModel != "ISTA-DASLab/Qwen3.8-Flash:Q2_0" {
		t.Fatalf("active model = %q, want the only provider model", tiers.ActiveModel)
	}
	if tiers.RoutingModel != "" || tiers.ComplexModel != "" {
		t.Fatalf("routing/escalation must be disabled for a single-model provider, got %q/%q", tiers.RoutingModel, tiers.ComplexModel)
	}
	if !tiers.SingleModel {
		t.Fatalf("SingleModel should be true")
	}
	if tiers.ContextLength != 262144 {
		t.Fatalf("context length = %d, want 262144", tiers.ContextLength)
	}
}

func TestResolveModelTiersKeepsAvailableTiers(t *testing.T) {
	cfg := &config.ModelsConfig{
		RoutingModel:      "gemma-e2b",
		DefaultLocalModel: "gemma-26b",
		ComplexLocalModel: "gemma-31b",
	}

	tiers := ResolveModelTiers(cfg, []ProviderModel{
		{ID: "gemma-e2b", ContextLength: 8192},
		{ID: "gemma-26b", ContextLength: 32768},
		{ID: "gemma-31b", ContextLength: 65536},
	})

	if tiers.ActiveModel != "gemma-26b" || tiers.RoutingModel != "gemma-e2b" || tiers.ComplexModel != "gemma-31b" {
		t.Fatalf("tiers = %+v, want all configured tiers preserved", tiers)
	}
	if tiers.ContextLength != 32768 {
		t.Fatalf("context length = %d, want 32768", tiers.ContextLength)
	}
	if tiers.SingleModel {
		t.Fatalf("SingleModel should be false with three models")
	}
}

func TestResolveModelTiersNeverPromotesRoutingModel(t *testing.T) {
	cfg := &config.ModelsConfig{
		RoutingModel:      "tiny-router",
		DefaultLocalModel: "absent-default",
		ComplexLocalModel: "big-model",
	}

	tiers := ResolveModelTiers(cfg, []ProviderModel{
		{ID: "tiny-router", ContextLength: 4096},
		{ID: "mid-model", ContextLength: 16384},
		{ID: "big-model", ContextLength: 32768},
	})

	if tiers.ActiveModel != "big-model" {
		t.Fatalf("active model = %q, want the strongest available model", tiers.ActiveModel)
	}
	if tiers.RoutingModel != "tiny-router" {
		t.Fatalf("routing model = %q, want the configured router to stay usable", tiers.RoutingModel)
	}
	if tiers.ComplexModel != "" {
		t.Fatalf("escalation model = %q, want it disabled because it is the active model", tiers.ComplexModel)
	}
}

func TestResolveModelTiersSkipsRoutingModelWhenDefaultIsAbsent(t *testing.T) {
	cfg := &config.ModelsConfig{
		RoutingModel:      "tiny-router",
		DefaultLocalModel: "absent-default",
	}

	tiers := ResolveModelTiers(cfg, []ProviderModel{
		{ID: "tiny-router", ContextLength: 4096},
		{ID: "only-other-model", ContextLength: 20480},
	})

	if tiers.ActiveModel != "only-other-model" || tiers.RoutingModel != "tiny-router" || tiers.ComplexModel != "" {
		t.Fatalf("tiers = %+v, want the non-routing model as active with the router kept", tiers)
	}
}

func TestResolveModelTiersWithoutDiscoveryKeepsConfiguredModel(t *testing.T) {
	cfg := &config.ModelsConfig{DefaultLocalModel: "configured-model"}
	tiers := ResolveModelTiers(cfg, nil)

	if tiers.ActiveModel != "configured-model" || tiers.SingleModel {
		t.Fatalf("tiers = %+v, want the configured model with no discovery data", tiers)
	}
}

func TestDiscoverProviderModelsMergesNativeMetadata(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			_, _ = w.Write([]byte(`{"object":"list","data":[{"id":"single-local-model","object":"model"}]}`))
		case "/api/v1/models":
			_, _ = w.Write([]byte(`{"models":[{"type":"llm","key":"single-local-model","display_name":"Single Local","quantization":{"name":"Q4_K_M"},"loaded_instances":[{"config":{"context_length":131072}}]}]}`))
		default:
			w.WriteHeader(http.StatusNotFound)
		}
	}))
	defer server.Close()

	models, err := DiscoverProviderModels(server.Client(), server.URL+"/v1")
	if err != nil {
		t.Fatalf("discover models: %v", err)
	}
	if len(models) != 1 {
		t.Fatalf("got %d models, want 1", len(models))
	}
	model := models[0]
	if model.ID != "single-local-model" || model.DisplayName != "Single Local" || model.Quantization != "Q4_K_M" || model.ContextLength != 131072 {
		t.Fatalf("got %+v, want the merged provider metadata", model)
	}
}

func TestDiscoverProviderModelsUsesNativeEndpointWhenOpenAIListIsAbsent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/tags" {
			_, _ = w.Write([]byte(`{"models":[{"name":"single-local-model","context_length":131072}]}`))
			return
		}
		w.WriteHeader(http.StatusNotFound)
	}))
	defer server.Close()

	models, err := DiscoverProviderModels(server.Client(), server.URL+"/v1")
	if err != nil {
		t.Fatalf("discover models: %v", err)
	}
	if len(models) != 1 || models[0].ID != "single-local-model" || models[0].ContextLength != 131072 {
		t.Fatalf("got %+v, want the single Ollama-style model", models)
	}
}

func TestDiscoverProviderModelsReportsFailure(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
	}))
	defer server.Close()

	_, err := DiscoverProviderModels(server.Client(), server.URL+"/v1")
	if err == nil {
		t.Fatalf("expected a discovery error when every endpoint is unavailable")
	}
	for _, path := range []string{"/v1/models", "/api/v1/models", "/api/tags"} {
		if !strings.Contains(err.Error(), path) {
			t.Fatalf("error %q should mention the attempted endpoint %s", err.Error(), path)
		}
	}
}
