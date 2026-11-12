package agent

import (
	"context"
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"gobot/pkg/config"
	"gobot/pkg/types"
)

type stubAuxLLMClient struct {
	seenModel string
}

func (s *stubAuxLLMClient) CallLLM(ctx context.Context, req types.ChatRequest) (*types.ChatResponse, error) {
	s.seenModel = req.Model
	return &types.ChatResponse{}, nil
}

func TestResolveAuxRouteUsesMainModelWhenUnconfigured(t *testing.T) {
	main := &stubAuxLLMClient{}

	for _, cfg := range []*config.ModelsConfig{
		nil,
		{},
		{Reducer: &config.AuxEndpointConfig{}},
	} {
		route, err := ResolveAuxRoute(cfg, config.AuxReducer, main, "main-model", nil, 15)
		if err != nil {
			t.Fatalf("ResolveAuxRoute() = %v, want nil", err)
		}
		if route.SeparateRoute {
			t.Errorf("SeparateRoute = true for an unconfigured block")
		}
		if route.ModelID != "main-model" {
			t.Errorf("ModelID = %q, want main-model", route.ModelID)
		}
		if route.Client != types.LLMClient(main) {
			t.Errorf("Client is not the caller's main client")
		}
	}
}

func TestResolveAuxRouteModelOnlyKeepsMainEndpoint(t *testing.T) {
	main := &stubAuxLLMClient{}
	cfg := &config.ModelsConfig{Reducer: &config.AuxEndpointConfig{Model: "small-model"}}

	route, err := ResolveAuxRoute(cfg, config.AuxReducer, main, "main-model", nil, 15)
	if err != nil {
		t.Fatalf("ResolveAuxRoute() = %v, want nil", err)
	}
	if route.SeparateRoute {
		t.Errorf("SeparateRoute = true, want false when only a model is configured")
	}
	if route.ModelID != "small-model" {
		t.Errorf("ModelID = %q, want small-model", route.ModelID)
	}
	if route.Client != types.LLMClient(main) {
		t.Errorf("Client is not the caller's main client for a model-only block")
	}

	if _, err := main.CallLLM(context.Background(), types.ChatRequest{Model: route.ModelID}); err != nil {
		t.Fatalf("CallLLM: %v", err)
	}
	if main.seenModel != "small-model" {
		t.Errorf("client received model %q, want small-model", main.seenModel)
	}
}

func TestResolveAuxRouteSeparateEndpoint(t *testing.T) {
	main := &stubAuxLLMClient{}
	cfg := &config.ModelsConfig{
		Reducer: &config.AuxEndpointConfig{
			Endpoint:      "http://127.0.0.1:8081/v1",
			Model:         "small-model",
			ContextLength: 4096,
			APIKey:        "aux-token",
		},
	}

	route, err := ResolveAuxRoute(cfg, config.AuxReducer, main, "main-model", nil, 15)
	if err != nil {
		t.Fatalf("ResolveAuxRoute() = %v, want nil", err)
	}
	if !route.SeparateRoute {
		t.Fatalf("SeparateRoute = false, want true")
	}
	if route.ModelID != "small-model" {
		t.Errorf("ModelID = %q, want small-model", route.ModelID)
	}
	if route.ContextLength != 4096 {
		t.Errorf("ContextLength = %d, want 4096", route.ContextLength)
	}
	if route.Client == types.LLMClient(main) {
		t.Errorf("Client reuses the main client for a separate endpoint")
	}

	client, ok := route.Client.(*DefaultLLMClient)
	if !ok {
		t.Fatalf("Client type = %T, want *DefaultLLMClient", route.Client)
	}
	if client.BaseURL != "http://127.0.0.1:8081/v1" {
		t.Errorf("BaseURL = %q, want http://127.0.0.1:8081/v1", client.BaseURL)
	}

	target, err := client.chatCompletionsURL()
	if err != nil {
		t.Fatalf("chatCompletionsURL: %v", err)
	}
	if target != "http://127.0.0.1:8081/v1/chat/completions" {
		t.Errorf("chat completions URL = %q, want the aux host", target)
	}

	req, err := http.NewRequest(http.MethodPost, target, nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	client.authorizeRequest(req)
	if got := req.Header.Get("Authorization"); got != "Bearer aux-token" {
		t.Errorf("Authorization = %q, want the aux bearer token", got)
	}
}

func TestResolveAuxRouteSelectsBlockByRole(t *testing.T) {
	main := &stubAuxLLMClient{}
	cfg := &config.ModelsConfig{
		Reducer: &config.AuxEndpointConfig{Model: "reduce-model"},
		Router:  &config.AuxEndpointConfig{Model: "route-model"},
	}

	reducer, err := ResolveAuxRoute(cfg, config.AuxReducer, main, "main-model", nil, 15)
	if err != nil {
		t.Fatalf("reducer ResolveAuxRoute() = %v, want nil", err)
	}
	if reducer.ModelID != "reduce-model" {
		t.Errorf("reducer ModelID = %q, want reduce-model", reducer.ModelID)
	}

	router, err := ResolveAuxRoute(cfg, config.AuxRouter, main, "main-model", nil, 15)
	if err != nil {
		t.Fatalf("router ResolveAuxRoute() = %v, want nil", err)
	}
	if router.ModelID != "route-model" {
		t.Errorf("router ModelID = %q, want route-model", router.ModelID)
	}
}

func TestResolveAuxRouteRejectsEndpointWithoutModel(t *testing.T) {
	main := &stubAuxLLMClient{}
	cfg := &config.ModelsConfig{
		Reducer: &config.AuxEndpointConfig{Endpoint: "http://127.0.0.1:8081/v1", ContextLength: 4096},
	}

	route, err := ResolveAuxRoute(cfg, config.AuxReducer, main, "main-model", nil, 15)
	if err == nil {
		t.Fatalf("ResolveAuxRoute() = %+v, want an error for an endpoint with no model id", route)
	}
	// A rejected endpoint must not silently degrade to the main model: the route
	// is returned zeroed so a caller that ignores the error cannot send auxiliary
	// traffic anywhere.
	if route.Client != nil || route.ModelID != "" {
		t.Errorf("failed resolution must leave the route zeroed, got model %q with client %v", route.ModelID, route.Client)
	}
}

func TestResolveAuxRouteRejectsUnsafeEndpoint(t *testing.T) {
	main := &stubAuxLLMClient{}
	cfg := &config.ModelsConfig{
		Router: &config.AuxEndpointConfig{Endpoint: "http://user:pw@127.0.0.1:8081/v1", Model: "small-model", ContextLength: 4096},
	}

	if _, err := ResolveAuxRoute(cfg, config.AuxRouter, main, "main-model", nil, 15); err == nil {
		t.Fatal("ResolveAuxRoute() = nil, want an error for an endpoint with credentials")
	}
}

func TestResolveAuxRouteUnconfiguredLeavesSlotEmpty(t *testing.T) {
	main := &stubAuxLLMClient{}

	route, err := ResolveAuxRoute(&config.ModelsConfig{}, config.AuxSafety, main, "main-model", nil, 15)
	if err != nil {
		t.Fatalf("ResolveAuxRoute() = %v, want nil", err)
	}
	// Main-model traffic must never carry a slot tag.
	if route.Slot != "" {
		t.Errorf("Slot = %q, want empty when nothing is configured", route.Slot)
	}
	if route.Client != types.LLMClient(main) {
		t.Errorf("Client is not the caller's main client")
	}
}

func TestResolveAuxRouteSafetyCompactorFallBackToMicro(t *testing.T) {
	main := &stubAuxLLMClient{}
	cfg := &config.ModelsConfig{Micro: &config.AuxEndpointConfig{Model: "micro-model"}}

	for _, tc := range []struct {
		role config.AuxRole
		slot string
	}{
		{config.AuxSafety, "safety"},
		{config.AuxCompactor, "compactor"},
		{config.AuxReducer, "reducer"},
	} {
		route, err := ResolveAuxRoute(cfg, tc.role, main, "main-model", nil, 15)
		if err != nil {
			t.Fatalf("%s ResolveAuxRoute() = %v, want nil", tc.role, err)
		}
		if route.ModelID != "micro-model" {
			t.Errorf("%s: ModelID = %q, want micro-model (fallback to Micro)", tc.role, route.ModelID)
		}
		if route.Slot != tc.slot {
			t.Errorf("%s: Slot = %q, want %q", tc.role, route.Slot, tc.slot)
		}
		// A stub main client is not a DefaultLLMClient, so it is returned
		// unchanged; the slot is still reported on the route.
		if route.Client != types.LLMClient(main) {
			t.Errorf("%s: Client changed for a non-DefaultLLMClient main route", tc.role)
		}
	}
}

func TestResolveAuxRouteSeparateMicroEndpointSetsSlot(t *testing.T) {
	main := &stubAuxLLMClient{}
	cfg := &config.ModelsConfig{
		Micro: &config.AuxEndpointConfig{
			Endpoint:      "http://127.0.0.1:8081/v1",
			Model:         "micro-model",
			ContextLength: 262144,
			APIKey:        "micro-token",
		},
	}

	route, err := ResolveAuxRoute(cfg, config.AuxReducer, main, "main-model", nil, 15)
	if err != nil {
		t.Fatalf("ResolveAuxRoute() = %v, want nil", err)
	}
	if !route.SeparateRoute {
		t.Fatalf("SeparateRoute = false, want true for a separate micro endpoint")
	}
	if route.Slot != "reducer" {
		t.Errorf("Slot = %q, want reducer", route.Slot)
	}
	client, ok := route.Client.(*DefaultLLMClient)
	if !ok {
		t.Fatalf("Client type = %T, want *DefaultLLMClient", route.Client)
	}
	if client.Slot != "reducer" {
		t.Errorf("client.Slot = %q, want reducer", client.Slot)
	}
	req, err := http.NewRequest(http.MethodPost, "http://127.0.0.1:8081/v1/chat/completions", nil)
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}
	client.authorizeRequest(req)
	if got := req.Header.Get("X-Gobot-Slot"); got != "" {
		t.Errorf("X-Gobot-Slot = %q, want empty (the slot now travels on the standard user field)", got)
	}
	if got := auxUserForSlot(client.Slot); got != "slot-reducer" {
		t.Errorf("auxUserForSlot = %q, want slot-reducer", got)
	}
	out := PreparePayloadForGemmaTemplate(types.ChatRequest{Model: "m", User: auxUserForSlot(client.Slot)})
	body, err := json.Marshal(out)
	if err != nil {
		t.Fatalf("marshal outbound: %v", err)
	}
	if !strings.Contains(string(body), `"user":"slot-reducer"`) {
		t.Errorf("outbound body missing user field: %s", body)
	}
}

func TestResolveAuxRouteModelOnlyTagsPrivateClientCopy(t *testing.T) {
	// A real DefaultLLMClient main route must not be mutated by an aux slot;
	// the route gets a tagged copy while the shared main client stays clean.
	main := &DefaultLLMClient{BaseURL: "http://127.0.0.1:1234/v1"}
	cfg := &config.ModelsConfig{Reducer: &config.AuxEndpointConfig{Model: "small-model"}}

	route, err := ResolveAuxRoute(cfg, config.AuxReducer, main, "main-model", nil, 15)
	if err != nil {
		t.Fatalf("ResolveAuxRoute() = %v, want nil", err)
	}
	if route.Client == types.LLMClient(main) {
		t.Errorf("Client is the shared main client, want a slot-tagged copy")
	}
	tagged, ok := route.Client.(*DefaultLLMClient)
	if !ok {
		t.Fatalf("route.Client type = %T, want *DefaultLLMClient", route.Client)
	}
	if tagged.Slot != "reducer" {
		t.Errorf("copy Slot = %q, want reducer", tagged.Slot)
	}
	if main.Slot != "" {
		t.Errorf("shared main client was mutated: main.Slot = %q, want empty", main.Slot)
	}
}
