package agent

import (
	"fmt"
	"net/http"

	"gobot/pkg/config"
	"gobot/pkg/types"
)

// AuxRoute is the resolved endpoint/model that an auxiliary consumer
// (routing classifier, and later the evidence reducer) should call.
//
// SeparateRoute is false when no auxiliary endpoint is configured, in which
// case Client and ModelID are exactly the caller's own main route. Callers must
// treat "unconfigured" as "use the main model", never as an error and never as
// an empty endpoint.
type AuxRoute struct {
	Client        types.LLMClient
	ModelID       string
	ContextLength int
	SeparateRoute bool
	// Slot is the server-side persistent KV slot id (== the role name), carried
	// on the standard OpenAI "user" field as "slot-<slot>". Empty for main-model
	// traffic.
	Slot string
}

// auxBlock returns the configuration block owned by a role, or nil when the
// whole config is missing. A nil result means "no auxiliary route configured".
func auxBlock(cfg *config.ModelsConfig, role config.AuxRole) *config.AuxEndpointConfig {
	if cfg == nil {
		return nil
	}
	var block *config.AuxEndpointConfig
	switch role {
	case config.AuxReducer:
		block = cfg.Reducer
	case config.AuxRouter:
		block = cfg.Router
	case config.AuxSafety:
		block = cfg.Safety
	case config.AuxCompactor:
		block = cfg.Compactor
	case config.AuxMicro:
		block = cfg.Micro
	}
	if block != nil {
		return block
	}
	// A role with no dedicated block falls back to the shared micro endpoint.
	// The micro role itself has no further fallback.
	if role != config.AuxMicro {
		return cfg.Micro
	}
	return nil
}

// ResolveAuxRoute picks the client and model id for an auxiliary role.
//
// Fallback order:
//  1. endpoint configured -> a dedicated client on that host/port with its own
//     bearer token. When httpClient is nil a dedicated *http.Client is built,
//     because escalation mutates the main client's timeout and auxiliary
//     traffic must not inherit those mutations; a caller that does pass a
//     client is explicitly opting into sharing it.
//  2. model only -> the caller's own client with a different model id. This is
//     the shape that matters on a provider that serves a single model and so
//     has no cheaper tier: the endpoint is shared, SeparateRoute stays false.
//  3. nothing configured -> the caller's own client and model id unchanged.
//
// An endpoint that fails validation is returned as an error rather than being
// silently ignored, so a typo cannot quietly redirect auxiliary traffic.
func ResolveAuxRoute(
	cfg *config.ModelsConfig,
	role config.AuxRole,
	mainClient types.LLMClient,
	mainModelID string,
	httpClient *http.Client,
	timeoutSec int,
) (AuxRoute, error) {
	slot := string(role)

	block := auxBlock(cfg, role)
	if block == nil {
		// Nothing configured: use the main model and do NOT tag it with a slot,
		// so main-model traffic never carries a cache-namespace "user" value.
		return AuxRoute{Client: mainClient, ModelID: mainModelID}, nil
	}

	if !block.IsConfigured() {
		// Model-only shape: same host, different model. Tag a private copy of the
		// client so the slot "user" value reaches only auxiliary calls, never main
		// traffic.
		route := AuxRoute{Client: mainClient, ModelID: mainModelID, Slot: slot}
		if block.Model != "" {
			route.ModelID = block.Model
		}
		route.Client = withAuxSlot(mainClient, slot)
		return route, nil
	}

	if block.Model == "" {
		return AuxRoute{}, fmt.Errorf("auxiliary %s endpoint %q has no model id", role, block.Endpoint)
	}

	if httpClient == nil {
		if timeoutSec <= 0 {
			timeoutSec = 1200
		}
		httpClient = NewConfiguredHTTPClient(timeoutSec)
	}

	client, err := NewProviderLLMClient(httpClient, block.Endpoint, block.APIKey)
	if err != nil {
		return AuxRoute{}, fmt.Errorf("auxiliary %s endpoint: %w", role, err)
	}
	client.Slot = slot

	return AuxRoute{
		Client:        client,
		ModelID:       block.Model,
		ContextLength: block.ContextLength,
		SeparateRoute: true,
		Slot:          slot,
	}, nil
}

// withAuxSlot returns a slot-tagged copy of an OpenAI-compatible client so the
// slot "user" value reaches only auxiliary calls. A non-DefaultLLMClient is
// returned unchanged because its request construction is opaque to us.
func withAuxSlot(client types.LLMClient, slot string) types.LLMClient {
	if slot == "" {
		return client
	}
	if dc, ok := client.(*DefaultLLMClient); ok {
		tagged := *dc
		tagged.Slot = slot
		return &tagged
	}
	return client
}
