package main

import (
	"context"
	"testing"

	"gobot/pkg/config"
	"gobot/pkg/types"
)

type identityCaptureClient struct {
	request types.ChatRequest
}

func (c *identityCaptureClient) CallLLM(_ context.Context, req types.ChatRequest) (*types.ChatResponse, error) {
	c.request = req
	return &types.ChatResponse{Choices: []types.ChatChoice{{Message: types.Message{
		Role: "assistant", Content: `{"route":"default","reason":"simple task"}`,
	}}}}, nil
}

func TestClassifyWithRouterPropagatesRequestIdentity(t *testing.T) {
	client := &identityCaptureClient{}
	result := classifyWithRouter(context.Background(), client, &config.ModelsConfig{RoutingModel: "router"}, "fix typo", types.RequestIdentity{
		SessionID: "session-router", UserID: "user-router",
	})
	if result.Route != RouteDefault {
		t.Fatalf("unexpected route: %+v", result)
	}
	if client.request.SessionID != "session-router" || client.request.UserID != "user-router" || client.request.RequestID == "" {
		t.Fatalf("router request identity missing: %+v", client.request)
	}
}
