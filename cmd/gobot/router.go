package main

import (
	"context"
	"encoding/json"
	"fmt"
	"gobot/pkg/agent"
	"gobot/pkg/config"
	"gobot/pkg/prompts"
	"gobot/pkg/types"
	"regexp"
	"strings"
	"time"
)

// routerTimeout bounds the classifier call. Routing is an optimisation, so both
// transport failures and unusable configuration fail open to the default tier.
const routerTimeout = 15 * time.Second

// routerTimeoutSec mirrors routerTimeout for the auxiliary HTTP client so the
// classifier's transport timeout cannot exceed its context deadline.
const routerTimeoutSec = 15

type RouteDecision string

const (
	RouteDefault RouteDecision = "default"
	RouteComplex RouteDecision = "complex"
	RouteClaude  RouteDecision = "claude"
)

type RouterResult struct {
	Route  RouteDecision `json:"route"`
	Reason string        `json:"reason"`
}

var fastPathDefaultPattern = regexp.MustCompile(
	`(?i)^(explain\b|what\s+does\b|how\s+does\b|write\s+a\s+(python|bash|go|js|ts|sh)\s+script|` +
		`fix\s+typo\b|add\s+comments?\b|format\b|refactor\s+this\s+function\b)`,
)

func fastPathCheck(input string) (RouteDecision, bool) {
	trimmed := strings.TrimSpace(input)

	if fastPathDefaultPattern.MatchString(trimmed) {
		return RouteDefault, true
	}

	if strings.Contains(trimmed, "edit ") && !strings.Contains(trimmed, "architecture") && !strings.Contains(trimmed, "system") {
		lines := strings.Split(trimmed, "\n")
		if len(lines) < 10 {
			return RouteDefault, true
		}
	}

	return "", false
}

func classifyWithRouter(
	ctx context.Context,
	llmClient types.LLMClient,
	modelsCfg *config.ModelsConfig,
	userPrompt string,
	identity types.RequestIdentity,
) RouterResult {
	routerSystemPrompt := prompts.RouterSingleShotPrompt()

	// The classifier may live on a different host/port than the main model. When
	// no "router" block is configured this returns the caller's own client and
	// modelsCfg.RoutingModel, which preserves the previous behaviour exactly.
	route, routeErr := agent.ResolveAuxRoute(
		modelsCfg, config.AuxRouter, llmClient, modelsCfg.RoutingModel, nil, routerTimeoutSec,
	)
	if routeErr != nil {
		return RouterResult{Route: RouteDefault, Reason: fmt.Sprintf("Router endpoint configuration failed fallback: %v", routeErr)}
	}

	reqPayload := types.ChatRequest{
		Model: route.ModelID,
		Messages: []types.Message{
			{Role: "system", Content: routerSystemPrompt},
			{Role: "user", Content: userPrompt},
		},
		Temperature: 0.0,
	}
	reqPayload = agent.PrepareRequestMetadata(reqPayload, identity)

	routerCtx, cancel := context.WithTimeout(ctx, routerTimeout)
	defer cancel()

	chatResp, err := route.Client.CallLLM(routerCtx, reqPayload)
	if err != nil || len(chatResp.Choices) == 0 {
		return RouterResult{Route: RouteDefault, Reason: "Router request failed fallback"}
	}

	content := agent.CleanModelResponseContent(chatResp.Choices[0].Message.Content)

	if strings.HasPrefix(content, "```") {
		content = regexp.MustCompile("(?s)```(?:json)?\n?(.*?)\n?```").ReplaceAllString(content, "$1")
	}

	var res RouterResult
	if err := json.Unmarshal([]byte(content), &res); err == nil && res.Route != "" {
		return res
	}

	lowerContent := strings.ToLower(content)
	if strings.Contains(lowerContent, `"route": "claude"`) || strings.Contains(lowerContent, "claude") {
		return RouterResult{Route: RouteClaude, Reason: "Extracted via pattern match"}
	}
	if strings.Contains(lowerContent, `"route": "complex"`) || strings.Contains(lowerContent, "complex") {
		return RouterResult{Route: RouteComplex, Reason: "Extracted via pattern match"}
	}

	return RouterResult{Route: RouteDefault, Reason: "Default fallback"}
}
