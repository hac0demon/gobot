package main

import (
	"context"
	"encoding/json"
	"gobot/pkg/config"
	"gobot/pkg/types"
	"regexp"
	"strings"
	"time"
)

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
) RouterResult {
	routerSystemPrompt := `You are an AI task routing classifier for a software engineering assistant.
Analyze the user prompt and classify it into exactly ONE route:
1. "default": Standard single-file edits, local code adjustments, unit test additions, or simple bug fixes.
2. "complex": Intricate architectural changes, multi-file refactoring, deep algorithmic work, or high-reasoning tasks.
3. "claude": Full-system rewrites, multi-module architectural migrations, or tasks requiring frontier capability beyond local models.

Respond STRICTLY with valid JSON in this exact structure:
{"route": "default"|"complex"|"claude", "reason": "brief explanation"}`

	reqPayload := types.ChatRequest{
		Model: modelsCfg.RoutingModel,
		Messages: []types.Message{
			{Role: "system", Content: routerSystemPrompt},
			{Role: "user", Content: userPrompt},
		},
		Temperature: 0.0,
	}

	routerCtx, cancel := context.WithTimeout(ctx, 15*time.Second)
	defer cancel()

	chatResp, err := llmClient.CallLLM(routerCtx, reqPayload)
	if err != nil || len(chatResp.Choices) == 0 {
		return RouterResult{Route: RouteDefault, Reason: "Router request failed fallback"}
	}

	content := strings.TrimSpace(chatResp.Choices[0].Message.Content)

	thinkRegex := regexp.MustCompile(`(?s)<think>.*?</think>`)
	content = strings.TrimSpace(thinkRegex.ReplaceAllString(content, ""))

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
