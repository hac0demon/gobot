package agent

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"gobot/pkg/config"
	"gobot/pkg/tools"
	"gobot/pkg/types"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strings"
	"sync"
	"time"
)

const maxPackageBundleBytes int64 = 30 * 1024 // 30 KB threshold for local LLM efficiency
const defaultLMStudioURL = "http://localhost:1234/v1"

var (
	prewarmedModels = make(map[string]bool)
	prewarmMutex    sync.Mutex
	xmlTagRe        = regexp.MustCompile(`<[^>]+>`)
)

type V1ModelItem struct {
	ID            string `json:"id"`
	Object        string `json:"object"`
	Created       int64  `json:"created"`
	OwnedBy       string `json:"owned_by"`
	ContextLength int64  `json:"context_length,omitempty"`
	ContextSize   int64  `json:"context_size,omitempty"`
	MaxModelLen   int64  `json:"max_model_len,omitempty"`
	MaxContextLen int64  `json:"max_context_length,omitempty"`
}

type V1ModelsResponse struct {
	Object string        `json:"object"`
	Data   []V1ModelItem `json:"data"`
}

type ApiV1Quantization struct {
	Name string `json:"name"`
}

type ApiV1InstanceConfig struct {
	ContextLength int `json:"context_length"`
}

type ApiV1LoadedInstance struct {
	ID     string              `json:"id"`
	Config ApiV1InstanceConfig `json:"config"`
}

type ApiV1ModelItem struct {
	Type             string                `json:"type"`
	Key              string                `json:"key"`
	DisplayName      string                `json:"display_name"`
	Quantization     ApiV1Quantization     `json:"quantization"`
	MaxContextLength int                   `json:"max_context_length"`
	SelectedVariant  string                `json:"selected_variant"`
	LoadedInstances  []ApiV1LoadedInstance `json:"loaded_instances"`
}

type ApiV1ModelsResponse struct {
	Models []ApiV1ModelItem `json:"models"`
}

type OutboundFunctionCall struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
}

type OutboundToolCall struct {
	ID       string               `json:"id"`
	Type     string               `json:"type"`
	Function OutboundFunctionCall `json:"function"`
}

type OutboundMessage struct {
	Role             string             `json:"role"`
	Name             string             `json:"name,omitempty"`
	Content          string             `json:"content"`
	ReasoningContent string             `json:"reasoning_content,omitempty"`
	ToolCallID       string             `json:"tool_call_id,omitempty"`
	ToolCalls        []OutboundToolCall `json:"tool_calls,omitempty"`
}

type OutboundChatRequest struct {
	Model              string            `json:"model"`
	Messages           []OutboundMessage `json:"messages"`
	SessionID          string            `json:"session_id,omitempty"`
	UserID             string            `json:"user_id,omitempty"`
	User               string            `json:"user,omitempty"`
	RequestID          string            `json:"request_id,omitempty"`
	MaxTokens          int               `json:"max_tokens,omitempty"`
	Temperature        float64           `json:"temperature"`
	TopP               *float64          `json:"top_p,omitempty"`
	TopK               *int              `json:"top_k,omitempty"`
	Thinking           *bool             `json:"thinking,omitempty"`
	PreserveThinking   *bool             `json:"preserve_thinking,omitempty"`
	ReasoningEffort    string            `json:"reasoning_effort,omitempty"`
	ChatTemplateKwargs map[string]any    `json:"chat_template_kwargs,omitempty"`
	Tools              any               `json:"tools,omitempty"`
	Stream             bool              `json:"stream,omitempty"`
}

var ignoredDirs = map[string]bool{
	".git":         true,
	"vendor":       true,
	".sessions":    true,
	"node_modules": true,
	"build":        true,
	"dist":         true,
	".cache":       true,
	".idea":        true,
	".vscode":      true,
}

func shouldSkipDir(name string) bool {
	if name == "." {
		return false
	}
	if ignoredDirs[name] || strings.HasPrefix(name, "bazel-") || strings.HasPrefix(name, ".") {
		return true
	}
	return false
}

func (m V1ModelItem) ContextLen() int {
	for _, value := range []int64{m.ContextSize, m.ContextLength, m.MaxModelLen, m.MaxContextLen} {
		if value > 0 {
			return int(value)
		}
	}
	return 0
}

func (m ApiV1ModelItem) ModelID() string {
	if m.Key != "" {
		return m.Key
	}
	return m.SelectedVariant
}

func (m ApiV1ModelItem) ContextLen() int {
	if len(m.LoadedInstances) > 0 && m.LoadedInstances[0].Config.ContextLength > 0 {
		return m.LoadedInstances[0].Config.ContextLength
	}
	return m.MaxContextLength
}

type DefaultLLMClient struct {
	HTTPClient *http.Client
	BaseURL    string
	APIKey     string
	// Slot, when set, is carried on the standard OpenAI "user" field as
	// "slot-<slot>" so the server keeps a role-specific persistent KV cache
	// namespace without a custom header. Only auxiliary clients set it.
	Slot string
}

func NewConfiguredHTTPClient(timeoutSec int) *http.Client {
	dialer := &net.Dialer{
		Timeout:   30 * time.Second,
		KeepAlive: 30 * time.Second,
	}

	transport := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           dialer.DialContext,
		MaxIdleConns:          100,
		IdleConnTimeout:       90 * time.Second,
		TLSHandshakeTimeout:   10 * time.Second,
		ExpectContinueTimeout: 1 * time.Second,
		ResponseHeaderTimeout: time.Duration(timeoutSec) * time.Second,
	}

	return &http.Client{
		Transport: transport,
		Timeout:   time.Duration(timeoutSec) * time.Second,
	}
}

func NewDefaultLLMClient(client *http.Client, baseURL string) *DefaultLLMClient {
	if baseURL == "" {
		baseURL = GetBaseURL()
	}

	if client == nil {
		client = NewConfiguredHTTPClient(1200)
	} else if client.Transport == nil {
		timeoutSec := int(client.Timeout.Seconds())
		if timeoutSec <= 0 {
			timeoutSec = 1200
		}
		client.Transport = NewConfiguredHTTPClient(timeoutSec).Transport
	}

	return &DefaultLLMClient{
		HTTPClient: client,
		BaseURL:    baseURL,
	}
}

// NewDialectLLMClient selects the explicit wire protocol for an endpoint. The
// dialect is never inferred from a response body; callers pass the resolved
// config or CLI value.
func NewDialectLLMClient(client *http.Client, endpoint, apiKey, dialect string) (types.LLMClient, error) {
	normalized, err := config.NormalizeDialect(dialect)
	if err != nil {
		return nil, err
	}
	if normalized == config.DialectAnthropic {
		return NewAnthropicLLMClient(client, endpoint, apiKey)
	}
	return NewProviderLLMClient(client, endpoint, apiKey)
}

// NewProviderLLMClient creates an OpenAI-compatible client with optional
// bearer authentication. It validates endpoints before any requests are made.
func NewProviderLLMClient(client *http.Client, endpoint, apiKey string) (*DefaultLLMClient, error) {
	validated, err := config.ValidateProviderEndpoint(endpoint)
	if err != nil {
		return nil, err
	}
	return &DefaultLLMClient{
		HTTPClient: NewDefaultLLMClient(client, validated).HTTPClient,
		BaseURL:    validated,
		APIKey:     strings.TrimSpace(apiKey),
	}, nil
}

func (c *DefaultLLMClient) chatCompletionsURL() (string, error) {
	baseURL := c.BaseURL
	if baseURL == "" {
		baseURL = GetBaseURL()
	}
	return url.JoinPath(baseURL, "chat", "completions")
}

func (c *DefaultLLMClient) authorizeRequest(req *http.Request) {
	if c != nil && c.APIKey != "" {
		req.Header.Set("Authorization", "Bearer "+c.APIKey)
	}
}

// auxUserForSlot maps an auxiliary slot name to the value carried on the
// standard OpenAI "user" field. It returns "" for an unset slot so main-model
// traffic never carries a cache namespace.
func auxUserForSlot(slot string) string {
	if slot == "" {
		return ""
	}
	return "slot-" + slot
}

func PreparePayloadForGemmaTemplate(req types.ChatRequest) OutboundChatRequest {
	req = ApplyModelProfileDefaults(req)
	thinking := req.Thinking
	outboundMsgs := make([]OutboundMessage, len(req.Messages))

	for i, msg := range req.Messages {
		outMsg := OutboundMessage{
			Role:             msg.Role,
			Name:             msg.Name,
			Content:          msg.Content,
			ReasoningContent: msg.ReasoningContent,
			ToolCallID:       msg.ToolCallID,
		}

		if len(msg.ToolCalls) > 0 {
			outMsg.ToolCalls = make([]OutboundToolCall, len(msg.ToolCalls))
			for j, tc := range msg.ToolCalls {
				toolType := tc.Type
				if toolType == "" {
					toolType = "function"
				}

				outMsg.ToolCalls[j] = OutboundToolCall{
					ID:   tc.ID,
					Type: toolType,
					Function: OutboundFunctionCall{
						Name:      tc.Function.Name,
						Arguments: tc.Function.Arguments,
					},
				}
			}
		}
		outboundMsgs[i] = outMsg
	}

	return OutboundChatRequest{
		Model:              req.Model,
		Messages:           outboundMsgs,
		SessionID:          req.SessionID,
		UserID:             req.UserID,
		User:               req.User,
		RequestID:          req.RequestID,
		MaxTokens:          req.MaxTokens,
		Temperature:        req.Temperature,
		TopP:               req.TopP,
		TopK:               req.TopK,
		Thinking:           thinking,
		PreserveThinking:   req.PreserveThinking,
		ReasoningEffort:    req.ReasoningEffort,
		ChatTemplateKwargs: req.ChatTemplateKwargs,
		Tools:              req.Tools,
		Stream:             req.OnDelta != nil,
	}
}

// ApplyModelProfileDefaults fills only unset sampling/thinking fields. An
// explicit zero temperature in a loop request must set TemperatureSet so the
// loop's unset-temperature default logic cannot replace it. Direct HTTP callers
// retain zero as their explicit value regardless of this marker.
func ApplyModelProfileDefaults(req types.ChatRequest) types.ChatRequest {
	return config.ApplyRequestProfileDefaults(req)
}

// PrepareLoopRequest adds stable session and unique request identity before a
// request reaches even a fake or alternate LLMClient implementation.
func PrepareLoopRequest(lctx *LoopContext, req types.ChatRequest) types.ChatRequest {
	var identity types.RequestIdentity
	if lctx != nil {
		identity = types.RequestIdentity{SessionID: loopSessionID(lctx), UserID: lctx.UserID}
	}
	req = PrepareRequestMetadata(req, identity)
	// Session-level thinking level wins over the profile default so escalation can
	// deepen reasoning on a single-model provider without switching models.
	if lctx != nil {
		req = lctx.Reasoning.Apply(req)
	}
	if !req.TemperatureSet && req.Temperature == 0 {
		profile := config.ProfileForModel(req.Model)
		if profile.DefaultTemperature != 0 {
			req.Temperature = profile.DefaultTemperature
		} else {
			req.Temperature = 0.1 // preserve the agent loop's existing default
		}
	}
	req.TemperatureSet = true
	return ApplyModelProfileDefaults(req)
}

// PrepareRequestMetadata fills request identity before a request reaches any
// LLMClient implementation, including test doubles that do not use HTTP.
func PrepareRequestMetadata(req types.ChatRequest, identity types.RequestIdentity) types.ChatRequest {
	if req.SessionID == "" {
		req.SessionID = identity.SessionID
	}
	if req.UserID == "" {
		req.UserID = identity.UserID
	}
	if req.RequestID == "" {
		req.RequestID = types.NewRequestID()
	}
	return req
}

func loopSessionID(lctx *LoopContext) string {
	if lctx == nil {
		return ""
	}
	if lctx.SessionID != "" {
		return lctx.SessionID
	}
	if strings.TrimSpace(lctx.SessionDir) != "" {
		return filepath.Base(filepath.Clean(lctx.SessionDir))
	}
	return ""
}

func (c *DefaultLLMClient) CallLLM(ctx context.Context, req types.ChatRequest) (*types.ChatResponse, error) {
	if req.RequestID == "" {
		req.RequestID = types.NewRequestID()
	}
	req = ApplyModelProfileDefaults(req)
	outboundReq := PreparePayloadForGemmaTemplate(req)
	// Carry the auxiliary cache namespace on the standard OpenAI "user" field
	// instead of a custom header. An explicit request User always wins.
	if outboundReq.User == "" && c != nil {
		outboundReq.User = auxUserForSlot(c.Slot)
	}

	jsonData, err := json.Marshal(outboundReq)
	if err != nil {
		return nil, err
	}
	if req.OnDelta != nil {
		endpoint, err := c.chatCompletionsURL()
		if err != nil {
			return nil, fmt.Errorf("invalid LLM endpoint: %w", err)
		}
		return c.callLLMStream(ctx, req, jsonData, endpoint)
	}

	maxRetries := 3
	initialBackoff := 1 * time.Second
	var lastErr error

	endpoint, err := c.chatCompletionsURL()
	if err != nil {
		return nil, fmt.Errorf("invalid LLM endpoint: %w", err)
	}

	for i := 0; i < maxRetries; i++ {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("context canceled before attempt %d: %w", i+1, err)
		}

		reqHttp, err := http.NewRequestWithContext(ctx, "POST", endpoint, bytes.NewBuffer(jsonData))
		if err != nil {
			return nil, err
		}
		reqHttp.Header.Set("Content-Type", "application/json")
		c.authorizeRequest(reqHttp)

		client := c.HTTPClient
		if client == nil {
			client = http.DefaultClient
		}
		resp, err := client.Do(reqHttp)
		if err == nil && resp.StatusCode >= 200 && resp.StatusCode < 300 {
			var chatResp types.ChatResponse
			decodeErr := json.NewDecoder(resp.Body).Decode(&chatResp)
			resp.Body.Close()
			if decodeErr != nil {
				return nil, fmt.Errorf("failed to decode response: %w", decodeErr)
			}
			if len(chatResp.Choices) == 0 {
				return nil, fmt.Errorf("LLM response contained no choices")
			}
			for i := range chatResp.Choices {
				message := &chatResp.Choices[i].Message
				adapter := GetToolAdapter(req.Model)
				definitions := requestToolDefinitions(req.Tools)
				extractedCalls, cleaned := ParseToolCallsForRequest(adapter, message.Content, definitions)
				if len(extractedCalls) > 0 {
					if len(message.ToolCalls) == 0 {
						message.ToolCalls = extractedCalls
					}
					message.Content = cleaned
				}
				display, reasoning := ExtractModelReasoningContent(message.Content)
				message.Content = display
				if reasoning != "" {
					if message.ReasoningContent == "" {
						message.ReasoningContent = reasoning
					} else {
						message.ReasoningContent = reasoning + "\n" + message.ReasoningContent
					}
				}
			}
			return &chatResp, nil
		}

		lastErr = err
		if resp != nil {
			status := resp.StatusCode
			body, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
			resp.Body.Close()
			lastErr = fmt.Errorf("LLM server returned HTTP %d: %s", status, strings.TrimSpace(string(body)))
			if status >= 400 && status < 500 && status != http.StatusTooManyRequests {
				return nil, lastErr
			}
		}
		if err != nil && ctx.Err() != nil {
			return nil, ctx.Err()
		}

		if i < maxRetries-1 {
			backoff := initialBackoff * (1 << i)
			fmt.Printf("\033[33m[%s] ⚠️ LLM Request failed (attempt %d/%d). Retrying in %v...\033[0m\n",
				time.Now().Format("15:04:05"), i+1, maxRetries, backoff)

			select {
			case <-time.After(backoff):
			case <-ctx.Done():
				return nil, fmt.Errorf("[%s] LLM request canceled during backoff: %w", time.Now().Format("15:04:05"), ctx.Err())
			}
		}
	}

	return nil, fmt.Errorf("LLM call failed after %d attempts: %v", maxRetries, lastErr)
}

// callLLMStream consumes an OpenAI-compatible SSE stream. Streaming requests
// are never retried: after the first callback, a retry would duplicate output.
func (c *DefaultLLMClient) callLLMStream(ctx context.Context, req types.ChatRequest, body []byte, endpoint string) (*types.ChatResponse, error) {
	const (
		maxStreamLineBytes  = 2 << 20
		maxStreamEventBytes = 2 << 20
		maxStreamBodyBytes  = 16 << 20
		maxStreamToolCalls  = 64
	)
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	c.authorizeRequest(httpReq)
	client := c.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("streaming LLM request failed: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, 4096))
		return nil, fmt.Errorf("LLM server returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(data)))
	}

	type streamedTool struct {
		id, kind, name string
		arguments      strings.Builder
	}
	type streamChoice struct {
		Index int `json:"index"`
		Delta struct {
			Content          string `json:"content"`
			ReasoningContent string `json:"reasoning_content"`
			Reasoning        string `json:"reasoning"`
			ToolCalls        []struct {
				Index    int    `json:"index"`
				ID       string `json:"id"`
				Type     string `json:"type"`
				Function struct {
					Name      string `json:"name"`
					Arguments string `json:"arguments"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"delta"`
		FinishReason *string `json:"finish_reason"`
	}
	type streamChunk struct {
		ID                string             `json:"id"`
		Object            string             `json:"object"`
		Created           int64              `json:"created"`
		Model             string             `json:"model"`
		SystemFingerprint string             `json:"system_fingerprint"`
		Choices           []streamChoice     `json:"choices"`
		Usage             *types.Usage       `json:"usage"`
		Timings           *types.Timings     `json:"timings"`
		PromptCache       *types.PromptCache `json:"prompt_cache"`
		Error             json.RawMessage    `json:"error"`
	}

	var (
		response       = &types.ChatResponse{}
		content        strings.Builder
		reasoningText  strings.Builder
		contentGate    strings.Builder
		reasoningGate  strings.Builder
		contentBlocked bool
		toolsByIndex   = make(map[int]*streamedTool)
		finishReason   string
		gotDone        bool
	)
	emitContent := func(fragment string) {
		if fragment == "" || req.OnDelta == nil || contentBlocked {
			return
		}
		if marker := strings.IndexByte(fragment, '<'); marker >= 0 {
			contentBlocked = true // Hold the remainder for the final strict protocol adapter.
			fragment = fragment[:marker]
		}
		if fragment != "" {
			contentGate.WriteString(fragment)
			req.OnDelta(types.StreamDelta{Content: fragment})
		}
	}
	reader := bufio.NewReader(resp.Body)
	var dataLines []string
	var lineBuffer []byte
	var totalBytes, eventBytes int
	processEvent := func() error {
		if len(dataLines) == 0 {
			return nil
		}
		data := strings.Join(dataLines, "\n")
		dataLines = dataLines[:0]
		if data == "[DONE]" {
			gotDone = true
			return nil
		}
		var chunk streamChunk
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			return fmt.Errorf("invalid streaming LLM event: %w", err)
		}
		if len(chunk.Error) > 0 && string(chunk.Error) != "null" {
			return fmt.Errorf("LLM streaming error: %s", string(chunk.Error))
		}
		if response.ID == "" {
			response.ID, response.Object, response.Created = chunk.ID, chunk.Object, chunk.Created
			response.Model, response.SystemFingerprint = chunk.Model, chunk.SystemFingerprint
		}
		if chunk.Usage != nil {
			response.Usage = chunk.Usage
		}
		if chunk.Timings != nil {
			response.Timings = chunk.Timings
		}
		if chunk.PromptCache != nil {
			response.PromptCache = chunk.PromptCache
		}
		if len(chunk.Choices) > 1 {
			return fmt.Errorf("stream returned multiple choices; only one is supported")
		}
		for _, choice := range chunk.Choices {
			if choice.Index != 0 {
				return fmt.Errorf("stream returned unsupported choice index %d", choice.Index)
			}
			if len(response.Choices) == 0 {
				response.Choices = append(response.Choices, types.ChatChoice{Index: 0})
			}
			out := &response.Choices[choice.Index]
			out.Index = choice.Index
			out.Message.Role = "assistant"
			content.WriteString(choice.Delta.Content)
			emitContent(choice.Delta.Content)
			reasoning := choice.Delta.ReasoningContent
			if reasoning == "" {
				reasoning = choice.Delta.Reasoning
			}
			if reasoning != "" {
				reasoningText.WriteString(reasoning)
				reasoningGate.WriteString(reasoning)
				if req.OnDelta != nil {
					req.OnDelta(types.StreamDelta{Reasoning: reasoning})
				}
			}
			for _, delta := range choice.Delta.ToolCalls {
				if delta.Index < 0 || delta.Index >= maxStreamToolCalls {
					return fmt.Errorf("stream returned unsupported tool call index %d", delta.Index)
				}
				t := toolsByIndex[delta.Index]
				if t == nil {
					t = &streamedTool{}
					toolsByIndex[delta.Index] = t
				}
				if delta.ID != "" {
					t.id = delta.ID
				}
				if delta.Type != "" {
					t.kind = delta.Type
				}
				if delta.Function.Name != "" {
					t.name += delta.Function.Name
				}
				t.arguments.WriteString(delta.Function.Arguments)
			}
			if choice.FinishReason != nil && *choice.FinishReason != "" {
				if finishReason != "" && finishReason != *choice.FinishReason {
					return fmt.Errorf("stream returned conflicting finish reasons")
				}
				finishReason = *choice.FinishReason
				out.FinishReason = finishReason
			}
		}
		return nil
	}
	for !gotDone {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		fragment, readErr := reader.ReadSlice('\n')
		totalBytes += len(fragment)
		if totalBytes > maxStreamBodyBytes {
			return nil, fmt.Errorf("streaming LLM response exceeded %d bytes", maxStreamBodyBytes)
		}
		lineBuffer = append(lineBuffer, fragment...)
		if len(lineBuffer) > maxStreamLineBytes {
			return nil, fmt.Errorf("streaming LLM line exceeded %d bytes", maxStreamLineBytes)
		}
		if readErr == bufio.ErrBufferFull {
			continue
		}
		if readErr != nil && readErr != io.EOF {
			return nil, fmt.Errorf("read streaming LLM response: %w", readErr)
		}
		line := string(lineBuffer)
		lineBuffer = lineBuffer[:0]
		line = strings.TrimSuffix(strings.TrimSuffix(line, "\n"), "\r")
		if len(line) > 0 {
			eventBytes += len(line) + 1
			if eventBytes > maxStreamEventBytes {
				return nil, fmt.Errorf("streaming LLM event exceeded %d bytes", maxStreamEventBytes)
			}
		}
		if line == "" {
			if err := processEvent(); err != nil {
				return nil, err
			}
			eventBytes = 0
		} else if strings.HasPrefix(line, ":") {
			// SSE comments are heartbeats and do not contribute to event data.
		} else {
			field, value, found := strings.Cut(line, ":")
			if !found {
				field, value = line, ""
			} else {
				value = strings.TrimPrefix(value, " ")
			}
			if field == "data" {
				dataLines = append(dataLines, value)
			}
		}
		if readErr == io.EOF {
			break
		}
	}
	if !gotDone {
		return nil, fmt.Errorf("streaming LLM response ended before [DONE]")
	}
	if len(dataLines) > 0 {
		if err := processEvent(); err != nil {
			return nil, err
		}
	}
	if len(response.Choices) == 0 {
		return nil, fmt.Errorf("streaming LLM response contained no choices")
	}
	if finishReason == "" {
		return nil, fmt.Errorf("streaming LLM response ended before a finish reason")
	}
	response.Choices[0].Message.Content = content.String()
	response.Choices[0].Message.ReasoningContent = reasoningText.String()
	seenIDs := make(map[string]struct{}, len(toolsByIndex))
	for index := 0; index < len(toolsByIndex); index++ {
		tool := toolsByIndex[index]
		if tool == nil {
			return nil, fmt.Errorf("stream ended with a missing tool call at index %d", index)
		}
		arguments := tool.arguments.String()
		var argumentObject map[string]json.RawMessage
		if tool.id == "" || tool.name == "" || tool.kind != "function" ||
			json.Unmarshal([]byte(arguments), &argumentObject) != nil || argumentObject == nil {
			return nil, fmt.Errorf("stream ended with an incomplete or invalid tool call at index %d", index)
		}
		if _, exists := seenIDs[tool.id]; exists {
			return nil, fmt.Errorf("stream ended with duplicate tool call id %q", tool.id)
		}
		seenIDs[tool.id] = struct{}{}
		for len(response.Choices[0].Message.ToolCalls) <= index {
			response.Choices[0].Message.ToolCalls = append(response.Choices[0].Message.ToolCalls, types.ToolCall{})
		}
		response.Choices[0].Message.ToolCalls[index] = types.ToolCall{ID: tool.id, Type: tool.kind, Function: types.ToolCallFunction{Name: tool.name, Arguments: arguments}}
	}
	response.Choices[0].FinishReason = finishReason
	// This remains the single authority for extracting explicit native protocol
	// blocks, validating function arguments, and separating reasoning.
	for i := range response.Choices {
		message := &response.Choices[i].Message
		adapter := GetToolAdapter(req.Model)
		calls, cleaned := ParseToolCallsForRequest(adapter, message.Content, requestToolDefinitions(req.Tools))
		if len(calls) > 0 {
			if len(message.ToolCalls) == 0 {
				message.ToolCalls = calls
			}
			message.Content = cleaned
		}
		display, reasoning := ExtractModelReasoningContent(message.Content)
		message.Content = display
		if reasoning != "" {
			message.ReasoningContent = strings.TrimSpace(reasoning + "\n" + message.ReasoningContent)
		}
		if i == 0 {
			shownContent := contentGate.String()
			if !strings.HasPrefix(message.Content, shownContent) {
				return nil, fmt.Errorf("streamed content disagrees with canonical protocol parsing")
			}
			if suffix := message.Content[len(shownContent):]; suffix != "" && req.OnDelta != nil {
				req.OnDelta(types.StreamDelta{Content: suffix})
			}
			shownReasoning := reasoningGate.String()
			if !strings.HasPrefix(message.ReasoningContent, shownReasoning) {
				return nil, fmt.Errorf("streamed reasoning disagrees with canonical protocol parsing")
			}
			if suffix := message.ReasoningContent[len(shownReasoning):]; suffix != "" && req.OnDelta != nil {
				req.OnDelta(types.StreamDelta{Reasoning: suffix})
			}
		}
	}
	return response, nil
}

func requestToolDefinitions(value any) []tools.ToolDefinition {
	if value == nil {
		return nil
	}
	if definitions, ok := value.([]tools.ToolDefinition); ok {
		return definitions
	}
	encoded, err := json.Marshal(value)
	if err != nil {
		return nil
	}
	var definitions []tools.ToolDefinition
	if err := json.Unmarshal(encoded, &definitions); err != nil {
		return nil
	}
	return definitions
}

func EnsureModelPrewarmed(client *http.Client, baseURL, modelID string, systemMsg types.Message) {
	prewarmMutex.Lock()
	if prewarmedModels[modelID] {
		prewarmMutex.Unlock()
		return
	}
	prewarmMutex.Unlock()

	fmt.Printf("\033[35m🔥 Warming model [%s]...\033[0m\n", modelID)

	ctx, cancel := context.WithTimeout(context.Background(), 180*time.Second)
	defer cancel()

	llmClient := NewDefaultLLMClient(client, baseURL)
	reqPayload := types.ChatRequest{
		Model: modelID,
		Messages: []types.Message{
			systemMsg,
			{Role: "user", Content: "ping"},
		},
		MaxTokens:   1,
		Temperature: 0.0,
	}

	_, err := llmClient.CallLLM(ctx, reqPayload)
	if err == nil {
		prewarmMutex.Lock()
		prewarmedModels[modelID] = true
		prewarmMutex.Unlock()
		fmt.Printf("\033[32m✔ Model warmup completed for [%s]\033[0m\n\n", modelID)
	} else {
		prewarmMutex.Lock()
		delete(prewarmedModels, modelID)
		prewarmMutex.Unlock()
		fmt.Printf("\033[33m⚠️ Pre-warm ping skipped: %v\033[0m\n\n", err)
	}
}

// failedCallRecord keeps the tool identity and failure text for one tool call.
// Failures are keyed by call ID so a later success of the same tool cannot
// erase an earlier unresolved failure.
type failedCallRecord struct {
	Name string
	Text string
}

// firstFailedTool reports a stable description of the earliest recorded failure
// (lowest call ID) so error text is deterministic across runs.
func firstFailedTool(failed map[string]failedCallRecord) string {
	if len(failed) == 0 {
		return "unknown tool"
	}
	ids := make([]string, 0, len(failed))
	for id := range failed {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	record := failed[ids[0]]
	if record.Name == "" {
		return "unknown tool"
	}
	return record.Name + ": " + TruncateString(record.Text, 200)
}

// persistLoopHistory writes the canonical history for a session-backed loop.
func persistLoopHistory(lctx *LoopContext) error {
	if lctx.SessionDir != "" {
		return SaveSessionHistory(lctx.SessionDir, *lctx.Messages)
	}
	return nil
}

func RepairToolCallArguments(raw string) (string, bool) {
	if raw == "" {
		return raw, true
	}

	// Try direct unmarshal of a JSON object first.
	var obj map[string]interface{}
	if err := json.Unmarshal([]byte(raw), &obj); err == nil {
		b, _ := json.Marshal(obj)
		return string(b), true
	}

	// Repair unbalanced braces and quotes.
	repaired := []byte(raw)
	braceCount := 0
	inString := false
	for i := 0; i < len(repaired); i++ {
		if inString {
			if repaired[i] == 92 {
				i++ // skip escaped char
				continue
			}
			if repaired[i] == '"' {
				inString = false
			}
			continue
		}
		if repaired[i] == '"' {
			inString = true
			continue
		}
		if repaired[i] == '{' {
			braceCount++
		} else if repaired[i] == '}' {
			braceCount--
		}
	}

	// Close unbalanced braces, never invent content.
	if braceCount > 0 {
		for i := 0; i < braceCount; i++ {
			repaired = append(repaired, '}')
		}
	}

	if err := json.Unmarshal(repaired, &obj); err == nil {
		b, _ := json.Marshal(obj)
		return string(b), true
	}

	return raw, false
}

func SaveSessionHistory(sessionDir string, messages []types.Message) error {
	if sessionDir == "" {
		return nil
	}
	if err := os.MkdirAll(sessionDir, 0755); err != nil {
		return fmt.Errorf("create session directory: %w", err)
	}
	data, err := json.MarshalIndent(messages, "", "  ")
	if err != nil {
		return fmt.Errorf("encode session history: %w", err)
	}
	return atomicWriteSessionFile(sessionDir, "history.json", ".history-current-*.tmp", data)
}

// ArchiveSessionHistory saves an immutable, complete pre-compaction snapshot.
func ArchiveSessionHistory(sessionDir string, messages []types.Message) error {
	if strings.TrimSpace(sessionDir) == "" {
		return errors.New("session directory is empty")
	}
	if err := os.MkdirAll(sessionDir, 0755); err != nil {
		return fmt.Errorf("create session directory: %w", err)
	}
	data, err := json.MarshalIndent(messages, "", "  ")
	if err != nil {
		return fmt.Errorf("encode session history: %w", err)
	}
	tmp, err := os.CreateTemp(sessionDir, ".history-archive-*.tmp")
	if err != nil {
		return fmt.Errorf("create history archive: %w", err)
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if err := writeSyncedFile(tmp, data, 0600); err != nil {
		return fmt.Errorf("write history archive: %w", err)
	}
	archiveName := strings.TrimPrefix(strings.TrimSuffix(filepath.Base(tmpPath), ".tmp"), ".") + ".json"
	if err := os.Rename(tmpPath, filepath.Join(sessionDir, archiveName)); err != nil {
		return fmt.Errorf("publish history archive: %w", err)
	}
	if err := syncDirectory(sessionDir); err != nil {
		return fmt.Errorf("sync history archive directory: %w", err)
	}
	return nil
}

func atomicWriteSessionFile(dir, name, pattern string, data []byte) error {
	tmp, err := os.CreateTemp(dir, pattern)
	if err != nil {
		return fmt.Errorf("create temporary history file: %w", err)
	}
	tmpPath := tmp.Name()
	defer os.Remove(tmpPath)
	if err := writeSyncedFile(tmp, data, 0644); err != nil {
		return fmt.Errorf("write temporary history file: %w", err)
	}
	if err := os.Rename(tmpPath, filepath.Join(dir, name)); err != nil {
		return fmt.Errorf("replace session history: %w", err)
	}
	if err := syncDirectory(dir); err != nil {
		return fmt.Errorf("sync session directory: %w", err)
	}
	return nil
}

func writeSyncedFile(file *os.File, data []byte, mode os.FileMode) error {
	if err := file.Chmod(mode); err != nil {
		_ = file.Close()
		return err
	}
	if _, err := file.Write(data); err != nil {
		_ = file.Close()
		return err
	}
	if err := file.Sync(); err != nil {
		_ = file.Close()
		return err
	}
	return file.Close()
}

func syncDirectory(dir string) error {
	file, err := os.Open(dir)
	if err != nil {
		return err
	}
	defer file.Close()
	return file.Sync()
}

func GetBaseURL() string {
	if url := os.Getenv("LM_STUDIO_URL"); url != "" {
		return url
	}
	return defaultLMStudioURL
}

func CallLLM(ctx context.Context, httpClient *http.Client, req types.ChatRequest) (*types.ChatResponse, error) {
	client := NewDefaultLLMClient(httpClient, GetBaseURL())
	return client.CallLLM(ctx, req)
}

func extractToolDetail(fnName string, rawArgs json.RawMessage) string {
	var args map[string]any
	_ = json.Unmarshal(rawArgs, &args)

	switch fnName {
	case "run_terminal_command", "shell_exec", "shell_job_start":
		if cmd, ok := args["command"].(string); ok {
			return cmd
		}
	case "edit_and_verify":
		if cmd, ok := args["command"].(string); ok {
			return cmd
		}
	case "code_editor", "read_local_file", "process_data_query":
		if fp, ok := args["filepath"].(string); ok {
			return fp
		}
	case "web_search":
		if q, ok := args["query"].(string); ok {
			return q
		}
	case "open_url", "web_extract", "web_extractor", "curl":
		if u, ok := args["url"].(string); ok {
			return u
		}
	}
	return string(rawArgs)
}

func EnrichPromptWithFileContext(ctx context.Context, lctx *LoopContext, input string) string {
	enriched, _, err := EnrichPromptWithFileContextChecked(ctx, lctx, input)
	if err != nil {
		return input + "\n\n[CONTEXT ATTACHMENT ERROR: " + err.Error() + "]"
	}
	return enriched
}

// EnrichPromptWithFileContextChecked returns explicit attachment selection details and
// fails when a requested or pinned range cannot be attached within the configured budget.
func EnrichPromptWithFileContextChecked(ctx context.Context, lctx *LoopContext, input string) (string, ContextSelection, error) {
	workspace := "."
	budget := -1
	if lctx != nil {
		var err error
		budget, err = contextAttachmentBudget(lctx, input)
		if err != nil {
			return input, ContextSelection{}, err
		}
		if lctx.ContextState != nil {
			if lctx.ContextState.Workspace != "" {
				workspace = lctx.ContextState.Workspace
			}
			selection, err := lctx.ContextState.SelectWithBudget(ctx, input, budget)
			if err != nil {
				return input, ContextSelection{}, err
			}
			return input + selection.Text, selection, nil
		}
	}
	selection, err := SelectFileContext(ctx, workspace, input, nil, budget)
	if err != nil {
		return input, ContextSelection{}, err
	}
	return input + selection.Text, selection, nil
}

func contextAttachmentBudget(lctx *LoopContext, input string) (int, error) {
	if lctx == nil || lctx.MaxContextLength <= 0 {
		return -1, nil
	}
	window := lctx.MaxContextLength
	baseMessages := []types.Message(nil)
	if lctx.Messages != nil {
		baseMessages = *lctx.Messages
	}
	requestMessages := requestMessagesForLoop(baseMessages, lctx)
	base := EstimateMessageTokens(requestMessages, nil)
	found := false
	for i := len(requestMessages) - 1; i >= 0; i-- {
		if requestMessages[i].Role == "user" {
			found = requestMessages[i].Content == input
			break
		}
	}
	if !found {
		base = EstimateMessageTokens([]types.Message{{Role: "user", Content: input}}, nil)
		base += EstimateMessageTokens(requestMessages, nil)
	}
	var schema interface{}
	if lctx.Registry != nil {
		definitions, err := lctx.ToolDefinitions()
		if err != nil {
			return 0, err
		}
		schema = definitions
	}
	base += EstimateMessageTokens(nil, schema)
	outputReserve := min(4096, window/3)
	if outputReserve < 1 {
		outputReserve = 1
	}
	return max(0, window-base-outputReserve), nil
}

func TrimOldToolResults(messages []types.Message, keepRecentTurns int) []types.Message {
	// Kept as a compatibility helper. Tool outputs are immutable in conversation
	// history; compaction archives the full history before applying a bounded view.
	return append([]types.Message(nil), messages...)
}

// PruneContextIfNecessary is the request-preparation compaction entry point: it
// compacts only under window pressure (a hard override), preserving the existing
// behavior for every request-prep caller.
func PruneContextIfNecessary(ctx context.Context, lctx *LoopContext) error {
	return pruneContext(ctx, lctx, false)
}

// PruneContextAtBoundary evaluates compaction at a plan-step / subtask boundary.
// Window overflow remains a hard override; otherwise the economic gate decides
// whether rewriting the prefix is worth it. When the gate rejects the trade, or
// cache metadata is unavailable, no compaction happens.
func PruneContextAtBoundary(ctx context.Context, lctx *LoopContext) error {
	return pruneContext(ctx, lctx, true)
}

func pruneContext(ctx context.Context, lctx *LoopContext, atBoundary bool) error {
	if lctx == nil || lctx.Messages == nil || lctx.ModelID == nil {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	maxWindow := lctx.MaxContextLength
	if maxWindow <= 0 {
		maxWindow = 32768
	}
	var toolsDef interface{}
	if lctx.Registry != nil {
		toolsDef = lctx.Registry.GetDefinitions()
	}
	outputReserve := min(4096, maxWindow/3)
	if outputReserve < 1 {
		outputReserve = 1
	}
	totalTokens := EstimateMessageTokens(requestMessagesForLoop(*lctx.Messages, lctx), toolsDef)
	overflow := totalTokens+outputReserve > maxWindow
	if !overflow {
		// Request-prep callers compact only under pressure; boundary callers consult
		// the economic gate before rewriting an already-fitting context.
		if !atBoundary {
			return nil
		}
		compact, reason := evaluateCompactionEconomics(totalTokens, outputReserve, maxWindow, lctx.Metrics.LatestCacheEconomics())
		if !compact {
			lctx.uiPrintf("🧩 context fits; compaction skipped at boundary: %s", reason)
			return nil
		}
		lctx.uiPrintf("🧩 compaction at step boundary: %s", reason)
		if lctx.CtxManager == nil {
			return nil
		}
	} else if lctx.CtxManager == nil {
		return fmt.Errorf("context requires compaction (%d prompt + %d output tokens exceeds %d), but no context manager is configured", totalTokens, outputReserve, maxWindow)
	}
	if strings.TrimSpace(lctx.SessionDir) == "" {
		return fmt.Errorf("context requires compaction but session history cannot be archived because the session directory is empty")
	}
	if err := ArchiveSessionHistory(lctx.SessionDir, *lctx.Messages); err != nil {
		return fmt.Errorf("archive history before context compaction: %w", err)
	}
	lctx.uiPrintf("\033[33m🧹 [Context Ceiling Reached] %d prompt + %d output tokens exceeds %d; summarizing archived history.\033[0m", totalTokens, outputReserve, maxWindow)
	compressedMessages, err := summarizeCompaction(ctx, lctx, maxWindow, *lctx.Messages, toolsDef, outputReserve)
	if err != nil {
		return fmt.Errorf("context summarization failed; original history retained: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	if used := EstimateMessageTokens(requestMessagesForLoop(compressedMessages, lctx), toolsDef) + outputReserve; used > maxWindow {
		return fmt.Errorf("context summarization produced %d tokens including tools and output reserve, exceeding window %d; original history retained", used, maxWindow)
	}
	*lctx.Messages = compressedMessages
	lctx.CompactionCount++
	newTokens := EstimateMessageTokens(requestMessagesForLoop(*lctx.Messages, lctx), toolsDef)
	lctx.uiPrintf("\033[32m✔ Context compressed to %d prompt tokens (output reserve %d)\033[0m", newTokens, outputReserve)
	return nil
}

func EstimateMessageTokens(messages []types.Message, tools interface{}) int {
	return types.EstimateMessageTokens(messages, tools)
}

func formatContextUsage(usedTokens, maxTokens int) string {
	if maxTokens <= 0 {
		return fmt.Sprintf("\033[90m[%d tokens]\033[0m", usedTokens)
	}
	pct := float64(usedTokens) / float64(maxTokens) * 100.0
	return fmt.Sprintf("\033[90m[%d/%d tokens | %.1f%%]\033[0m", usedTokens, maxTokens, pct)
}

func CalculateDynamicMaxTokens(messages []types.Message, tools interface{}, maxContext int, desiredOutputTokens int) (int, error) {
	return types.CalculateDynamicMaxTokens(messages, tools, maxContext, desiredOutputTokens)
}

func ExtractLastUserPrompt(messages []types.Message) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" && !strings.HasPrefix(messages[i].Content, "[SYSTEM") {
			return messages[i].Content
		}
	}
	return ""
}

func GetModelContextLength(client *http.Client, baseURL string, targetModelID string) int {
	if client == nil {
		client = http.DefaultClient
	}
	if baseURL == "" {
		baseURL = GetBaseURL()
	}

	if fullURL, err := url.JoinPath(baseURL, "models"); err == nil {
		if resp, err := client.Get(fullURL); err == nil {
			defer resp.Body.Close()
			var res V1ModelsResponse
			if json.NewDecoder(resp.Body).Decode(&res) == nil {
				for _, m := range res.Data {
					if m.ID == targetModelID {
						if ctxLen := m.ContextLen(); ctxLen > 0 {
							return ctxLen
						}
					}
				}
			}
		}
	}

	rootURL := strings.TrimSuffix(baseURL, "/v1")
	endpoint := strings.TrimSuffix(rootURL, "/") + "/api/v1/models"
	if resp, err := client.Get(endpoint); err == nil {
		defer resp.Body.Close()
		var res ApiV1ModelsResponse
		if json.NewDecoder(resp.Body).Decode(&res) == nil {
			for _, m := range res.Models {
				mID := m.Key
				if mID == "" {
					mID = m.SelectedVariant
				}
				if mID == targetModelID {
					if ctxLen := m.ContextLen(); ctxLen > 0 {
						return ctxLen
					}
				}
			}
		}
	}

	return 32768
}

func SwitchModel(lctx *LoopContext, newModelID string) {
	*lctx.ModelID = newModelID
	ctxLen := GetModelContextLength(lctx.HTTPClient, GetBaseURL(), newModelID)
	lctx.MaxContextLength = ctxLen

	if lctx.CtxManager != nil {
		lctx.CtxManager.SetMaxTokens(ctxLen)
	}

	// Every model has its own thinking levels, so re-derive the session reasoning
	// state for the new model while keeping the current level when it accepts it.
	models, err := DiscoverProviderModels(lctx.HTTPClient, GetBaseURL())
	if err != nil || lctx.Reasoning == nil {
		return
	}
	next := ReasoningStateForModel(newModelID, models)
	if next.EffortAccepted(lctx.Reasoning.CurrentEffort()) {
		next.Effort = lctx.Reasoning.CurrentEffort()
	}
	if next.Thinking == nil {
		next.Thinking = lctx.Reasoning.Thinking
	}
	lctx.Reasoning = next
}

func CleanModelResponseContent(content string) string {
	if content == "" {
		return ""
	}
	// Strip only explicit reasoning channel blocks, while leaving fenced code and
	// literal <think> examples untouched. Structured reasoning_content is kept on
	// the Message and never merged into the display content.
	var out strings.Builder
	codeFence := false
	for i := 0; i < len(content); {
		if strings.HasPrefix(content[i:], "~~~") {
			out.WriteString("~~~")
			i += 3
			for i < len(content) && !strings.HasPrefix(content[i:], "~~~") {
				out.WriteByte(content[i])
				i++
			}
			if i < len(content) {
				out.WriteString("~~~")
				i += 3
			}
			continue
		}
		if strings.HasPrefix(content[i:], "```") {
			codeFence = !codeFence
			out.WriteString("```")
			i += 3
			continue
		}
		if !codeFence && (strings.HasPrefix(content[i:], "<|channel|>thought") || strings.HasPrefix(content[i:], "<|channel>thought")) {
			markerLen := len("<|channel|>thought")
			if strings.HasPrefix(content[i:], "<|channel>thought") {
				markerLen = len("<|channel>thought")
			}
			end := strings.Index(content[i+markerLen:], "<|channel|>")
			closeLen := len("<|channel|>")
			if end < 0 {
				end = strings.Index(content[i+markerLen:], "<channel|>")
				closeLen = len("<channel|>")
			}
			if end >= 0 {
				i += markerLen + end + closeLen
				continue
			}
		}
		out.WriteByte(content[i])
		i++
	}
	return strings.TrimSpace(out.String())
}

func FormatSessionResumePreview(messages []types.Message, showLastN int) string {
	if len(messages) <= 1 {
		return ""
	}

	var sb strings.Builder
	sb.WriteString("\n\033[36m📜 --- Resumed Session History --- \033[0m\n\n")

	startIdx := 1
	if showLastN > 0 && len(messages)-1 > showLastN {
		startIdx = len(messages) - showLastN
		sb.WriteString(fmt.Sprintf("\033[90m[... showing last %d messages ...]\033[0m\n\n", showLastN))
	}

	for i := startIdx; i < len(messages); i++ {
		msg := messages[i]
		switch msg.Role {
		case "user":
			content := strings.TrimSpace(msg.Content)
			if idx := strings.Index(content, "\n\n[ATTACHED "); idx != -1 {
				content = content[:idx] + " \033[90m[... Attached Context Omitted ...]\033[0m"
			}
			if idx := strings.Index(content, "\n\n[RELEVANT MEMORY"); idx != -1 {
				content = content[:idx] + " \033[90m[... Memory Omitted ...]\033[0m"
			}

			if strings.HasPrefix(content, "[SYSTEM") {
				sb.WriteString(fmt.Sprintf("\033[33m⚙️  System:\033[0m %s\n", content))
			} else {
				sb.WriteString(fmt.Sprintf("\033[34m🧑 User:\033[0m %s\n", content))
			}

		case "assistant":
			content := strings.TrimSpace(msg.Content)
			if content != "" {
				sb.WriteString(fmt.Sprintf("\033[32m🤖 GoBot:\033[0m %s\n", content))
			}
			for _, tc := range msg.ToolCalls {
				args := strings.ReplaceAll(tc.Function.Arguments, "\n", "")
				if len(args) > 60 {
					args = args[:57] + "..."
				}
				sb.WriteString(fmt.Sprintf("\033[35m⚡ Executing Tool:\033[0m %s(%s)\n", tc.Function.Name, args))
			}

		case "tool":
			content := strings.TrimSpace(msg.Content)
			content = strings.ReplaceAll(content, "\r", "")
			lines := strings.Split(content, "\n")

			displayContent := lines[0]
			if len(lines) > 1 || len(displayContent) > 80 {
				if len(displayContent) > 80 {
					displayContent = displayContent[:80]
				}
				displayContent += " ... [Output Truncated]"
			}
			sb.WriteString(fmt.Sprintf("\033[36m🛠️  Tool Result:\033[0m %s\n", displayContent))
		}
		sb.WriteString("\n")
	}
	sb.WriteString("\033[36m-----------------------------------\033[0m\n")
	return sb.String()
}

func PrintSessionResumePreview(messages []types.Message, showLastN int) {
	if out := FormatSessionResumePreview(messages, showLastN); out != "" {
		fmt.Print(out)
	}
}
