package agent

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"

	"gobot/pkg/config"
	"gobot/pkg/types"
)

// AnthropicLLMClient speaks the Anthropic Messages protocol (/v1/messages).
// It is selected explicitly through config.DialectAnthropic; Gobot never infers
// a wire protocol from response text. DeepSeek reasoning models are served by
// the same local MLX endpoint on this route, with thinking blocks and tool_use
// blocks instead of reasoning_content and structured tool_calls.
type AnthropicLLMClient struct {
	HTTPClient *http.Client
	BaseURL    string
	APIKey     string
}

const (
	anthropicDefaultMaxTokens  = 4096
	anthropicMaxStreamLine     = 2 << 20
	anthropicMaxStreamEvent    = 2 << 20
	anthropicMaxStreamBody     = 16 << 20
	anthropicMaxStreamToolCall = 64
	anthropicMaxErrorBody      = 4096
	anthropicVersion           = "2023-06-01"
)

// NewAnthropicLLMClient validates the endpoint before any request is made, just
// like the OpenAI-compatible provider client.
func NewAnthropicLLMClient(client *http.Client, endpoint, apiKey string) (*AnthropicLLMClient, error) {
	validated, err := config.ValidateProviderEndpoint(endpoint)
	if err != nil {
		return nil, err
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
	return &AnthropicLLMClient{HTTPClient: client, BaseURL: validated, APIKey: strings.TrimSpace(apiKey)}, nil
}

// messagesURL accepts a base URL, a /v1 base, or an already complete
// /v1/messages URL so both LM_STUDIO_URL styles work unchanged.
func (c *AnthropicLLMClient) messagesURL() (string, error) {
	base := strings.TrimRight(strings.TrimSpace(c.BaseURL), "/")
	if base == "" {
		base = strings.TrimRight(GetBaseURL(), "/")
	}
	if strings.HasSuffix(base, "/v1/messages") {
		return base, nil
	}
	base = strings.TrimSuffix(base, "/v1")
	return url.JoinPath(base, "v1", "messages")
}

func (c *AnthropicLLMClient) authorize(req *http.Request) {
	if c == nil || c.APIKey == "" {
		return
	}
	// Anthropic-compatible gateways accept either header; both are harmless for
	// a local server that ignores authentication entirely.
	req.Header.Set("x-api-key", c.APIKey)
	req.Header.Set("Authorization", "Bearer "+c.APIKey)
	req.Header.Set("anthropic-version", anthropicVersion)
}

// anthropicRequest is the wire payload. Tools keep Gobot's OpenAI-compatible
// function schema because the local MLX server forwards them to its chat
// template boundary; strict Anthropic gateways that require input_schema are a
// documented follow-up, not a silent shape guess.
type anthropicRequest struct {
	Model            string             `json:"model"`
	MaxTokens        int                `json:"max_tokens"`
	Messages         []anthropicMessage `json:"messages"`
	System           any                `json:"system,omitempty"`
	Tools            any                `json:"tools,omitempty"`
	Temperature      *float64           `json:"temperature,omitempty"`
	TopP             *float64           `json:"top_p,omitempty"`
	TopK             *int               `json:"top_k,omitempty"`
	Thinking         *bool              `json:"thinking,omitempty"`
	PreserveThinking *bool              `json:"preserve_thinking,omitempty"`
	ReasoningEffort  string             `json:"reasoning_effort,omitempty"`
	Stream           bool               `json:"stream,omitempty"`
	SessionID        string             `json:"session_id,omitempty"`
	RequestID        string             `json:"request_id,omitempty"`
	Metadata         map[string]string  `json:"metadata,omitempty"`
}

type anthropicMessage struct {
	Role    string           `json:"role"`
	Content []map[string]any `json:"content"`
}

func cacheControl() map[string]any {
	return map[string]any{"type": "ephemeral"}
}

// markCacheBreakpoint attaches an ephemeral cache marker to the last block of a
// message so an Anthropic-compatible gateway can reuse the stable prefix instead
// of re-prefilling the whole session each turn.
func markCacheBreakpoint(blocks []map[string]any) {
	if len(blocks) == 0 {
		return
	}
	blocks[len(blocks)-1]["cache_control"] = cacheControl()
}

func appendAnthropicMessage(messages []anthropicMessage, role string, blocks []map[string]any) []anthropicMessage {
	if len(blocks) == 0 {
		return messages
	}
	if n := len(messages); n > 0 && messages[n-1].Role == role {
		messages[n-1].Content = append(messages[n-1].Content, blocks...)
		return messages
	}
	return append(messages, anthropicMessage{Role: role, Content: blocks})
}

func textBlocks(content string) []map[string]any {
	if content == "" {
		return nil
	}
	return []map[string]any{{"type": "text", "text": content}}
}

// anthropicToolDefinitions converts Gobot's OpenAI-shaped function schema into
// the Anthropic tool shape ({name, description, input_schema}) that a strict
// Messages endpoint requires. The live server rejects OpenAI-shaped tools with
// "tools[0] has no name", so the shape is converted, never guessed per request.
func anthropicToolDefinitions(value any) []map[string]any {
	definitions := requestToolDefinitions(value)
	if len(definitions) == 0 {
		return nil
	}
	out := make([]map[string]any, 0, len(definitions))
	for _, definition := range definitions {
		name := strings.TrimSpace(definition.Function.Name)
		if name == "" {
			continue
		}
		item := map[string]any{"name": name}
		if description := strings.TrimSpace(definition.Function.Description); description != "" {
			item["description"] = description
		}
		if definition.Function.Parameters != nil {
			item["input_schema"] = definition.Function.Parameters
		} else {
			item["input_schema"] = map[string]any{"type": "object", "properties": map[string]any{}}
		}
		out = append(out, item)
	}
	return out
}

func toolInput(arguments string) map[string]any {
	if strings.TrimSpace(arguments) == "" {
		return map[string]any{}
	}
	var input map[string]any
	if err := json.Unmarshal([]byte(arguments), &input); err != nil || input == nil {
		return map[string]any{}
	}
	return input
}

func assistantBlocks(msg types.Message) []map[string]any {
	blocks := make([]map[string]any, 0, 2+len(msg.ToolCalls))
	if strings.TrimSpace(msg.ReasoningContent) != "" {
		// The local MLX server emits unsigned thinking blocks; signature stays
		// empty because Gobot never received an Anthropic provider signature.
		blocks = append(blocks, map[string]any{
			"type": "thinking", "thinking": msg.ReasoningContent, "signature": "",
		})
	}
	if msg.Content != "" {
		blocks = append(blocks, map[string]any{"type": "text", "text": msg.Content})
	}
	for _, call := range msg.ToolCalls {
		blocks = append(blocks, map[string]any{
			"type": "tool_use", "id": call.ID, "name": call.Function.Name,
			"input": toolInput(call.Function.Arguments),
		})
	}
	return blocks
}

func toolResultBlocks(msg types.Message) []map[string]any {
	content := msg.Content
	if content == "" {
		content = "(no output)"
	}
	return []map[string]any{{
		"type": "tool_result", "tool_use_id": msg.ToolCallID, "content": content,
	}}
}

// BuildAnthropicPayload converts canonical Gobot history into Messages
// messages: system text moves to the top-level system field, tool results become
// user tool_result blocks, assistant tool calls become tool_use blocks, and
// consecutive same-role turns merge so roles alternate.
func BuildAnthropicPayload(req types.ChatRequest) (anthropicRequest, error) {
	req = ApplyModelProfileDefaults(req)
	var systemParts []string
	var messages []anthropicMessage
	for _, msg := range req.Messages {
		switch msg.Role {
		case "system", "developer":
			if strings.TrimSpace(msg.Content) != "" {
				systemParts = append(systemParts, msg.Content)
			}
		case "tool":
			messages = appendAnthropicMessage(messages, "user", toolResultBlocks(msg))
		case "assistant":
			messages = appendAnthropicMessage(messages, "assistant", assistantBlocks(msg))
		default:
			messages = appendAnthropicMessage(messages, "user", textBlocks(msg.Content))
		}
	}
	if len(messages) == 0 {
		return anthropicRequest{}, errors.New("Anthropic request requires at least one user message")
	}

	payload := anthropicRequest{
		Model:            req.Model,
		MaxTokens:        req.MaxTokens,
		Messages:         messages,
		Stream:           req.OnDelta != nil,
		Thinking:         req.Thinking,
		PreserveThinking: req.PreserveThinking,
		ReasoningEffort:  req.ReasoningEffort,
		SessionID:        req.SessionID,
		RequestID:        req.RequestID,
	}
	if payload.MaxTokens <= 0 {
		payload.MaxTokens = anthropicDefaultMaxTokens
	}
	if req.UserID != "" {
		payload.Metadata = map[string]string{"user_id": req.UserID}
	}
	if len(systemParts) > 0 {
		systemBlock := map[string]any{"type": "text", "text": strings.Join(systemParts, "\n\n")}
		markCacheBreakpoint([]map[string]any{systemBlock})
		payload.System = []any{systemBlock}
	}
	if definitions := anthropicToolDefinitions(req.Tools); len(definitions) > 0 {
		payload.Tools = definitions
	} else if req.Tools != nil {
		payload.Tools = req.Tools
	}

	temperature := req.Temperature
	if temperature < 0 {
		temperature = 0
	}
	if temperature > 1 {
		temperature = 1
	}
	payload.Temperature = &temperature
	if req.TopP != nil {
		topP := *req.TopP
		if topP < 0 {
			topP = 0
		}
		if topP > 1 {
			topP = 1
		}
		payload.TopP = &topP
	}
	if req.TopK != nil && *req.TopK > 0 {
		topK := *req.TopK
		payload.TopK = &topK
	}

	// Cache the last user turn: after tool results the next request re-sends the
	// same prefix, so this breakpoint is the one that protects the warm cache.
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" {
			markCacheBreakpoint(messages[i].Content)
			break
		}
	}
	return payload, nil
}

type anthropicContentBlock struct {
	Type      string          `json:"type"`
	Text      string          `json:"text,omitempty"`
	Thinking  string          `json:"thinking,omitempty"`
	Signature string          `json:"signature,omitempty"`
	ID        string          `json:"id,omitempty"`
	Name      string          `json:"name,omitempty"`
	Input     json.RawMessage `json:"input,omitempty"`
}

type anthropicUsage struct {
	InputTokens              int `json:"input_tokens"`
	OutputTokens             int `json:"output_tokens"`
	CacheCreationInputTokens int `json:"cache_creation_input_tokens"`
	CacheReadInputTokens     int `json:"cache_read_input_tokens"`
}

type anthropicResponse struct {
	ID          string                  `json:"id"`
	Type        string                  `json:"type"`
	Role        string                  `json:"role"`
	Model       string                  `json:"model"`
	Content     []anthropicContentBlock `json:"content"`
	StopReason  string                  `json:"stop_reason"`
	Usage       *anthropicUsage         `json:"usage"`
	PromptCache *types.PromptCache      `json:"prompt_cache"`
	Error       *anthropicError         `json:"error"`
}

type anthropicError struct {
	Type    string `json:"type"`
	Message string `json:"message"`
}

func anthropicFinishReason(stopReason string, hasToolCalls bool) string {
	switch stopReason {
	case "max_tokens":
		return "length"
	case "tool_use":
		return "tool_calls"
	case "end_turn", "stop_sequence", "refusal":
		return "stop"
	case "":
		if hasToolCalls {
			return "tool_calls"
		}
		return "stop"
	default:
		return stopReason
	}
}

func anthropicToolArguments(input json.RawMessage) string {
	if len(input) == 0 || string(input) == "null" {
		return "{}"
	}
	var object map[string]json.RawMessage
	if err := json.Unmarshal(input, &object); err != nil || object == nil {
		return "{}"
	}
	normalized, err := json.Marshal(object)
	if err != nil {
		return "{}"
	}
	return string(normalized)
}

// anthropicToChatResponse keeps canonical fields separate: text stays content,
// thinking stays reasoning_content, and tool_use becomes a structured tool call
// with JSON arguments. Cache counters feed the compaction economic gate.
func anthropicToChatResponse(resp *anthropicResponse, fallbackModel string) (*types.ChatResponse, error) {
	if resp == nil {
		return nil, errors.New("Anthropic response is missing")
	}
	if resp.Error != nil && resp.Error.Message != "" {
		return nil, fmt.Errorf("LLM server error: %s", resp.Error.Message)
	}
	if len(resp.Content) == 0 {
		return nil, errors.New("Anthropic response contained no content blocks")
	}
	message := types.Message{Role: "assistant"}
	var texts, reasonings []string
	for _, block := range resp.Content {
		switch block.Type {
		case "text":
			if block.Text != "" {
				texts = append(texts, block.Text)
			}
		case "thinking":
			if block.Thinking != "" {
				reasonings = append(reasonings, block.Thinking)
			}
		case "tool_use":
			if strings.TrimSpace(block.Name) == "" || strings.TrimSpace(block.ID) == "" {
				return nil, errors.New("Anthropic tool_use block is missing id or name")
			}
			message.ToolCalls = append(message.ToolCalls, types.ToolCall{
				ID: block.ID, Type: "function",
				Function: types.ToolCallFunction{Name: block.Name, Arguments: anthropicToolArguments(block.Input)},
			})
		}
	}
	message.Content = strings.Join(texts, "\n\n")
	message.ReasoningContent = strings.Join(reasonings, "\n\n")
	if message.Content == "" && message.ReasoningContent == "" && len(message.ToolCalls) == 0 {
		return nil, errors.New("Anthropic response contained no usable content")
	}
	model := resp.Model
	if model == "" {
		model = fallbackModel
	}
	out := &types.ChatResponse{
		ID: resp.ID, Object: "chat.completion", Model: model,
		Choices: []types.ChatChoice{{
			Index: 0, Message: message,
			FinishReason: anthropicFinishReason(resp.StopReason, len(message.ToolCalls) > 0),
		}},
	}
	if resp.Usage != nil {
		usage := &types.Usage{
			PromptTokens:     resp.Usage.InputTokens,
			CompletionTokens: resp.Usage.OutputTokens,
			TotalTokens:      resp.Usage.InputTokens + resp.Usage.OutputTokens,
		}
		if resp.Usage.CacheReadInputTokens > 0 || resp.Usage.CacheCreationInputTokens > 0 {
			usage.PromptTokensDetails = &types.TokenDetails{
				CachedTokens:     resp.Usage.CacheReadInputTokens,
				CacheWriteTokens: resp.Usage.CacheCreationInputTokens,
			}
		}
		out.Usage = usage
	}
	cacheRead := 0
	if resp.Usage != nil {
		cacheRead = resp.Usage.CacheReadInputTokens
	}
	if cacheRead > 0 || resp.PromptCache != nil {
		cache := types.PromptCache{CachedTokens: cacheRead, CacheHit: cacheRead > 0}
		if resp.PromptCache != nil {
			if cache.CachedTokens == 0 {
				cache.CachedTokens = resp.PromptCache.CachedTokens
			}
			cache.CacheHit = cache.CacheHit || resp.PromptCache.CacheHit
		}
		out.PromptCache = &cache
	}
	return out, nil
}

func (c *AnthropicLLMClient) CallLLM(ctx context.Context, req types.ChatRequest) (*types.ChatResponse, error) {
	if req.RequestID == "" {
		req.RequestID = types.NewRequestID()
	}
	payload, err := BuildAnthropicPayload(req)
	if err != nil {
		return nil, err
	}
	body, err := json.Marshal(payload)
	if err != nil {
		return nil, err
	}
	endpoint, err := c.messagesURL()
	if err != nil {
		return nil, fmt.Errorf("invalid Anthropic endpoint: %w", err)
	}
	if req.OnDelta != nil {
		return c.callStream(ctx, req, body, endpoint)
	}
	return c.callOnce(ctx, req, body, endpoint)
}

func (c *AnthropicLLMClient) callOnce(ctx context.Context, req types.ChatRequest, body []byte, endpoint string) (*types.ChatResponse, error) {
	const maxRetries = 3
	initialBackoff := 1 * time.Second
	var lastErr error
	for attempt := 0; attempt < maxRetries; attempt++ {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("context canceled before attempt %d: %w", attempt+1, err)
		}
		httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
		if err != nil {
			return nil, err
		}
		httpReq.Header.Set("Content-Type", "application/json")
		c.authorize(httpReq)
		client := c.HTTPClient
		if client == nil {
			client = http.DefaultClient
		}
		resp, err := client.Do(httpReq)
		if err == nil && resp.StatusCode >= 200 && resp.StatusCode < 300 {
			defer resp.Body.Close()
			limited := io.LimitReader(resp.Body, anthropicMaxStreamBody)
			var decoded anthropicResponse
			if decodeErr := json.NewDecoder(limited).Decode(&decoded); decodeErr != nil {
				return nil, fmt.Errorf("failed to decode Anthropic response: %w", decodeErr)
			}
			return anthropicToChatResponse(&decoded, req.Model)
		}
		lastErr = err
		if resp != nil {
			data, _ := io.ReadAll(io.LimitReader(resp.Body, anthropicMaxErrorBody))
			resp.Body.Close()
			lastErr = fmt.Errorf("LLM server returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(data)))
			if resp.StatusCode >= 400 && resp.StatusCode < 500 && resp.StatusCode != http.StatusTooManyRequests {
				return nil, lastErr
			}
		}
		if err != nil && ctx.Err() != nil {
			return nil, ctx.Err()
		}
		if attempt < maxRetries-1 {
			backoff := initialBackoff * (1 << attempt)
			fmt.Printf("\033[33m[%s] ⚠️ Anthropic request failed (attempt %d/%d). Retrying in %v...\033[0m\n",
				time.Now().Format("15:04:05"), attempt+1, maxRetries, backoff)
			select {
			case <-time.After(backoff):
			case <-ctx.Done():
				return nil, fmt.Errorf("Anthropic request canceled during backoff: %w", ctx.Err())
			}
		}
	}
	return nil, fmt.Errorf("Anthropic call failed after %d attempts: %v", maxRetries, lastErr)
}

type anthropicStreamBlock struct {
	kind      string
	id        string
	name      string
	initial   json.RawMessage
	text      strings.Builder
	thinking  strings.Builder
	inputJSON strings.Builder
}

type anthropicStreamState struct {
	id           string
	model        string
	inputTokens  int
	cacheCreate  int
	cacheRead    int
	outputTokens int
	stopReason   string
	promptCache  *types.PromptCache
	blocks       map[int]*anthropicStreamBlock
	gotStop      bool
}

// callStream consumes the Anthropic SSE event sequence. Streaming requests are
// never retried: after the first delta a retry would duplicate output.
func (c *AnthropicLLMClient) callStream(ctx context.Context, req types.ChatRequest, body []byte, endpoint string) (*types.ChatResponse, error) {
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	c.authorize(httpReq)
	client := c.HTTPClient
	if client == nil {
		client = http.DefaultClient
	}
	resp, err := client.Do(httpReq)
	if err != nil {
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, fmt.Errorf("streaming Anthropic request failed: %w", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		data, _ := io.ReadAll(io.LimitReader(resp.Body, anthropicMaxErrorBody))
		return nil, fmt.Errorf("LLM server returned HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(data)))
	}

	state := &anthropicStreamState{blocks: make(map[int]*anthropicStreamBlock)}
	var dataLines []string
	var lineBuffer []byte
	var totalBytes, eventBytes int
	emit := func(delta types.StreamDelta) {
		if req.OnDelta != nil && (delta.Content != "" || delta.Reasoning != "") {
			req.OnDelta(delta)
		}
	}
	processEvent := func() error {
		if len(dataLines) == 0 {
			return nil
		}
		data := strings.Join(dataLines, "\n")
		dataLines = dataLines[:0]
		if data == "[DONE]" {
			state.gotStop = true
			return nil
		}
		var event struct {
			Type         string                 `json:"type"`
			Index        int                    `json:"index"`
			Message      *anthropicResponse     `json:"message"`
			ContentBlock *anthropicContentBlock `json:"content_block"`
			Delta        struct {
				Type        string `json:"type"`
				Text        string `json:"text"`
				Thinking    string `json:"thinking"`
				PartialJSON string `json:"partial_json"`
				StopReason  string `json:"stop_reason"`
			} `json:"delta"`
			Usage       *anthropicUsage    `json:"usage"`
			PromptCache *types.PromptCache `json:"prompt_cache"`
			Error       *anthropicError    `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &event); err != nil {
			return fmt.Errorf("invalid streaming Anthropic event: %w", err)
		}
		switch event.Type {
		case "message_start":
			if event.Message == nil {
				return errors.New("Anthropic stream message_start is missing message")
			}
			state.id, state.model = event.Message.ID, event.Message.Model
			if event.Message.Usage != nil {
				state.inputTokens = event.Message.Usage.InputTokens
				state.cacheCreate = event.Message.Usage.CacheCreationInputTokens
				state.cacheRead = event.Message.Usage.CacheReadInputTokens
			}
		case "content_block_start":
			if event.ContentBlock == nil {
				return errors.New("Anthropic stream content_block_start is missing content_block")
			}
			if event.Index < 0 || event.Index >= anthropicMaxStreamToolCall*2 {
				return fmt.Errorf("Anthropic stream returned unsupported block index %d", event.Index)
			}
			state.blocks[event.Index] = &anthropicStreamBlock{
				kind: event.ContentBlock.Type, id: event.ContentBlock.ID,
				name: event.ContentBlock.Name, initial: event.ContentBlock.Input,
			}
		case "content_block_delta":
			block := state.blocks[event.Index]
			if block == nil {
				return fmt.Errorf("Anthropic stream delta for unopened block index %d", event.Index)
			}
			switch event.Delta.Type {
			case "text_delta":
				if event.Delta.Text != "" {
					block.text.WriteString(event.Delta.Text)
					emit(types.StreamDelta{Content: event.Delta.Text})
				}
			case "thinking_delta":
				if event.Delta.Thinking != "" {
					block.thinking.WriteString(event.Delta.Thinking)
					emit(types.StreamDelta{Reasoning: event.Delta.Thinking})
				}
			case "input_json_delta":
				block.inputJSON.WriteString(event.Delta.PartialJSON)
			}
		case "content_block_stop":
			if state.blocks[event.Index] == nil {
				return fmt.Errorf("Anthropic stream stop for unopened block index %d", event.Index)
			}
		case "message_delta":
			state.stopReason = event.Delta.StopReason
			if event.Usage != nil {
				state.outputTokens = event.Usage.OutputTokens
			}
			if event.PromptCache != nil {
				state.promptCache = event.PromptCache
			}
		case "message_stop":
			state.gotStop = true
		case "ping":
			// Keepalive; no data.
		case "error":
			if event.Error != nil && event.Error.Message != "" {
				return fmt.Errorf("LLM streaming error: %s", event.Error.Message)
			}
			return errors.New("LLM streaming error")
		}
		return nil
	}

	reader := bufio.NewReader(resp.Body)
	for !state.gotStop {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		fragment, readErr := reader.ReadSlice('\n')
		totalBytes += len(fragment)
		if totalBytes > anthropicMaxStreamBody {
			return nil, fmt.Errorf("streaming Anthropic response exceeded %d bytes", anthropicMaxStreamBody)
		}
		lineBuffer = append(lineBuffer, fragment...)
		if len(lineBuffer) > anthropicMaxStreamLine {
			return nil, fmt.Errorf("streaming Anthropic line exceeded %d bytes", anthropicMaxStreamLine)
		}
		if readErr == bufio.ErrBufferFull {
			continue
		}
		if readErr != nil && readErr != io.EOF {
			return nil, fmt.Errorf("read streaming Anthropic response: %w", readErr)
		}
		line := string(lineBuffer)
		lineBuffer = lineBuffer[:0]
		line = strings.TrimSuffix(strings.TrimSuffix(line, "\n"), "\r")
		if len(line) > 0 {
			eventBytes += len(line) + 1
			if eventBytes > anthropicMaxStreamEvent {
				return nil, fmt.Errorf("streaming Anthropic event exceeded %d bytes", anthropicMaxStreamEvent)
			}
		}
		if line == "" {
			if err := processEvent(); err != nil {
				return nil, err
			}
			eventBytes = 0
		} else if strings.HasPrefix(line, ":") {
			// SSE comment keepalive.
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
	if !state.gotStop {
		return nil, errors.New("streaming Anthropic response ended before message_stop")
	}
	if len(dataLines) > 0 {
		if err := processEvent(); err != nil {
			return nil, err
		}
	}
	if state.stopReason == "" {
		return nil, errors.New("streaming Anthropic response ended before a stop_reason")
	}

	indexes := make([]int, 0, len(state.blocks))
	for index := range state.blocks {
		indexes = append(indexes, index)
	}
	for i := 0; i < len(indexes); i++ {
		for j := i + 1; j < len(indexes); j++ {
			if indexes[j] < indexes[i] {
				indexes[i], indexes[j] = indexes[j], indexes[i]
			}
		}
	}
	response := &anthropicResponse{ID: state.id, Model: state.model, StopReason: state.stopReason}
	seenIDs := make(map[string]struct{})
	for _, index := range indexes {
		block := state.blocks[index]
		switch block.kind {
		case "text":
			response.Content = append(response.Content, anthropicContentBlock{Type: "text", Text: block.text.String()})
		case "thinking":
			response.Content = append(response.Content, anthropicContentBlock{Type: "thinking", Thinking: block.thinking.String()})
		case "tool_use":
			arguments := block.inputJSON.String()
			if strings.TrimSpace(arguments) == "" {
				arguments = string(block.initial)
			}
			if block.id == "" || block.name == "" {
				return nil, fmt.Errorf("Anthropic stream tool_use block at index %d is missing id or name", index)
			}
			var object map[string]json.RawMessage
			if json.Unmarshal([]byte(arguments), &object) != nil || object == nil {
				return nil, fmt.Errorf("Anthropic stream tool_use block at index %d has incomplete or invalid input", index)
			}
			if _, exists := seenIDs[block.id]; exists {
				return nil, fmt.Errorf("Anthropic stream returned duplicate tool_use id %q", block.id)
			}
			seenIDs[block.id] = struct{}{}
			normalized, _ := json.Marshal(object)
			response.Content = append(response.Content, anthropicContentBlock{
				Type: "tool_use", ID: block.id, Name: block.name, Input: normalized,
			})
		}
	}
	response.Usage = &anthropicUsage{
		InputTokens:              state.inputTokens,
		OutputTokens:             state.outputTokens,
		CacheCreationInputTokens: state.cacheCreate,
		CacheReadInputTokens:     state.cacheRead,
	}
	response.PromptCache = state.promptCache
	return anthropicToChatResponse(response, req.Model)
}
