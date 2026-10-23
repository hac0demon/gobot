package agent

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"gobot/pkg/config"
	"gobot/pkg/types"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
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
	Model       string            `json:"model"`
	Messages    []OutboundMessage `json:"messages"`
	SessionID   string            `json:"session_id,omitempty"`
	UserID      string            `json:"user_id,omitempty"`
	RequestID   string            `json:"request_id,omitempty"`
	MaxTokens   int               `json:"max_tokens,omitempty"`
	Temperature float64           `json:"temperature"`
	TopP        *float64          `json:"top_p,omitempty"`
	TopK        *int              `json:"top_k,omitempty"`
	Thinking    *bool             `json:"thinking,omitempty"`
	Tools       any               `json:"tools,omitempty"`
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
	if m.ContextSize > 0 {
		return int(m.ContextSize)
	}
	return int(m.ContextLength)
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

func PreparePayloadForGemmaTemplate(req types.ChatRequest) OutboundChatRequest {
	thinking := req.Thinking
	profile := config.ProfileForModel(req.Model)
	if thinking == nil && profile.SupportsThinking {
		defaultThinking := profile.ThinkingDefault
		thinking = &defaultThinking
	}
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
		Model:       req.Model,
		Messages:    outboundMsgs,
		SessionID:   req.SessionID,
		UserID:      req.UserID,
		RequestID:   req.RequestID,
		MaxTokens:   req.MaxTokens,
		Temperature: req.Temperature,
		TopP:        req.TopP,
		TopK:        req.TopK,
		Thinking:    thinking,
		Tools:       req.Tools,
	}
}

func (c *DefaultLLMClient) CallLLM(ctx context.Context, req types.ChatRequest) (*types.ChatResponse, error) {
	outboundReq := PreparePayloadForGemmaTemplate(req)

	jsonData, err := json.Marshal(outboundReq)
	if err != nil {
		return nil, err
	}

	maxRetries := 3
	initialBackoff := 1 * time.Second
	var lastErr error

	baseURL := c.BaseURL
	if baseURL == "" {
		baseURL = GetBaseURL()
	}

	for i := 0; i < maxRetries; i++ {
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("context canceled before attempt %d: %w", i+1, err)
		}

		reqHttp, err := http.NewRequestWithContext(ctx, "POST", baseURL+"/chat/completions", bytes.NewBuffer(jsonData))
		if err != nil {
			return nil, err
		}
		reqHttp.Header.Set("Content-Type", "application/json")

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
				extractedCalls, cleaned := GetToolAdapter(req.Model).ParseToolCalls(message.Content)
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

func GetToolCallSignature(toolCalls []types.ToolCall) string {
	var sigs []string
	for _, tc := range toolCalls {
		sigs = append(sigs, fmt.Sprintf("%s:%s", tc.Function.Name, tc.Function.Arguments))
	}
	return strings.Join(sigs, "|")
}

func RepairToolCallArguments(raw string) string {
	return raw
}

// DeduplicateContextAttachments prevents context bloat by ensuring auto-attached files
// are only kept the FIRST time they appear in the conversation history.
func DeduplicateContextAttachments(messages *[]types.Message) {
	seen := make(map[string]bool)
	headerRe := regexp.MustCompile(`\[ATTACHED (?:FILE CONTEXT|PACKAGE FILES): (.*?)\]:`)

	for i := range *messages {
		if (*messages)[i].Role == "user" || (*messages)[i].Role == "system" {
			content := (*messages)[i].Content
			matches := headerRe.FindAllStringSubmatchIndex(content, -1)
			if len(matches) == 0 {
				continue
			}

			var result strings.Builder
			lastIndex := 0

			for j, match := range matches {
				// match[0]:match[1] is the full header: "[ATTACHED FILE CONTEXT: path]:"
				// match[2]:match[3] is the captured path
				path := content[match[2]:match[3]]

				// Find where this block ends (start of the NEXT match, or end of string)
				endOfBlock := len(content)
				if j+1 < len(matches) {
					endOfBlock = matches[j+1][0]
				}

				// Write any standard text that appeared before this header
				result.WriteString(content[lastIndex:match[0]])

				if seen[path] {
					// Duplicate found: Write the header, substitute the payload, and skip the original block
					result.WriteString(content[match[0]:match[1]])
					result.WriteString("\n(Content omitted - already present in earlier context)\n\n")
				} else {
					// First time seeing this file: Mark as seen and write the header + full content
					seen[path] = true
					result.WriteString(content[match[0]:endOfBlock])
				}

				lastIndex = endOfBlock
			}

			// Write any remaining text after the last block
			result.WriteString(content[lastIndex:])
			(*messages)[i].Content = result.String()
		}
	}
}

func SaveSessionHistory(sessionDir string, messages []types.Message) {
	if sessionDir == "" {
		return
	}

	_ = os.MkdirAll(sessionDir, 0755)
	historyPath := filepath.Join(sessionDir, "history.json")

	data, err := json.MarshalIndent(messages, "", "  ")
	if err != nil {
		return
	}

	_ = os.WriteFile(historyPath, data, 0644)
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
	case "run_terminal_command", "shell_exec":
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
	words := strings.Fields(input)
	var appendedCode strings.Builder
	seen := make(map[string]bool)

	validExts := []string{
		".go", ".md", ".json", ".yaml", ".yml", ".toml",
		".ts", ".js", ".py", ".java", ".rs", ".sql", ".sh",
	}

	for _, word := range words {
		// 1. Strip XML tags (e.g. "<file>path/to/file.java</file>" -> "path/to/file.java")
		cleanPath := xmlTagRe.ReplaceAllString(word, "")

		// 2. Clean boundary punctuation
		cleanPath = strings.Trim(cleanPath, "`'\",:;()[]{}<>")

		// 3. Extract inner file path from parenthesized tokens (e.g. "method(BasePolicyPathUtil.java:453)" -> "BasePolicyPathUtil.java:453")
		if openParen := strings.LastIndex(cleanPath, "("); openParen != -1 {
			cleanPath = cleanPath[openParen+1:]
		}

		// 4. Strip trailing stack trace line numbers (e.g. "BasePolicyPathUtil.java:453" -> "BasePolicyPathUtil.java")
		if idx := strings.LastIndex(cleanPath, ":"); idx != -1 {
			suffix := cleanPath[idx+1:]
			isLineNum := len(suffix) > 0
			for _, r := range suffix {
				if r < '0' || r > '9' {
					isLineNum = false
					break
				}
			}
			if isLineNum {
				cleanPath = cleanPath[:idx]
			}
		}

		cleanPath = filepath.Clean(cleanPath)
		if cleanPath == "" || cleanPath == "." || seen[cleanPath] {
			continue
		}

		targetDir := ""
		if info, err := os.Stat(cleanPath); err == nil && info.IsDir() {
			targetDir = cleanPath
		} else if strings.Contains(word, "/") || strings.Contains(word, "\\") {
			cleanPathSlash := filepath.ToSlash(cleanPath)
			if strings.Count(cleanPathSlash, "/") >= 1 {
				_ = filepath.WalkDir(".", func(path string, d os.DirEntry, err error) error {
					if err != nil || !d.IsDir() {
						return nil
					}
					if shouldSkipDir(d.Name()) {
						return filepath.SkipDir
					}
					pSlash := filepath.ToSlash(path)
					if strings.HasSuffix(pSlash, cleanPathSlash) {
						targetDir = path
						return filepath.SkipAll
					}
					return nil
				})
			}
		}

		if targetDir != "" && !seen[targetDir] {
			var bundleFiles []string
			var totalSize int64

			_ = filepath.WalkDir(targetDir, func(p string, d os.DirEntry, err error) error {
				if err != nil {
					return nil
				}
				if d.IsDir() {
					if shouldSkipDir(d.Name()) && p != targetDir {
						return filepath.SkipDir
					}
					return nil
				}

				fileNameLower := strings.ToLower(d.Name())
				hasValidExt := false
				for _, ext := range validExts {
					if strings.HasSuffix(fileNameLower, ext) {
						hasValidExt = true
						break
					}
				}

				if hasValidExt {
					if fi, err := d.Info(); err == nil {
						totalSize += fi.Size()
						bundleFiles = append(bundleFiles, p)
					}
				}
				return nil
			})

			if len(bundleFiles) > 0 {
				seen[targetDir] = true
				targetDirSlash := filepath.ToSlash(targetDir)

				var mcpOutline string
				if lctx != nil && lctx.Registry != nil {
					toolNames := []string{"codegraph_explore", "explore", "get_outline"}
					for _, tName := range toolNames {
						if tool := lctx.Registry.Get(tName); tool != nil {
							payloadBytes, _ := json.Marshal(map[string]string{
								"query": targetDirSlash,
								"path":  targetDirSlash,
								"dir":   targetDirSlash,
							})

							res, err := lctx.Registry.Execute(ctx, tName, payloadBytes)
							if err == nil && res != "" && !strings.Contains(strings.ToLower(res), "error") {
								mcpOutline = res
								break
							}
						}
					}
				}

				if mcpOutline != "" {
					appendedCode.WriteString(fmt.Sprintf("\n\n[ATTACHED PACKAGE OUTLINE (via CodeGraph MCP): %s]:\n```\n%s\n```", targetDirSlash, mcpOutline))
					fmt.Printf("\033[35m⚡ [Auto-Context] Attached MCP CodeGraph outline for '%s'\033[0m\n", targetDirSlash)
				} else if totalSize <= maxPackageBundleBytes {
					appendedCode.WriteString(fmt.Sprintf("\n\n[ATTACHED PACKAGE BUNDLE: %s (%d files, %d bytes)]:", targetDirSlash, len(bundleFiles), totalSize))
					for _, fp := range bundleFiles {
						fpSlash := filepath.ToSlash(fp)
						seen[fp] = true
						seen[fpSlash] = true
						seen[filepath.Base(fp)] = true
						if data, err := os.ReadFile(fp); err == nil {
							appendedCode.WriteString(fmt.Sprintf("\n\n--- File: %s ---\n```\n%s\n```", fpSlash, string(data)))
						}
					}
					fmt.Printf("\033[35m⚡ [Auto-Context] Bundled package '%s' (%d files, %d KB)\033[0m\n", targetDirSlash, len(bundleFiles), totalSize/1024)
				} else {
					appendedCode.WriteString(fmt.Sprintf("\n\n[ATTACHED PACKAGE FILES: %s (%d files)]:\n", targetDirSlash, len(bundleFiles)))
					for _, fp := range bundleFiles {
						appendedCode.WriteString(fmt.Sprintf("- %s\n", filepath.ToSlash(fp)))
					}
					appendedCode.WriteString("\n(Note: Raw file contents omitted to save context. Use 'read_local_file' or 'codegraph_explore' to inspect them.)\n")
					fmt.Printf("\033[35m⚡ [Auto-Context] Attached file list for '%s' (%d files)\033[0m\n", targetDirSlash, len(bundleFiles))
				}
				continue
			}
		}

		// Standalone file check
		hasValidExt := false
		fileNameLower := strings.ToLower(cleanPath)
		for _, ext := range validExts {
			if strings.HasSuffix(fileNameLower, ext) {
				hasValidExt = true
				break
			}
		}

		if !hasValidExt {
			continue
		}

		targetFilePath := ""

		if info, err := os.Stat(cleanPath); err == nil && !info.IsDir() {
			targetFilePath = cleanPath
		} else {
			// Search for standalone source files even without slashes
			cleanBase := filepath.Base(cleanPath)
			_ = filepath.WalkDir(".", func(path string, d os.DirEntry, err error) error {
				if err != nil {
					return nil
				}
				if d.IsDir() {
					if shouldSkipDir(d.Name()) {
						return filepath.SkipDir
					}
					return nil
				}
				if strings.EqualFold(d.Name(), cleanBase) {
					targetFilePath = path
					return filepath.SkipAll
				}
				return nil
			})
		}

		// FIX: Check 'seen' and register after resolving targetFilePath
		if targetFilePath != "" && !seen[targetFilePath] {
			targetFilePathSlash := filepath.ToSlash(targetFilePath)
			seen[cleanPath] = true
			seen[targetFilePath] = true
			seen[targetFilePathSlash] = true
			if data, err := os.ReadFile(targetFilePath); err == nil && len(data) > 0 {
				content := string(data)
				if len(content) > 8000 {
					content = content[:8000] + "\n... [File truncated for auto-injection] ..."
				}
				fmt.Printf("\033[35m⚡ [Auto-Context] Attached file: %s (%d bytes)\033[0m\n", targetFilePathSlash, len(content))
				appendedCode.WriteString(fmt.Sprintf("\n\n[ATTACHED FILE CONTEXT: %s]:\n```\n%s\n```", targetFilePathSlash, content))
			}
		}
	}
	return input + appendedCode.String()
}

func TrimOldToolResults(messages []types.Message, keepRecentTurns int) []types.Message {
	trimmed := make([]types.Message, len(messages))
	copy(trimmed, messages)

	cutoffIdx := len(trimmed) - keepRecentTurns
	if cutoffIdx < 1 {
		cutoffIdx = 1
	}

	for i := 1; i < len(trimmed); i++ {
		if trimmed[i].Role == "tool" {
			if i < cutoffIdx && len(trimmed[i].Content) > 300 {
				trimmed[i].Content = fmt.Sprintf(
					"[Tool output from earlier turn truncated - Content superseded (%d bytes released)]",
					len(trimmed[i].Content),
				)
			} else if len(trimmed[i].Content) > 25000 {
				trimmed[i].Content = trimmed[i].Content[:25000] + "\n... [Legacy Tool Output Hard Truncated to Recover Context]"
			}
		}
	}

	return trimmed
}

func PruneContextIfNecessary(lctx *LoopContext) {
	if lctx == nil || lctx.Messages == nil || len(*lctx.Messages) < 8 || lctx.CtxManager == nil {
		return
	}

	*lctx.Messages = TrimOldToolResults(*lctx.Messages, 6)

	totalTokens := EstimateMessageTokens(*lctx.Messages, nil)
	maxWindow := lctx.MaxContextLength
	threshold := int(float64(maxWindow) * 0.65)

	if totalTokens < threshold {
		return
	}

	fmt.Printf("\033[33m🧹 [Context Ceiling Reached] %d/%d tokens (65%% threshold). Summarizing history via SESSION_PROTOCOL...\033[0m\n", totalTokens, maxWindow)

	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Second)
	defer cancel()

	compressedMessages, err := lctx.CtxManager.Summarize(
		ctx,
		lctx.LLMClient,
		*lctx.ModelID,
		*lctx.Messages,
	)

	if err != nil {
		fmt.Printf("\033[31m⚠️ LLM Context Summarization failed (%v). Falling back to emergency truncation.\033[0m\n", err)
		fallbackTruncateMessages(lctx)
		return
	}

	*lctx.Messages = compressedMessages
	lctx.CompactionCount++

	newTokens := EstimateMessageTokens(*lctx.Messages, nil)
	fmt.Printf("\033[32m✔ Context successfully compressed to %d tokens using SESSION_PROTOCOL\033[0m\n", newTokens)

	if lctx.CompactionCount >= 2 || newTokens > int(float64(maxWindow)*0.60) {
		promptProactiveHandoff(ctx, lctx, newTokens, maxWindow)
	}
}

func fallbackTruncateMessages(lctx *LoopContext) {
	if len(*lctx.Messages) <= 2 {
		return
	}
	systemMsg := (*lctx.Messages)[0]

	recent := (*lctx.Messages)[len(*lctx.Messages)-2:]
	*lctx.Messages = append([]types.Message{systemMsg}, recent...)

	for i := 1; i < len(*lctx.Messages); i++ {
		if len((*lctx.Messages)[i].Content) > 30000 {
			(*lctx.Messages)[i].Content = (*lctx.Messages)[i].Content[:30000] + "\n... [EMERGENCY TRUNCATION TO RECOVER CONTEXT]"
		}
	}
}

func promptProactiveHandoff(ctx context.Context, lctx *LoopContext, currentTokens, maxWindow int) {
	drainStdin()

	fmt.Printf("\n\033[33m💡 [CONTEXT PRESSURE WARNING]: History has been compressed %d times (%d/%d tokens).\033[0m\n",
		lctx.CompactionCount, currentTokens, maxWindow)
	fmt.Println("   To prevent quality degradation, it is recommended to create a handoff document and start a fresh session.")
	fmt.Print("\033[1;33mWould you like to generate a handoff document now? [y/N]: \033[0m")

	reader := bufio.NewReader(os.Stdin)
	input, _ := reader.ReadString('\n')
	input = strings.TrimSpace(strings.ToLower(input))

	if input == "y" || input == "yes" {
		docPath, err := GenerateHandoffDocument(ctx, lctx, "")
		if err == nil {
			fmt.Printf("\033[32m✔ Handoff document generated at '%s'. Resume in a new session with '--resume'.\033[0m\n\n", docPath)
		} else {
			fmt.Printf("\033[31m❌ Failed generating handoff document: %v\033[0m\n\n", err)
		}
	}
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

func ShouldEscalateTier(currentTurnPrompt string, fastProbeThreshold int) bool {
	if fastProbeThreshold <= 0 {
		fastProbeThreshold = 1500
	}
	turnTokens := types.EstimateMessageTokens([]types.Message{{Role: "user", Content: currentTurnPrompt}}, nil)
	return turnTokens > fastProbeThreshold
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
