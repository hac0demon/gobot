package agent

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"gobot/pkg/types"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"time"
)

const maxPackageBundleBytes int64 = 65536 // 64 KB threshold
const defaultLMStudioURL = "http://localhost:1234/v1"

var (
	prewarmedModels = make(map[string]bool)
	prewarmMutex    sync.Mutex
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

// Outbound structures satisfy local LLM Jinja2 templates (such as Gemma 4)
// that require tool_calls[].function.arguments to be a JSON Object (mapping)
// rather than a serialized JSON string.
type OutboundFunctionCall struct {
	Name      string `json:"name"`
	Arguments any    `json:"arguments"` // Deserialized map[string]any
}

type OutboundToolCall struct {
	ID       string               `json:"id"`
	Type     string               `json:"type"`
	Function OutboundFunctionCall `json:"function"`
}

type OutboundMessage struct {
	Role       string             `json:"role"`
	Name       string             `json:"name,omitempty"` // Preserves function name
	Content    string             `json:"content"`
	ToolCallID string             `json:"tool_call_id,omitempty"`
	ToolCalls  []OutboundToolCall `json:"tool_calls,omitempty"`
}

type OutboundChatRequest struct {
	Model       string            `json:"model"`
	Messages    []OutboundMessage `json:"messages"`
	MaxTokens   int               `json:"max_tokens,omitempty"`
	Temperature float64           `json:"temperature,omitempty"`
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
	// FIX: Don't skip the root directory when doing filepath.WalkDir(".")
	if name == "." {
		return false
	}

	// Skip known ignored directories, bazel artifacts, and hidden folders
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

// DefaultLLMClient implements types.LLMClient over standard HTTP
type DefaultLLMClient struct {
	HTTPClient *http.Client
	BaseURL    string
}

func NewDefaultLLMClient(client *http.Client, baseURL string) *DefaultLLMClient {
	if baseURL == "" {
		baseURL = GetBaseURL()
	}
	if client == nil {
		client = &http.Client{Timeout: 360 * time.Second}
	}
	return &DefaultLLMClient{
		HTTPClient: client,
		BaseURL:    baseURL,
	}
}

// PreparePayloadForGemmaTemplate converts tool call arguments into JSON objects
// and populates assistant text content to prevent blank model turns in local engines.
func PreparePayloadForGemmaTemplate(req types.ChatRequest) OutboundChatRequest {
	outboundMsgs := make([]OutboundMessage, len(req.Messages))

	for i, msg := range req.Messages {
		outMsg := OutboundMessage{
			Role:       msg.Role,
			Name:       msg.Name,
			Content:    msg.Content,
			ToolCallID: msg.ToolCallID,
		}

		if len(msg.ToolCalls) > 0 {
			outMsg.ToolCalls = make([]OutboundToolCall, len(msg.ToolCalls))
			for j, tc := range msg.ToolCalls {
				var parsedArgs map[string]any
				if err := json.Unmarshal([]byte(tc.Function.Arguments), &parsedArgs); err != nil {
					parsedArgs = map[string]any{}
				}

				toolType := tc.Type
				if toolType == "" {
					toolType = "function"
				}

				outMsg.ToolCalls[j] = OutboundToolCall{
					ID:   tc.ID,
					Type: toolType,
					Function: OutboundFunctionCall{
						Name:      tc.Function.Name,
						Arguments: parsedArgs,
					},
				}
			}
		}
		outboundMsgs[i] = outboundMsgs[i]
		outboundMsgs[i] = outMsg
	}

	return OutboundChatRequest{
		Model:       req.Model,
		Messages:    outboundMsgs,
		MaxTokens:   req.MaxTokens,
		Temperature: req.Temperature,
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
		// Exit immediately if context timed out or was canceled
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("context canceled before attempt %d: %w", i+1, err)
		}

		reqHttp, err := http.NewRequestWithContext(ctx, "POST", baseURL+"/chat/completions", bytes.NewBuffer(jsonData))
		if err != nil {
			return nil, err
		}
		reqHttp.Header.Set("Content-Type", "application/json")

		resp, err := c.HTTPClient.Do(reqHttp)
		if err == nil && resp.StatusCode < 500 {
			defer resp.Body.Close()
			var chatResp types.ChatResponse
			if err := json.NewDecoder(resp.Body).Decode(&chatResp); err != nil || len(chatResp.Choices) == 0 {
				return nil, fmt.Errorf("failed to decode response: %v", err)
			}
			// Clean control tokens on all incoming choices
			for i := range chatResp.Choices {
				chatResp.Choices[i].Message.Content = CleanModelResponseContent(chatResp.Choices[i].Message.Content)
			}
			return &chatResp, nil
		}

		lastErr = err
		if resp != nil {
			lastErr = fmt.Errorf("server returned status %d", resp.StatusCode)
			resp.Body.Close()
		}

		// Interrupt backoff sleep immediately if context is canceled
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
	prewarmedModels[modelID] = true
	prewarmMutex.Unlock()

	fmt.Printf("\033[35m🔥 Pre-warming KV prefix cache for [%s]...\033[0m\n", modelID)

	// Enforce strict 3-second timeout to prevent startup hangs
	ctx, cancel := context.WithTimeout(context.Background(), 60*time.Second)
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
		fmt.Printf("\033[32m✔ KV Cache pre-warmed for [%s]\033[0m\n\n", modelID)
	} else {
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

// RepairToolCallArguments performs lightweight token cleanup without slicing or truncating content
func RepairToolCallArguments(raw string) string {
	raw = strings.TrimSpace(raw)
	if raw == "" || raw == "{}" {
		return "{}"
	}

	// 1. Remove Gemma pseudo-tokens and tool tags
	raw = strings.ReplaceAll(raw, `<|"|>,content:<|"|>`, `","content":"`)
	raw = strings.ReplaceAll(raw, `<|"|>`, `"`)
	raw = regexp.MustCompile(`<\|?tool_call\|?>`).ReplaceAllString(raw, "")
	raw = strings.TrimSpace(raw)

	// 2. Fix Schema Hallucinations (e.g., passing a single string instead of an array)
	// Converts "filepaths": "file.txt" to "filepaths": ["file.txt"]
	// This regex safely ignores arrays like "filepaths": ["file.txt"]
	reSinglePath := regexp.MustCompile(`"filepaths"\s*:\s*"([^"]+)"`)
	raw = reSinglePath.ReplaceAllString(raw, `"filepaths": ["$1"]`)

	// Quick check: Return immediately if valid JSON syntax
	var testObj map[string]interface{}
	if json.Unmarshal([]byte(raw), &testObj) == nil {
		return raw
	}

	// 3. Quote unquoted JSON keys (e.g., path: -> "path":)
	unquotedKeyRe := regexp.MustCompile(`([{,]\s*)([a-zA-Z0-9_]+)\s*:`)
	raw = unquotedKeyRe.ReplaceAllString(raw, `$1"$2":`)

	if json.Unmarshal([]byte(raw), &testObj) == nil {
		return raw
	}

	// 4. Fix invalid single backslashes
	var sbEscapes strings.Builder
	runes := []rune(raw)
	n := len(runes)
	for i := 0; i < n; i++ {
		if runes[i] == '\\' && i+1 < n {
			next := runes[i+1]
			if next == '"' || next == '\\' || next == '/' || next == 'b' || next == 'f' || next == 'n' || next == 'r' || next == 't' || next == 'u' {
				sbEscapes.WriteRune('\\')
				sbEscapes.WriteRune(next)
				i++
			} else {
				sbEscapes.WriteString(`\\`)
			}
		} else {
			sbEscapes.WriteRune(runes[i])
		}
	}

	// Return raw string intact so downstream parsers receive the complete tail (path key)
	return sbEscapes.String()
}

func ParseFallbackToolCalls(msg *types.Message) {
	catRe := regexp.MustCompile(`(?s)<\|tool_call\|?>call:(?:gobot:)?(?:cat|read|view)\s+([^\s\{]+)(?:<\|tool_call\|?>)?`)
	if matches := catRe.FindStringSubmatch(msg.Content); len(matches) >= 2 {
		filePath := strings.Trim(matches[1], "`'\"")
		argsJSON, _ := json.Marshal(map[string]string{"filepath": filePath})

		msg.ToolCalls = []types.ToolCall{{
			ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
			Type:     "function",
			Function: types.ToolCallFunction{Name: "read_local_file", Arguments: string(argsJSON)},
		}}
		msg.Content = strings.TrimSpace(catRe.ReplaceAllString(msg.Content, ""))
		return
	}

	grepRe := regexp.MustCompile(`(?s)<\|tool_call\|?>call:(?:gobot:)?(?:grep|rg|search_grep)\b([^\{]*?)(?:\{.*?\})?(?:<\|tool_call\|?>)?`)
	if matches := grepRe.FindStringSubmatch(msg.Content); len(matches) >= 2 {
		rawArgs := strings.TrimSpace(matches[1])
		query := rawArgs
		if qMatch := regexp.MustCompile(`["']([^"']+)["']`).FindStringSubmatch(rawArgs); len(qMatch) >= 2 {
			query = qMatch[1]
		} else {
			query = strings.TrimSpace(regexp.MustCompile(`-[a-zA-Z]+\s+`).ReplaceAllString(query, ""))
		}

		argsJSON, _ := json.Marshal(map[string]string{"query": query, "path": "."})
		msg.ToolCalls = []types.ToolCall{{
			ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
			Type:     "function",
			Function: types.ToolCallFunction{Name: "search_grep", Arguments: string(argsJSON)},
		}}
		msg.Content = strings.TrimSpace(grepRe.ReplaceAllString(msg.Content, ""))
		return
	}

	findRe := regexp.MustCompile(`(?s)<\|tool_call\|?>call:(?:gobot:)?(?:find|ls|dir|find_files)\b([^\{]*?)(?:\{.*?\})?(?:<\|tool_call\|?>)?`)
	if matches := findRe.FindStringSubmatch(msg.Content); len(matches) >= 2 {
		rawArgs := strings.TrimSpace(matches[1])
		pattern := "*"
		if qMatch := regexp.MustCompile(`["']([^"']+)["']`).FindStringSubmatch(rawArgs); len(qMatch) >= 2 {
			pattern = qMatch[1]
		} else if rawArgs != "" && !strings.HasPrefix(rawArgs, "-") {
			pattern = strings.Fields(rawArgs)[0]
		}

		argsJSON, _ := json.Marshal(map[string]string{"pattern": pattern, "path": "."})
		msg.ToolCalls = []types.ToolCall{{
			ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
			Type:     "function",
			Function: types.ToolCallFunction{Name: "find_files", Arguments: string(argsJSON)},
		}}
		msg.Content = strings.TrimSpace(findRe.ReplaceAllString(msg.Content, ""))
		return
	}

	webSearchRe := regexp.MustCompile(`(?s)<\|tool_call\|?>call:(?:gobot:)?(?:search|google|web_search)\b([^\{]*?)(?:\{.*?\})?(?:<\|tool_call\|?>)?`)
	if matches := webSearchRe.FindStringSubmatch(msg.Content); len(matches) >= 2 {
		rawArgs := strings.TrimSpace(matches[1])
		query := rawArgs
		if qMatch := regexp.MustCompile(`["']([^"']+)["']`).FindStringSubmatch(rawArgs); len(qMatch) >= 2 {
			query = qMatch[1]
		} else {
			query = strings.TrimSpace(regexp.MustCompile(`-[a-zA-Z]+\s+`).ReplaceAllString(query, ""))
		}

		argsJSON, _ := json.Marshal(map[string]string{"query": query})
		msg.ToolCalls = []types.ToolCall{{
			ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
			Type:     "function",
			Function: types.ToolCallFunction{Name: "web_search", Arguments: string(argsJSON)},
		}}
		msg.Content = strings.TrimSpace(webSearchRe.ReplaceAllString(msg.Content, ""))
		return
	}

	webFetchRe := regexp.MustCompile(`(?s)<\|tool_call\|?>call:(?:gobot:)?(?:fetch|open_url|open|browse|web_extract|curl)\s+([^\s\{]+)(?:<\|tool_call\|?>)?`)
	if matches := webFetchRe.FindStringSubmatch(msg.Content); len(matches) >= 2 {
		targetURL := strings.Trim(matches[1], "`'\"")

		targetTool := "open_url"
		rawCall := strings.ToLower(matches[0])
		if strings.Contains(rawCall, "extract") || strings.Contains(rawCall, "web_extract") {
			targetTool = "web_extract"
		} else if strings.Contains(rawCall, "curl") {
			targetTool = "curl"
		}

		argsJSON, _ := json.Marshal(map[string]string{"url": targetURL})
		msg.ToolCalls = []types.ToolCall{{
			ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
			Type:     "function",
			Function: types.ToolCallFunction{Name: targetTool, Arguments: string(argsJSON)},
		}}
		msg.Content = strings.TrimSpace(webFetchRe.ReplaceAllString(msg.Content, ""))
		return
	}

	gitRe := regexp.MustCompile(`(?s)<\|tool_call\|?>call:(?:gobot:)?git\s+([a-zA-Z0-9_-]+)?(.*?)?(?:<\|tool_call\|?>)?`)
	if matches := gitRe.FindStringSubmatch(msg.Content); len(matches) >= 2 {
		subCmd := strings.ToLower(strings.TrimSpace(matches[1]))
		var targetTool string
		var argsJSON []byte

		switch subCmd {
		case "status":
			targetTool = "git_status"
			argsJSON = []byte("{}")
		case "diff":
			targetTool = "git_diff"
			argsJSON = []byte("{}")
		case "log":
			targetTool = "git_log"
			argsJSON = []byte("{}")
		default:
			targetTool = "run_terminal_command"
			fullCmd := strings.TrimSpace("git " + subCmd + " " + matches[2])
			argsJSON, _ = json.Marshal(map[string]string{"command": fullCmd})
		}

		msg.ToolCalls = []types.ToolCall{{
			ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
			Type:     "function",
			Function: types.ToolCallFunction{Name: targetTool, Arguments: string(argsJSON)},
		}}
		msg.Content = strings.TrimSpace(gitRe.ReplaceAllString(msg.Content, ""))
		return
	}

	cliRe := regexp.MustCompile(`(?s)<\|tool_call\|?>call:(go|make|npm|pnpm|yarn|docker|python|pytest|sh|bash)\b([^\{]*?)(?:\{\s*\})?(?:<\|tool_call\|?>)?`)
	if matches := cliRe.FindStringSubmatch(msg.Content); len(matches) >= 3 {
		cmd := strings.TrimSpace(matches[1] + " " + matches[2])
		argsJSON, _ := json.Marshal(map[string]string{"command": cmd})

		msg.ToolCalls = []types.ToolCall{{
			ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
			Type:     "function",
			Function: types.ToolCallFunction{Name: "run_terminal_command", Arguments: string(argsJSON)},
		}}
		msg.Content = strings.TrimSpace(cliRe.ReplaceAllString(msg.Content, ""))
		return
	}

	// Updated greedy regex capturing through internal function braces up to the trailing tag or final brace
	re := regexp.MustCompile(`(?s)<\|tool_call\|?>call:(?:gobot:)?([\w:-]+)\s*(\{.*)(?:<\|tool_call\|?>|$)`)
	matches := re.FindStringSubmatch(msg.Content)
	if len(matches) >= 3 {
		toolName := matches[1]
		rawJsonArgs := matches[2]

		// Strip trailing tool call marker if present
		if idx := strings.Index(rawJsonArgs, "<|tool_call|>"); idx != -1 {
			rawJsonArgs = rawJsonArgs[:idx]
		}

		// Locate last brace to preserve full payload bounded by external JSON JSON object braces
		rawJsonArgs = strings.TrimSpace(rawJsonArgs)
		if lastBrace := strings.LastIndex(rawJsonArgs, "}"); lastBrace != -1 {
			rawJsonArgs = rawJsonArgs[:lastBrace+1]
		}

		if idx := strings.Index(toolName, ":"); idx != -1 {
			toolName = toolName[idx+1:]
		}

		switch toolName {
		case "cat", "read", "view", "read_file":
			toolName = "read_local_file"
		case "grep", "rg":
			toolName = "search_grep"
		case "find", "ls", "locate", "list_files":
			toolName = "find_files"
		case "search", "google":
			toolName = "web_search"
		case "fetch", "open", "browse":
			toolName = "open_url"
		case "extract":
			toolName = "web_extract"
		case "execute_command", "shell_exec", "terminal", "bash", "sh", "exec":
			toolName = "run_terminal_command"
		case "write", "edit", "write_file", "save":
			toolName = "code_editor"
		}

		rawJsonArgs = strings.ReplaceAll(rawJsonArgs, `<|"|>`, `"`)
		if !strings.HasPrefix(rawJsonArgs, "{") {
			rawJsonArgs = "{" + rawJsonArgs + "}"
		}
		rawJsonArgs = RepairToolCallArguments(rawJsonArgs)

		msg.ToolCalls = []types.ToolCall{{
			ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
			Type:     "function",
			Function: types.ToolCallFunction{Name: toolName, Arguments: rawJsonArgs},
		}}
		msg.Content = strings.TrimSpace(re.ReplaceAllString(msg.Content, ""))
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
		// 1. Clean boundary punctuation
		cleanPath := strings.Trim(word, "`'\",:;()[]{}<>")

		// 2. Extract inner file path from parenthesized tokens (e.g. "method(BasePolicyPathUtil.java:453)" -> "BasePolicyPathUtil.java:453")
		if openParen := strings.LastIndex(cleanPath, "("); openParen != -1 {
			cleanPath = cleanPath[openParen+1:]
		}

		// 3. Strip trailing stack trace line numbers (e.g. "BasePolicyPathUtil.java:453" -> "BasePolicyPathUtil.java")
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
		// Direct directory check
		if info, err := os.Stat(cleanPath); err == nil && info.IsDir() {
			targetDir = cleanPath
		} else if strings.Contains(word, "/") || strings.Contains(word, "\\") {
			// Directory fallback ONLY if explicit slashes are present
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

				// Attempt MCP CodeGraph outline first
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

		seen[cleanPath] = true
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

		if targetFilePath != "" && !seen[targetFilePath] {
			targetFilePathSlash := filepath.ToSlash(targetFilePath)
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

// TrimOldToolResults replaces old tool outputs and hard-caps bloated legacy recent outputs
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
				// Safety net: Clamp bloated tool outputs from old resumed sessions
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

	// Increased timeout to 5 minutes to give local LLMs time to churn through massive 100k+ token prompts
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

	// Keep only the last 2 turns if we are critically full to guarantee clearance
	recent := (*lctx.Messages)[len(*lctx.Messages)-2:]
	*lctx.Messages = append([]types.Message{systemMsg}, recent...)

	// Emergency hard cap to guarantee it fits under the token limits
	for i := 1; i < len(*lctx.Messages); i++ {
		if len((*lctx.Messages)[i].Content) > 30000 {
			(*lctx.Messages)[i].Content = (*lctx.Messages)[i].Content[:30000] + "\n... [EMERGENCY TRUNCATION TO RECOVER CONTEXT]"
		}
	}
}

// promptProactiveHandoff offers the user a handoff document when context pressure is high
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

// EstimateMessageTokens delegates to types.EstimateMessageTokens to avoid import cycles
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

// CalculateDynamicMaxTokens delegates to types.CalculateDynamicMaxTokens to avoid import cycles
func CalculateDynamicMaxTokens(messages []types.Message, tools interface{}, maxContext int, desiredOutputTokens int) (int, error) {
	return types.CalculateDynamicMaxTokens(messages, tools, maxContext, desiredOutputTokens)
}

// ExtractLastUserPrompt returns the content of the latest non-system user message
func ExtractLastUserPrompt(messages []types.Message) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role == "user" && !strings.HasPrefix(messages[i].Content, "[SYSTEM") {
			return messages[i].Content
		}
	}
	return ""
}

// ShouldEscalateTier evaluates whether a single user prompt exceeds the fast probe token limit
func ShouldEscalateTier(currentTurnPrompt string, fastProbeThreshold int) bool {
	if fastProbeThreshold <= 0 {
		fastProbeThreshold = 1500 // default token threshold
	}
	turnTokens := types.EstimateMessageTokens([]types.Message{{Role: "user", Content: currentTurnPrompt}}, nil)
	return turnTokens > fastProbeThreshold
}

// GetModelContextLength inspects LM Studio endpoints to retrieve the context size for a given model ID
func GetModelContextLength(client *http.Client, baseURL string, targetModelID string) int {
	if client == nil {
		client = http.DefaultClient
	}
	if baseURL == "" {
		baseURL = GetBaseURL()
	}

	// 1. Query standard /v1/models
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

	// 2. Query LM Studio native /api/v1/models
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

	return 32768 // Fallback default context length
}

// SwitchModel updates model ID and synchronizes context limits in LoopContext and ContextManager
func SwitchModel(lctx *LoopContext, newModelID string) {
	*lctx.ModelID = newModelID
	ctxLen := GetModelContextLength(lctx.HTTPClient, GetBaseURL(), newModelID)
	lctx.MaxContextLength = ctxLen

	if lctx.CtxManager != nil {
		lctx.CtxManager.SetMaxTokens(ctxLen)
	}
}

// CleanModelResponseContent scrubs Gemma 4 / Qwen control tokens from assistant messages
func CleanModelResponseContent(content string) string {
	if content == "" {
		return ""
	}
	content = regexp.MustCompile(`(?s)<\|?channel\|?>?thought`).ReplaceAllString(content, "")
	content = regexp.MustCompile(`(?s)<\|?channel\|?>`).ReplaceAllString(content, "")
	content = regexp.MustCompile(`(?s)<think>.*?</think>`).ReplaceAllString(content, "")
	content = regexp.MustCompile(`(?m)^\s*thought\s*\n?`).ReplaceAllString(content, "")
	return strings.TrimSpace(content)
}

// FormatSessionResumePreview replays the recent conversation history as a clean transcript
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
			// Strip bulky auto-attached contexts and memory so the terminal isn't flooded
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

			// Show only the first line of the tool output to give context without spamming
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

// PrintSessionResumePreview writes the formatted transcript directly to stdout
func PrintSessionResumePreview(messages []types.Message, showLastN int) {
	if out := FormatSessionResumePreview(messages, showLastN); out != "" {
		fmt.Print(out)
	}
}
