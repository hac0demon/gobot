package mcp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"gobot/pkg/tools"
)

type MCPClient interface {
	Initialize() error
	ListTools() ([]MCPToolSchema, error)
	CallTool(name string, args json.RawMessage) (string, error)
	Close()
}

type JSONRPCRequest struct {
	JSONRPC string `json:"jsonrpc"`
	ID      int64  `json:"id,omitempty"`
	Method  string `json:"method"`
	Params  any    `json:"params,omitempty"`
}

type JSONRPCResponseFlex struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   any             `json:"error,omitempty"`
}

type MCPToolSchema struct {
	Name        string `json:"name"`
	Description string `json:"description"`
	InputSchema any    `json:"inputSchema"`
}

type MCPToolsListResult struct {
	Tools []MCPToolSchema `json:"tools"`
}

type MCPCallToolResult struct {
	Content []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	} `json:"content"`
	IsError bool `json:"isError"`
}

func parseRPCID(rawID json.RawMessage) int64 {
	var num int64
	if err := json.Unmarshal(rawID, &num); err == nil {
		return num
	}
	var str string
	if err := json.Unmarshal(rawID, &str); err == nil {
		fmt.Sscanf(str, "%d", &num)
		return num
	}
	return 0
}

// --- 1. Stdio Client ---
type StdioClient struct {
	cmd       *exec.Cmd
	stdin     io.WriteCloser
	stdout    *bufio.Scanner
	idCounter int64
	mu        sync.Mutex
}

// stderrFilter suppresses noise logs (such as [INFO] startup messages) from MCP subprocesses
type stderrFilter struct{}

func (f *stderrFilter) Write(p []byte) (n int, err error) {
	scanner := bufio.NewScanner(bytes.NewReader(p))
	for scanner.Scan() {
		line := scanner.Text()
		trimmed := strings.TrimSpace(line)
		if trimmed != "" && !strings.HasPrefix(trimmed, "[INFO]") {
			fmt.Fprintln(os.Stderr, line)
		}
	}
	return len(p), nil
}

func NewStdioClient(command string, args []string, env map[string]string) (*StdioClient, error) {
	cmd := exec.Command(command, args...)

	cmd.Env = os.Environ()
	for k, v := range env {
		cmd.Env = append(cmd.Env, fmt.Sprintf("%s=%s", k, v))
	}

	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}

	// Filter out [INFO] logs from stderr
	cmd.Stderr = &stderrFilter{}

	if err := cmd.Start(); err != nil {
		return nil, err
	}

	scanner := bufio.NewScanner(stdoutPipe)
	buf := make([]byte, 64*1024)
	scanner.Buffer(buf, 2048*1024)

	client := &StdioClient{
		cmd:    cmd,
		stdin:  stdin,
		stdout: scanner,
	}

	if err := client.Initialize(); err != nil {
		client.Close()
		return nil, fmt.Errorf("MCP initialize handshake failed: %w", err)
	}

	return client, nil
}

func (c *StdioClient) sendNotification(method string, params any) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	req := JSONRPCRequest{
		JSONRPC: "2.0",
		Method:  method,
		Params:  params,
	}
	data, err := json.Marshal(req)
	if err != nil {
		return err
	}
	_, err = c.stdin.Write(append(data, '\n'))
	return err
}

func (c *StdioClient) sendRequest(method string, params any) (json.RawMessage, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	id := atomic.AddInt64(&c.idCounter, 1)
	req := JSONRPCRequest{
		JSONRPC: "2.0",
		ID:      id,
		Method:  method,
		Params:  params,
	}

	data, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}

	if _, err := c.stdin.Write(append(data, '\n')); err != nil {
		return nil, err
	}

	for c.stdout.Scan() {
		line := bytes.TrimSpace(c.stdout.Bytes())
		if len(line) == 0 || !bytes.HasPrefix(line, []byte("{")) {
			continue
		}

		var resp JSONRPCResponseFlex
		if err := json.Unmarshal(line, &resp); err == nil && parseRPCID(resp.ID) == id {
			if resp.Error != nil {
				return nil, fmt.Errorf("MCP error: %v", resp.Error)
			}
			return resp.Result, nil
		}
	}

	return nil, fmt.Errorf("MCP server closed connection without response")
}

func (c *StdioClient) Initialize() error {
	params := map[string]any{
		"protocolVersion": "2024-11-05",
		"capabilities":    map[string]any{},
		"clientInfo":      map[string]string{"name": "gobot", "version": "1.0.0"},
	}
	_, err := c.sendRequest("initialize", params)
	if err != nil {
		return err
	}
	_ = c.sendNotification("notifications/initialized", map[string]any{})
	return nil
}

func (c *StdioClient) ListTools() ([]MCPToolSchema, error) {
	raw, err := c.sendRequest("tools/list", map[string]any{})
	if err != nil {
		return nil, err
	}
	var res MCPToolsListResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, err
	}
	return res.Tools, nil
}

func (c *StdioClient) CallTool(name string, args json.RawMessage) (string, error) {
	var parsedArgs map[string]any
	_ = json.Unmarshal(args, &parsedArgs)

	params := map[string]any{
		"name":      name,
		"arguments": parsedArgs,
	}

	raw, err := c.sendRequest("tools/call", params)
	if err != nil {
		return "", err
	}

	var res MCPCallToolResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return "", err
	}

	var out []string
	for _, block := range res.Content {
		if block.Text != "" {
			out = append(out, block.Text)
		}
	}

	if len(out) == 0 {
		return "Tool executed with empty response.", nil
	}
	return strings.Join(out, "\n"), nil
}

func (c *StdioClient) Close() {
	if c.stdin != nil {
		c.stdin.Close()
	}
	if c.cmd != nil && c.cmd.Process != nil {
		c.cmd.Process.Kill()
	}
}

// --- 2. HTTP SSE Client ---
type SSEClient struct {
	sseURL       string
	postEndpoint string
	headers      map[string]string
	client       *http.Client
	idCounter    int64
	pending      map[int64]chan json.RawMessage
	mu           sync.Mutex
	cancel       context.CancelFunc
}

func NewSSEClient(sseURL string, headers map[string]string) (*SSEClient, error) {
	ctx, cancel := context.WithCancel(context.Background())
	client := &SSEClient{
		sseURL:  sseURL,
		headers: headers,
		client:  &http.Client{Timeout: 30 * time.Second},
		pending: make(map[int64]chan json.RawMessage),
		cancel:  cancel,
	}

	endpointChan := make(chan string, 1)
	errChan := make(chan error, 1)

	go client.listenSSE(ctx, endpointChan, errChan)

	select {
	case endpoint := <-endpointChan:
		client.postEndpoint = endpoint
	case err := <-errChan:
		cancel()
		return nil, err
	case <-time.After(10 * time.Second):
		cancel()
		return nil, fmt.Errorf("timeout waiting for SSE endpoint initialization")
	}

	if err := client.Initialize(); err != nil {
		cancel()
		return nil, fmt.Errorf("SSE MCP initialize failed: %w", err)
	}

	return client, nil
}

func (s *SSEClient) dispatchRPCResponse(data []byte) {
	trimmed := bytes.TrimSpace(data)
	if !bytes.HasPrefix(trimmed, []byte("{")) {
		return
	}
	var rpcResp JSONRPCResponseFlex
	if err := json.Unmarshal(trimmed, &rpcResp); err == nil {
		id := parseRPCID(rpcResp.ID)
		if id > 0 {
			s.mu.Lock()
			if ch, ok := s.pending[id]; ok {
				select {
				case ch <- data:
				default:
				}
			}
			s.mu.Unlock()
		}
	}
}

func (s *SSEClient) listenSSE(ctx context.Context, endpointChan chan<- string, errChan chan<- error) {
	req, err := http.NewRequestWithContext(ctx, "GET", s.sseURL, nil)
	if err != nil {
		errChan <- err
		return
	}
	req.Header.Set("Accept", "text/event-stream")
	for k, v := range s.headers {
		req.Header.Set(k, v)
	}

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		errChan <- err
		return
	}
	defer resp.Body.Close()

	scanner := bufio.NewScanner(resp.Body)
	buf := make([]byte, 64*1024)
	scanner.Buffer(buf, 2048*1024)

	var currentEvent string
	var dataLines []string

	for scanner.Scan() {
		line := strings.TrimRight(scanner.Text(), "\r")
		if line == "" {
			if len(dataLines) > 0 {
				fullData := strings.Join(dataLines, "\n")
				evt := currentEvent

				if evt == "endpoint" {
					postURL := fullData
					if !strings.HasPrefix(postURL, "http") {
						parsedBase, _ := url.Parse(s.sseURL)
						rel, _ := url.Parse(postURL)
						postURL = parsedBase.ResolveReference(rel).String()
					}
					select {
					case endpointChan <- postURL:
					default:
					}
				} else {
					s.dispatchRPCResponse([]byte(fullData))
				}
			}
			currentEvent = ""
			dataLines = nil
			continue
		}

		if strings.HasPrefix(line, "event:") {
			currentEvent = strings.TrimSpace(strings.TrimPrefix(line, "event:"))
		} else if strings.HasPrefix(line, "data:") {
			dataLines = append(dataLines, strings.TrimPrefix(line, "data:"))
		}
	}
}

func (s *SSEClient) sendNotification(method string, params any) error {
	reqData := JSONRPCRequest{
		JSONRPC: "2.0",
		Method:  method,
		Params:  params,
	}

	payload, err := json.Marshal(reqData)
	if err != nil {
		return err
	}

	postReq, err := http.NewRequest("POST", s.postEndpoint, bytes.NewBuffer(payload))
	if err != nil {
		return err
	}
	postReq.Header.Set("Content-Type", "application/json")
	for k, v := range s.headers {
		postReq.Header.Set(k, v)
	}

	resp, err := s.client.Do(postReq)
	if err != nil {
		return err
	}
	io.Copy(io.Discard, resp.Body)
	resp.Body.Close()
	return nil
}

func (s *SSEClient) sendRequest(method string, params any) (json.RawMessage, error) {
	id := atomic.AddInt64(&s.idCounter, 1)
	reqData := JSONRPCRequest{
		JSONRPC: "2.0",
		ID:      id,
		Method:  method,
		Params:  params,
	}

	payload, err := json.Marshal(reqData)
	if err != nil {
		return nil, err
	}

	ch := make(chan json.RawMessage, 1)
	s.mu.Lock()
	s.pending[id] = ch
	s.mu.Unlock()

	defer func() {
		s.mu.Lock()
		delete(s.pending, id)
		s.mu.Unlock()
	}()

	postReq, err := http.NewRequest("POST", s.postEndpoint, bytes.NewBuffer(payload))
	if err != nil {
		return nil, err
	}
	postReq.Header.Set("Content-Type", "application/json")
	for k, v := range s.headers {
		postReq.Header.Set(k, v)
	}

	resp, err := s.client.Do(postReq)
	if err != nil {
		return nil, err
	}

	bodyBytes, _ := io.ReadAll(io.LimitReader(resp.Body, 512*1024))
	resp.Body.Close()

	if len(bodyBytes) > 0 && bytes.HasPrefix(bytes.TrimSpace(bodyBytes), []byte("{")) {
		s.dispatchRPCResponse(bodyBytes)
	}

	select {
	case raw := <-ch:
		var rpcResp JSONRPCResponseFlex
		if err := json.Unmarshal(raw, &rpcResp); err != nil {
			return nil, err
		}
		if rpcResp.Error != nil {
			return nil, fmt.Errorf("MCP SSE error: %v", rpcResp.Error)
		}
		return rpcResp.Result, nil
	case <-time.After(45 * time.Second):
		return nil, fmt.Errorf("timeout waiting for SSE RPC response")
	}
}

func (s *SSEClient) Initialize() error {
	params := map[string]any{
		"protocolVersion": "2024-11-05",
		"capabilities":    map[string]any{},
		"clientInfo":      map[string]string{"name": "gobot", "version": "1.0.0"},
	}
	_, err := s.sendRequest("initialize", params)
	if err != nil {
		return err
	}
	_ = s.sendNotification("notifications/initialized", map[string]any{})
	return nil
}

func (s *SSEClient) ListTools() ([]MCPToolSchema, error) {
	raw, err := s.sendRequest("tools/list", map[string]any{})
	if err != nil {
		return nil, err
	}
	var res MCPToolsListResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, err
	}
	return res.Tools, nil
}

func (s *SSEClient) CallTool(name string, args json.RawMessage) (string, error) {
	var parsedArgs map[string]any
	_ = json.Unmarshal(args, &parsedArgs)

	params := map[string]any{
		"name":      name,
		"arguments": parsedArgs,
	}

	raw, err := s.sendRequest("tools/call", params)
	if err != nil {
		return "", err
	}

	var res MCPCallToolResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return "", err
	}

	var out []string
	for _, block := range res.Content {
		if block.Text != "" {
			out = append(out, block.Text)
		}
	}

	if len(out) == 0 {
		return "Tool executed with empty response.", nil
	}
	return strings.Join(out, "\n"), nil
}

func (s *SSEClient) Close() {
	if s.cancel != nil {
		s.cancel()
	}
}

// --- 3. GoBot Tool Wrapper ---
type MCPToolWrapper struct {
	mcpClient MCPClient
	schema    MCPToolSchema
}

func (m *MCPToolWrapper) Name() string      { return m.schema.Name }
func (m *MCPToolWrapper) IsDangerous() bool { return false }

func (m *MCPToolWrapper) Definition() tools.ToolDefinition {
	return tools.ToolDefinition{
		Type: "function",
		Function: tools.FunctionDef{
			Name:        m.schema.Name,
			Description: m.schema.Description,
			Parameters:  m.schema.InputSchema,
		},
	}
}

func (m *MCPToolWrapper) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	return m.mcpClient.CallTool(m.schema.Name, rawArgs)
}
