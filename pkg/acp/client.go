package acp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Command describes an ACP adapter executable. Path and Args are deliberately
// separate so callers can configure an adapter without passing a shell string.
type Command struct {
	Path string
	Args []string
	Env  []string
}

type MCPServerEnv struct {
	Name  string `json:"name"`
	Value string `json:"value"`
}

// MCPServerConfig is the stdio MCP server configuration sent to an ACP agent
// as part of session/new. The ACP agent remains responsible for launching it.
type MCPServerConfig struct {
	Name    string         `json:"name"`
	Command string         `json:"command"`
	Args    []string       `json:"args,omitempty"`
	Env     []MCPServerEnv `json:"env,omitempty"`
}

type SessionUpdate struct {
	SessionID string          `json:"sessionId"`
	Kind      string          `json:"sessionUpdate"`
	Text      string          `json:"text,omitempty"`
	Raw       json.RawMessage `json:"-"`
}

type PermissionRequest struct {
	SessionID string          `json:"sessionId"`
	ToolCall  json.RawMessage `json:"toolCall,omitempty"`
	Options   json.RawMessage `json:"options,omitempty"`
	Raw       json.RawMessage `json:"-"`
}

// PermissionResult is intentionally explicit. An empty or unknown outcome is
// never treated as approval by this client.
type PermissionResult struct {
	Outcome  string `json:"outcome"`
	OptionID string `json:"optionId,omitempty"`
}

type ClientOptions struct {
	OnUpdate            func(SessionUpdate)
	OnPermissionRequest func(context.Context, PermissionRequest) (PermissionResult, error)
	Stderr              io.Writer
}

type InitializeParams struct {
	ProtocolVersion int            `json:"protocolVersion"`
	ClientInfo      map[string]any `json:"clientInfo,omitempty"`
}

type SessionParams struct {
	CWD        string            `json:"cwd"`
	MCPServers []MCPServerConfig `json:"mcpServers"`
}

type Session struct {
	SessionID string `json:"sessionId"`
}

type PromptText struct {
	Type string `json:"type"`
	Text string `json:"text"`
}

type PromptParams struct {
	SessionID string       `json:"sessionId"`
	Prompt    []PromptText `json:"prompt"`
}

type PromptResult struct {
	StopReason string `json:"stopReason"`
}

type rpcError struct {
	Code    int    `json:"code"`
	Message string `json:"message"`
}

type rpcMessage struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      json.RawMessage `json:"id,omitempty"`
	Method  string          `json:"method,omitempty"`
	Params  json.RawMessage `json:"params,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *rpcError       `json:"error,omitempty"`
}

type pendingCall struct {
	ch chan rpcMessage
}

type Client struct {
	cmd       *exec.Cmd
	stdin     io.WriteCloser
	stdout    *bufio.Reader
	seq       int64
	writeMu   sync.Mutex
	pendingMu sync.Mutex
	pending   map[string]pendingCall
	closeOnce sync.Once
	abortOnce sync.Once
	stateMu   sync.Mutex
	terminal  error
	done      chan struct{}
	options   ClientOptions
	ctx       context.Context
	cancel    context.CancelFunc
}

// NewClient preserves the original convenience API for a single executable.
func NewClient(binaryPath string) (*Client, error) {
	return NewCommandClient(Command{Path: binaryPath}, ClientOptions{})
}

func NewCommandClient(command Command, options ClientOptions) (*Client, error) {
	if strings.TrimSpace(command.Path) == "" {
		return nil, errors.New("ACP adapter command path is required")
	}
	cmd := exec.Command(command.Path, command.Args...)
	if command.Env != nil {
		cmd.Env = append(os.Environ(), command.Env...)
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, fmt.Errorf("create ACP adapter stdin: %w", err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, fmt.Errorf("create ACP adapter stdout: %w", err)
	}
	if options.Stderr != nil {
		cmd.Stderr = options.Stderr
	} else {
		cmd.Stderr = os.Stderr
	}
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("failed to start ACP adapter '%s': %w", command.Path, err)
	}
	clientCtx, cancel := context.WithCancel(context.Background())
	c := &Client{
		cmd: cmd, stdin: stdin, stdout: bufio.NewReader(stdout),
		pending: make(map[string]pendingCall), done: make(chan struct{}), options: options,
		ctx: clientCtx, cancel: cancel,
	}
	go c.listen()
	return c, nil
}

func (c *Client) listen() {
	for {
		line, err := c.stdout.ReadBytes('\n')
		if err != nil {
			if len(line) > 0 {
				c.handleMessage(line)
			}
			if !errors.Is(err, io.EOF) {
				c.setTerminal(fmt.Errorf("read ACP adapter output: %w", err))
				_ = c.cmd.Wait()
			} else if waitErr := c.cmd.Wait(); waitErr != nil {
				c.setTerminal(fmt.Errorf("ACP adapter exited: %w", waitErr))
			} else {
				c.setTerminal(io.EOF)
			}
			return
		}
		c.handleMessage(line)
	}
}

func (c *Client) handleMessage(line []byte) {
	var msg rpcMessage
	if err := json.Unmarshal(line, &msg); err != nil {
		c.setTerminal(fmt.Errorf("decode ACP JSON-RPC message: %w", err))
		return
	}
	if len(msg.ID) > 0 && msg.Method != "" {
		go c.handleServerRequest(msg)
		return
	}
	if msg.Method != "" {
		if msg.Method == "session/update" {
			c.handleSessionUpdate(msg.Params)
		}
		return
	}
	if len(msg.ID) == 0 {
		return
	}
	key := string(msg.ID)
	c.pendingMu.Lock()
	pending, ok := c.pending[key]
	if ok {
		delete(c.pending, key)
	}
	c.pendingMu.Unlock()
	if ok {
		pending.ch <- msg
	}
}

func (c *Client) handleSessionUpdate(raw json.RawMessage) {
	var params struct {
		SessionID string `json:"sessionId"`
		Update    struct {
			Kind    string `json:"sessionUpdate"`
			Content *struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content,omitempty"`
			Text string `json:"text,omitempty"`
		} `json:"update"`
	}
	if json.Unmarshal(raw, &params) != nil {
		return
	}
	update := SessionUpdate{SessionID: params.SessionID, Kind: params.Update.Kind, Raw: append(json.RawMessage(nil), raw...)}
	if params.Update.Content != nil && params.Update.Content.Type == "text" {
		update.Text = params.Update.Content.Text
	} else {
		update.Text = params.Update.Text
	}
	if c.options.OnUpdate != nil {
		c.options.OnUpdate(update)
	}
}

func (c *Client) handleServerRequest(msg rpcMessage) {
	var result any
	var callErr *rpcError
	if msg.Method == "session/request_permission" {
		var request PermissionRequest
		request.Raw = append(json.RawMessage(nil), msg.Params...)
		var fields map[string]json.RawMessage
		_ = json.Unmarshal(msg.Params, &fields)
		request.SessionID = rawString(fields["sessionId"])
		request.ToolCall = append(json.RawMessage(nil), fields["toolCall"]...)
		request.Options = append(json.RawMessage(nil), fields["options"]...)
		if c.options.OnPermissionRequest == nil {
			result = PermissionResult{Outcome: "cancelled"}
		} else {
			permission, err := c.options.OnPermissionRequest(c.ctx, request)
			if err != nil {
				callErr = &rpcError{Code: -32000, Message: "permission request denied: " + err.Error()}
			} else if permission.Outcome != "selected" && permission.Outcome != "cancelled" {
				callErr = &rpcError{Code: -32000, Message: "permission handler returned an invalid outcome"}
			} else if permission.Outcome == "selected" && strings.TrimSpace(permission.OptionID) == "" {
				callErr = &rpcError{Code: -32000, Message: "permission handler selected no option"}
			} else {
				result = permission
			}
		}
	} else {
		callErr = &rpcError{Code: -32601, Message: "method not found"}
	}
	response := map[string]any{"jsonrpc": "2.0", "id": json.RawMessage(msg.ID)}
	if callErr != nil {
		response["error"] = callErr
	} else {
		response["result"] = result
	}
	_ = c.writeMessage(response)
}

func rawString(raw json.RawMessage) string {
	var value string
	_ = json.Unmarshal(raw, &value)
	return value
}

func (c *Client) setTerminal(err error) {
	c.stateMu.Lock()
	if c.terminal != nil {
		c.stateMu.Unlock()
		return
	}
	c.terminal = err
	c.cancel()
	close(c.done)
	c.stateMu.Unlock()
	c.pendingMu.Lock()
	pending := c.pending
	c.pending = make(map[string]pendingCall)
	c.pendingMu.Unlock()
	for _, call := range pending {
		call.ch <- rpcMessage{Error: &rpcError{Code: -32099, Message: err.Error()}}
	}
}

func (c *Client) terminalError() error {
	c.stateMu.Lock()
	defer c.stateMu.Unlock()
	if c.terminal == nil || errors.Is(c.terminal, io.EOF) {
		return io.EOF
	}
	return c.terminal
}

func (c *Client) writeMessage(message any) error {
	return c.writeMessageContext(context.Background(), message)
}

func (c *Client) writeMessageContext(ctx context.Context, message any) error {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	data, err := json.Marshal(message)
	if err != nil {
		return fmt.Errorf("encode ACP JSON-RPC message: %w", err)
	}
	done := make(chan error, 1)
	go func() {
		c.writeMu.Lock()
		defer c.writeMu.Unlock()
		_, writeErr := c.stdin.Write(append(data, '\n'))
		if writeErr != nil {
			writeErr = fmt.Errorf("write ACP JSON-RPC message: %w", writeErr)
		}
		done <- writeErr
	}()
	select {
	case err := <-done:
		return err
	case <-ctx.Done():
		select {
		case err := <-done:
			return err
		default:
			// Cancellation must release both a blocked pipe write and writers
			// queued behind it. Killing the adapter lets the listener reap it.
			c.abortAdapter()
			<-done
			return ctx.Err()
		}
	case <-c.done:
		return <-done
	}
}

func (c *Client) Call(method string, params any) (json.RawMessage, error) {
	return c.CallContext(context.Background(), method, params)
}

func (c *Client) CallContext(ctx context.Context, method string, params any) (json.RawMessage, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	id := atomic.AddInt64(&c.seq, 1)
	idRaw, _ := json.Marshal(id)
	key := string(idRaw)
	ch := make(chan rpcMessage, 1)
	c.pendingMu.Lock()
	select {
	case <-c.done:
		c.pendingMu.Unlock()
		return nil, c.terminalError()
	default:
	}
	c.pending[key] = pendingCall{ch: ch}
	c.pendingMu.Unlock()
	if err := c.writeMessageContext(ctx, map[string]any{"jsonrpc": "2.0", "id": id, "method": method, "params": params}); err != nil {
		c.pendingMu.Lock()
		delete(c.pending, key)
		c.pendingMu.Unlock()
		return nil, err
	}
	select {
	case response := <-ch:
		if response.Error != nil {
			return nil, fmt.Errorf("ACP error [%d]: %s", response.Error.Code, response.Error.Message)
		}
		return response.Result, nil
	case <-ctx.Done():
		c.pendingMu.Lock()
		delete(c.pending, key)
		c.pendingMu.Unlock()
		if method == "session/prompt" {
			var paramsMap map[string]any
			if data, err := json.Marshal(params); err == nil && json.Unmarshal(data, &paramsMap) == nil {
				if sessionID, ok := paramsMap["sessionId"].(string); ok && sessionID != "" {
					cancelCtx, cancel := context.WithTimeout(context.Background(), 250*time.Millisecond)
					cancelErr := c.writeMessageContext(cancelCtx, map[string]any{
						"jsonrpc": "2.0", "method": "session/cancel", "params": map[string]string{"sessionId": sessionID},
					})
					cancel()
					if cancelErr != nil {
						c.abortAdapter()
					}
				}
			}
		}
		return nil, ctx.Err()
	case <-c.done:
		c.pendingMu.Lock()
		delete(c.pending, key)
		c.pendingMu.Unlock()
		return nil, c.terminalError()
	}
}

// abortAdapter terminates an adapter whose stdin write cannot make progress.
// It does not call cmd.Wait; listen owns reaping and terminal-state delivery.
func (c *Client) abortAdapter() {
	if c == nil {
		return
	}
	c.abortOnce.Do(func() {
		if c.cmd.Process != nil {
			_ = c.cmd.Process.Kill()
		}
		_ = c.stdin.Close()
	})
}

func (c *Client) Notify(method string, params any) error {
	return c.writeMessage(map[string]any{"jsonrpc": "2.0", "method": method, "params": params})
}

func (c *Client) Initialize(ctx context.Context) error {
	var result json.RawMessage
	var err error
	result, err = c.CallContext(ctx, "initialize", InitializeParams{
		ProtocolVersion: 1,
		ClientInfo:      map[string]any{"name": "GoBot", "version": "1.0"},
	})
	if err != nil {
		return fmt.Errorf("ACP initialize failed: %w", err)
	}
	if len(result) == 0 || string(result) == "null" {
		return errors.New("ACP initialize returned an empty result")
	}
	if err := c.Notify("initialized", map[string]any{}); err != nil {
		return fmt.Errorf("ACP initialized notification failed: %w", err)
	}
	return nil
}

func (c *Client) NewSession(ctx context.Context, cwd string, servers []MCPServerConfig) (Session, error) {
	if servers == nil {
		servers = []MCPServerConfig{}
	}
	result, err := c.CallContext(ctx, "session/new", SessionParams{CWD: cwd, MCPServers: servers})
	if err != nil {
		return Session{}, fmt.Errorf("ACP session/new failed: %w", err)
	}
	var session Session
	if err := json.Unmarshal(result, &session); err != nil || strings.TrimSpace(session.SessionID) == "" {
		if err == nil {
			err = errors.New("response has no sessionId")
		}
		return Session{}, fmt.Errorf("invalid ACP session/new result: %w", err)
	}
	return session, nil
}

func (c *Client) Prompt(ctx context.Context, sessionID, prompt string) (PromptResult, error) {
	if strings.TrimSpace(sessionID) == "" {
		return PromptResult{}, errors.New("ACP sessionId is required")
	}
	result, err := c.CallContext(ctx, "session/prompt", PromptParams{
		SessionID: sessionID,
		Prompt:    []PromptText{{Type: "text", Text: prompt}},
	})
	if err != nil {
		return PromptResult{}, err
	}
	var promptResult PromptResult
	if err := json.Unmarshal(result, &promptResult); err != nil || promptResult.StopReason == "" {
		if err == nil {
			err = errors.New("response has no stopReason")
		}
		return PromptResult{}, fmt.Errorf("invalid ACP session/prompt result: %w", err)
	}
	return promptResult, nil
}

func (c *Client) Close() {
	if c == nil {
		return
	}
	c.closeOnce.Do(func() {
		_ = c.stdin.Close()
		select {
		case <-c.done:
		case <-time.After(250 * time.Millisecond):
			if c.cmd.Process != nil {
				_ = c.cmd.Process.Kill()
			}
			<-c.done
		}
	})
}

// DelegateTask performs an ACP initialize/session/prompt turn for compatibility
// with existing handoff callers.
func DelegateTask(ctx context.Context, binaryPath string, prompt string) error {
	return DelegateTaskWithCommand(ctx, Command{Path: binaryPath}, prompt, nil, ClientOptions{})
}

func DelegateTaskWithCommand(ctx context.Context, command Command, prompt string, servers []MCPServerConfig, options ClientOptions) error {
	if ctx == nil {
		ctx = context.Background()
	}
	client, err := NewCommandClient(command, options)
	if err != nil {
		return err
	}
	defer client.Close()
	if err := client.Initialize(ctx); err != nil {
		return err
	}
	cwd, err := os.Getwd()
	if err != nil {
		return fmt.Errorf("get ACP working directory: %w", err)
	}
	session, err := client.NewSession(ctx, cwd, servers)
	if err != nil {
		return err
	}
	_, err = client.Prompt(ctx, session.SessionID, prompt)
	return err
}
