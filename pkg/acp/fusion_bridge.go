package acp

import (
	"bufio"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	FusionBridgeSocketEnv = "GOBOT_ACP_MCP_SOCKET"
	FusionBridgeTokenEnv  = "GOBOT_ACP_MCP_TOKEN"
	maxBridgeMessageBytes = 1 << 20
	maxBridgeResultBytes  = 64 << 10
)

// FusionDelegateFunc is called in the Gobot parent process. The MCP subprocess
// cannot access FusionRuntime or any other in-memory parent state directly.
type FusionDelegateFunc func(context.Context, string) (string, error)

// FusionBridge hosts a narrow MCP endpoint for the lifetime of one ACP turn.
// It is intentionally not an HTTP or externally reachable service.
type FusionBridge struct {
	ctx            context.Context
	cancel         context.CancelFunc
	listener       *net.UnixListener
	dir            string
	socketPath     string
	token          string
	delegate       FusionDelegateFunc
	delegateSerial chan struct{}
	acceptDone     chan struct{}
	connWG         sync.WaitGroup
	closeOnce      sync.Once
}

func NewFusionBridge(ctx context.Context, delegate FusionDelegateFunc) (*FusionBridge, error) {
	if delegate == nil {
		return nil, errors.New("Fusion bridge delegate callback is required")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	dir, err := os.MkdirTemp("", "gobot-acp-")
	if err != nil {
		return nil, fmt.Errorf("create ACP bridge directory: %w", err)
	}
	if err := os.Chmod(dir, 0700); err != nil {
		_ = os.RemoveAll(dir)
		return nil, fmt.Errorf("secure ACP bridge directory: %w", err)
	}
	var secret [32]byte
	if _, err := rand.Read(secret[:]); err != nil {
		_ = os.RemoveAll(dir)
		return nil, fmt.Errorf("create ACP bridge authentication token: %w", err)
	}
	socketPath := filepath.Join(dir, "bridge.sock")
	address := &net.UnixAddr{Name: socketPath, Net: "unix"}
	listener, err := net.ListenUnix("unix", address)
	if err != nil {
		_ = os.RemoveAll(dir)
		return nil, fmt.Errorf("listen on ACP bridge socket: %w", err)
	}
	if err := os.Chmod(socketPath, 0600); err != nil {
		_ = listener.Close()
		_ = os.RemoveAll(dir)
		return nil, fmt.Errorf("secure ACP bridge socket: %w", err)
	}
	bridgeCtx, cancel := context.WithCancel(ctx)
	b := &FusionBridge{
		ctx: bridgeCtx, cancel: cancel, listener: listener, dir: dir,
		socketPath: socketPath, token: hex.EncodeToString(secret[:]),
		delegate: delegate, delegateSerial: make(chan struct{}, 1), acceptDone: make(chan struct{}),
	}
	go b.accept()
	go func() {
		<-bridgeCtx.Done()
		_ = b.Close()
	}()
	return b, nil
}

// MCPServerConfig returns the ACP session/new config for a hidden Gobot
// subcommand. command and args are argv elements; they are never shell parsed.
func (b *FusionBridge) MCPServerConfig(name, command string, args []string) MCPServerConfig {
	return MCPServerConfig{
		Name: name, Command: command, Args: append([]string(nil), args...),
		Env: []MCPServerEnv{
			{Name: FusionBridgeSocketEnv, Value: b.socketPath},
			{Name: FusionBridgeTokenEnv, Value: b.token},
		},
	}
}

func (b *FusionBridge) accept() {
	defer close(b.acceptDone)
	for {
		conn, err := b.listener.AcceptUnix()
		if err != nil {
			return
		}
		b.connWG.Add(1)
		go func() {
			defer b.connWG.Done()
			b.serveConn(conn)
		}()
	}
}

func (b *FusionBridge) serveConn(conn *net.UnixConn) {
	defer conn.Close()
	ctx, cancel := context.WithCancel(b.ctx)
	defer cancel()
	go func() {
		<-ctx.Done()
		_ = conn.Close()
	}()
	scanner := bufio.NewScanner(conn)
	scanner.Buffer(make([]byte, 4096), maxBridgeMessageBytes)
	if !scanner.Scan() {
		return
	}
	var auth struct {
		Token string `json:"token"`
	}
	if json.Unmarshal(scanner.Bytes(), &auth) != nil || subtle.ConstantTimeCompare([]byte(auth.Token), []byte(b.token)) != 1 {
		_, _ = io.WriteString(conn, "{\"ok\":false}\n")
		return
	}
	if _, err := io.WriteString(conn, "{\"ok\":true}\n"); err != nil {
		return
	}
	var writeMu sync.Mutex
	write := func(v any) error {
		data, err := json.Marshal(v)
		if err != nil {
			return err
		}
		if len(data) > maxBridgeMessageBytes {
			return errors.New("ACP bridge response exceeds size limit")
		}
		writeMu.Lock()
		defer writeMu.Unlock()
		_, err = conn.Write(append(data, '\n'))
		return err
	}
	var callsMu sync.Mutex
	calls := make(map[string]context.CancelFunc)
	var callsWG sync.WaitGroup
	cancelCalls := func() {
		callsMu.Lock()
		for _, cancelCall := range calls {
			cancelCall()
		}
		callsMu.Unlock()
	}
	defer func() {
		cancelCalls()
		callsWG.Wait()
	}()
	for scanner.Scan() {
		line := append([]byte(nil), scanner.Bytes()...)
		var req rpcMessage
		if err := json.Unmarshal(line, &req); err != nil {
			return
		}
		if req.Method == "notifications/cancelled" {
			var params struct {
				RequestID json.RawMessage `json:"requestId"`
			}
			_ = json.Unmarshal(req.Params, &params)
			callsMu.Lock()
			if cancelCall := calls[string(params.RequestID)]; cancelCall != nil {
				cancelCall()
			}
			callsMu.Unlock()
			continue
		}
		if len(req.ID) == 0 {
			continue
		}
		callCtx, cancelCall := context.WithCancel(ctx)
		key := string(req.ID)
		callsMu.Lock()
		calls[key] = cancelCall
		callsMu.Unlock()
		callsWG.Add(1)
		go func(req rpcMessage, key string, callCtx context.Context, cancelCall context.CancelFunc) {
			defer callsWG.Done()
			defer cancelCall()
			defer func() {
				callsMu.Lock()
				delete(calls, key)
				callsMu.Unlock()
			}()
			response, err := b.handleMCPRequest(callCtx, req)
			if err != nil {
				_ = write(map[string]any{"jsonrpc": "2.0", "id": json.RawMessage(req.ID), "error": map[string]any{"code": -32602, "message": err.Error()}})
				return
			}
			_ = write(map[string]any{"jsonrpc": "2.0", "id": json.RawMessage(req.ID), "result": response})
		}(req, key, callCtx, cancelCall)
	}
}

func (b *FusionBridge) handleMCPRequest(ctx context.Context, req rpcMessage) (any, error) {
	switch req.Method {
	case "initialize":
		return map[string]any{
			"protocolVersion": "2024-11-05",
			"capabilities":    map[string]any{"tools": map[string]any{}},
			"serverInfo":      map[string]string{"name": "gobot-fusion", "version": "1.0"},
		}, nil
	case "tools/list":
		return map[string]any{"tools": []any{map[string]any{
			"name":        "fusion_delegate",
			"description": "Delegate one bounded, isolated subtask to a local Gobot worker.",
			"inputSchema": map[string]any{
				"type": "object", "properties": map[string]any{
					"task": map[string]any{"type": "string", "minLength": 1, "maxLength": 32768},
				}, "required": []string{"task"}, "additionalProperties": false,
			},
		}}}, nil
	case "tools/call":
		var params struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, fmt.Errorf("invalid tools/call params: %w", err)
		}
		if params.Name != "fusion_delegate" {
			return nil, fmt.Errorf("tool %q is not available", params.Name)
		}
		var args struct {
			Task string `json:"task"`
		}
		if err := json.Unmarshal(params.Arguments, &args); err != nil {
			return nil, fmt.Errorf("invalid fusion_delegate arguments: %w", err)
		}
		args.Task = strings.TrimSpace(args.Task)
		if args.Task == "" || len(args.Task) > 32<<10 {
			return nil, errors.New("fusion task must contain 1 to 32768 bytes")
		}
		select {
		case b.delegateSerial <- struct{}{}:
			defer func() { <-b.delegateSerial }()
		case <-ctx.Done():
			return map[string]any{"content": []any{map[string]string{"type": "text", "text": ctx.Err().Error()}}, "isError": true}, nil
		}
		result, err := b.delegate(ctx, args.Task)
		if err != nil {
			result = err.Error()
			return map[string]any{"content": []any{map[string]string{"type": "text", "text": result}}, "isError": true}, nil
		}
		if len(result) > maxBridgeResultBytes {
			result = result[:maxBridgeResultBytes]
		}
		return map[string]any{"content": []any{map[string]string{"type": "text", "text": result}}}, nil
	default:
		return nil, fmt.Errorf("unsupported MCP method %q", req.Method)
	}
}

// Close stops accepting requests, cancels active delegations, and removes the
// private socket directory after connection handlers have returned.
func (b *FusionBridge) Close() error {
	if b == nil {
		return nil
	}
	var closeErr error
	b.closeOnce.Do(func() {
		b.cancel()
		closeErr = b.listener.Close()
		<-b.acceptDone
		b.connWG.Wait()
		if err := os.RemoveAll(b.dir); err != nil && closeErr == nil {
			closeErr = err
		}
	})
	return closeErr
}

// ServeMCPStdio is the hidden Gobot subcommand entry point. It proxies MCP
// JSON-RPC between the ACP agent's stdio connection and the parent bridge.
func ServeMCPStdio(ctx context.Context, socketPath, token string) error {
	if strings.TrimSpace(socketPath) == "" || strings.TrimSpace(token) == "" {
		return errors.New("ACP MCP bridge socket and token are required")
	}
	if ctx == nil {
		ctx = context.Background()
	}
	dialer := net.Dialer{Timeout: 3 * time.Second}
	netConn, err := dialer.DialContext(ctx, "unix", socketPath)
	if err != nil {
		return fmt.Errorf("connect to ACP MCP bridge: %w", err)
	}
	conn, ok := netConn.(*net.UnixConn)
	if !ok {
		_ = netConn.Close()
		return errors.New("ACP MCP bridge returned a non-Unix connection")
	}
	defer conn.Close()
	if _, err := fmt.Fprintf(conn, "{\"token\":%s}\n", mustJSON(token)); err != nil {
		return fmt.Errorf("authenticate to ACP MCP bridge: %w", err)
	}
	bridgeReader := bufio.NewReader(conn)
	ack, err := bridgeReader.ReadString('\n')
	if err != nil {
		return fmt.Errorf("read ACP MCP bridge authentication response: %w", err)
	}
	var auth struct {
		OK bool `json:"ok"`
	}
	if json.Unmarshal([]byte(ack), &auth) != nil || !auth.OK {
		return errors.New("ACP MCP bridge rejected authentication")
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	go func() {
		select {
		case <-ctx.Done():
			_ = conn.Close()
		case <-make(chan struct{}):
		}
	}()
	readDone := make(chan error, 1)
	go func() {
		scanner := bufio.NewScanner(bridgeReader)
		scanner.Buffer(make([]byte, 4096), maxBridgeMessageBytes)
		writer := bufio.NewWriter(os.Stdout)
		for scanner.Scan() {
			if _, err := writer.Write(append(scanner.Bytes(), '\n')); err != nil {
				readDone <- err
				return
			}
			if err := writer.Flush(); err != nil {
				readDone <- err
				return
			}
		}
		readDone <- scanner.Err()
	}()
	input := bufio.NewScanner(os.Stdin)
	input.Buffer(make([]byte, 4096), maxBridgeMessageBytes)
	for input.Scan() {
		if _, err := conn.Write(append(input.Bytes(), '\n')); err != nil {
			return fmt.Errorf("forward MCP request to Gobot: %w", err)
		}
	}
	if err := input.Err(); err != nil {
		return fmt.Errorf("read MCP request from ACP agent: %w", err)
	}
	_ = conn.CloseWrite()
	select {
	case err := <-readDone:
		if err != nil {
			return fmt.Errorf("read MCP response from Gobot: %w", err)
		}
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// ServeMCPStdioFromEnv is a convenience entry point for the hidden Gobot MCP
// subcommand configured by FusionBridge.MCPServerConfig.
func ServeMCPStdioFromEnv(ctx context.Context) error {
	return ServeMCPStdio(ctx, os.Getenv(FusionBridgeSocketEnv), os.Getenv(FusionBridgeTokenEnv))
}

func mustJSON(value any) []byte {
	data, _ := json.Marshal(value)
	return data
}
