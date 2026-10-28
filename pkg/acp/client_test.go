package acp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"testing"
	"time"
)

func TestACPHelperProcess(t *testing.T) {
	mode := os.Getenv("GOBOT_ACP_HELPER")
	if mode == "" {
		return
	}
	if mode == "mcpstdio" {
		if err := ServeMCPStdioFromEnv(context.Background()); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(2)
		}
		return
	}
	if mode == "eof" {
		os.Exit(0)
	}
	if mode == "unread" {
		for {
			time.Sleep(time.Hour)
		}
	}
	reader := bufio.NewScanner(os.Stdin)
	writer := bufio.NewWriter(os.Stdout)
	write := func(value any) {
		data, _ := json.Marshal(value)
		_, _ = writer.Write(append(data, '\n'))
		_ = writer.Flush()
	}
	if mode == "read-one" {
		if reader.Scan() {
			write(map[string]any{"jsonrpc": "2.0", "method": "session/update", "params": map[string]any{
				"sessionId": "test-session", "update": map[string]any{"sessionUpdate": "agent_message_chunk", "content": map[string]string{"type": "text", "text": "ready"}},
			}})
		}
		for {
			time.Sleep(time.Hour)
		}
	}
	for reader.Scan() {
		var req struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		if json.Unmarshal(reader.Bytes(), &req) != nil {
			continue
		}
		switch req.Method {
		case "initialize":
			write(map[string]any{"jsonrpc": "2.0", "id": req.ID, "result": map[string]any{"protocolVersion": 1}})
		case "initialized":
			// ACP client notification; no response is expected.
		case "session/new":
			var params struct {
				MCPServers []MCPServerConfig `json:"mcpServers"`
			}
			_ = json.Unmarshal(req.Params, &params)
			if len(params.MCPServers) != 1 || params.MCPServers[0].Name != "fusion" || params.MCPServers[0].Command != "gobot" || len(params.MCPServers[0].Args) != 1 || params.MCPServers[0].Args[0] != "fusion-mcp" {
				write(map[string]any{"jsonrpc": "2.0", "id": req.ID, "error": map[string]any{"code": -32001, "message": "MCP server config did not pass through"}})
				continue
			}
			write(map[string]any{"jsonrpc": "2.0", "id": req.ID, "result": map[string]any{"sessionId": "test-session"}})
		case "session/prompt":
			write(map[string]any{"jsonrpc": "2.0", "method": "session/update", "params": map[string]any{
				"sessionId": "test-session", "update": map[string]any{"sessionUpdate": "agent_message_chunk", "content": map[string]string{"type": "text", "text": "worker"}},
			}})
			write(map[string]any{"jsonrpc": "2.0", "id": 700, "method": "session/request_permission", "params": map[string]any{
				"sessionId": "test-session", "toolCall": map[string]string{"tool": "fusion_delegate"}, "options": []string{"allow"},
			}})
			var permission json.RawMessage
			if !reader.Scan() {
				return
			}
			var reply struct {
				ID     json.RawMessage `json:"id"`
				Result json.RawMessage `json:"result"`
			}
			_ = json.Unmarshal(reader.Bytes(), &reply)
			permission = reply.Result
			var result PermissionResult
			_ = json.Unmarshal(permission, &result)
			if result.Outcome != "cancelled" && result.Outcome != "selected" {
				write(map[string]any{"jsonrpc": "2.0", "id": req.ID, "error": map[string]any{"code": -32002, "message": "unexpected permission response"}})
				continue
			}
			if mode == "hold" {
				for reader.Scan() {
					var notification struct {
						Method string `json:"method"`
					}
					_ = json.Unmarshal(reader.Bytes(), &notification)
					if notification.Method == "session/cancel" {
						return
					}
				}
				return
			}
			write(map[string]any{"jsonrpc": "2.0", "id": req.ID, "result": map[string]string{"stopReason": "end_turn"}})
		default:
			write(map[string]any{"jsonrpc": "2.0", "id": req.ID, "error": map[string]any{"code": -32601, "message": "method not found"}})
		}
	}
}

func testACPCommand(mode string) Command {
	return Command{
		Path: os.Args[0],
		Args: []string{"-test.run=^TestACPHelperProcess$"},
		Env:  []string{"GOBOT_ACP_HELPER=" + mode},
	}
}

func TestACPBidirectionalSessionAndMCPConfiguration(t *testing.T) {
	var updates []SessionUpdate
	var permissionRequest PermissionRequest
	var permissionContext context.Context
	client, err := NewCommandClient(testACPCommand("roundtrip"), ClientOptions{
		OnUpdate: func(update SessionUpdate) { updates = append(updates, update) },
		OnPermissionRequest: func(ctx context.Context, req PermissionRequest) (PermissionResult, error) {
			permissionRequest, permissionContext = req, ctx
			return PermissionResult{Outcome: "selected", OptionID: "allow"}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if err := client.Initialize(ctx); err != nil {
		t.Fatal(err)
	}
	session, err := client.NewSession(ctx, t.TempDir(), []MCPServerConfig{{
		Name: "fusion", Command: "gobot", Args: []string{"fusion-mcp"}, Env: []MCPServerEnv{{Name: "GOBOT_FUSION_TOKEN", Value: "opaque"}},
	}})
	if err != nil {
		t.Fatal(err)
	}
	result, err := client.Prompt(ctx, session.SessionID, "delegate work")
	if err != nil {
		t.Fatal(err)
	}
	if result.StopReason != "end_turn" {
		t.Fatalf("stop reason = %q, want end_turn", result.StopReason)
	}
	if len(updates) != 1 || updates[0].SessionID != "test-session" || updates[0].Kind != "agent_message_chunk" || updates[0].Text != "worker" {
		t.Fatalf("unexpected updates: %#v", updates)
	}
	if permissionRequest.SessionID != "test-session" || permissionContext == nil || permissionContext.Err() != nil {
		t.Fatalf("permission request/context not delivered: %#v %v", permissionRequest, permissionContext)
	}
}

func TestACPPermissionDefaultsToCancelled(t *testing.T) {
	client, err := NewCommandClient(testACPCommand("roundtrip"), ClientOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if err := client.Initialize(ctx); err != nil {
		t.Fatal(err)
	}
	session, err := client.NewSession(ctx, t.TempDir(), []MCPServerConfig{{Name: "fusion", Command: "gobot", Args: []string{"fusion-mcp"}}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := client.Prompt(ctx, session.SessionID, "prompt"); err != nil {
		t.Fatal(err)
	}
}

func TestACPPermissionHandlerErrorsFailClosed(t *testing.T) {
	client, err := NewCommandClient(testACPCommand("roundtrip"), ClientOptions{
		OnPermissionRequest: func(context.Context, PermissionRequest) (PermissionResult, error) {
			return PermissionResult{}, errors.New("operator did not authorize")
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if err := client.Initialize(ctx); err != nil {
		t.Fatal(err)
	}
	_, err = client.NewSession(ctx, t.TempDir(), []MCPServerConfig{{Name: "fusion", Command: "gobot", Args: []string{"fusion-mcp"}}})
	if err != nil {
		t.Fatal(err)
	}
	// The helper expects a permission result. A JSON-RPC error is intentionally
	// seen as a failed turn by an adapter, rather than being converted to approval.
	if _, err := client.Prompt(ctx, "test-session", "prompt"); err == nil || !strings.Contains(err.Error(), "unexpected permission response") {
		t.Fatalf("prompt error = %v, want fail-closed permission error", err)
	}
}

func TestACPPromptCancellationSendsSessionCancel(t *testing.T) {
	client, err := NewCommandClient(testACPCommand("hold"), ClientOptions{
		OnPermissionRequest: func(context.Context, PermissionRequest) (PermissionResult, error) {
			return PermissionResult{Outcome: "cancelled"}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	if err := client.Initialize(ctx); err != nil {
		t.Fatal(err)
	}
	if _, err := client.NewSession(ctx, t.TempDir(), []MCPServerConfig{{Name: "fusion", Command: "gobot", Args: []string{"fusion-mcp"}}}); err != nil {
		t.Fatal(err)
	}
	promptCtx, promptCancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer promptCancel()
	_, err = client.Prompt(promptCtx, "test-session", "wait forever")
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("prompt error = %v, want context deadline", err)
	}
	select {
	case <-client.done:
	case <-time.After(2 * time.Second):
		t.Fatal("fake ACP adapter did not exit after session/cancel")
	}
}

func TestACPCanceledBlockedWriteKillsAndReapsAdapter(t *testing.T) {
	client, err := NewCommandClient(testACPCommand("unread"), ClientOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	ctx, cancel := context.WithCancel(context.Background())
	promptDone := make(chan error, 1)
	go func() {
		_, err := client.Prompt(ctx, "test-session", strings.Repeat("x", 8<<20))
		promptDone <- err
	}()
	// The helper never reads stdin, so this payload cannot fit in the pipe.
	time.Sleep(50 * time.Millisecond)
	cancel()

	select {
	case err := <-promptDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("prompt error = %v, want context.Canceled", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("canceled prompt remained blocked writing to adapter stdin")
	}
	select {
	case <-client.done:
	case <-time.After(3 * time.Second):
		t.Fatal("adapter process was not reaped after blocked-write cancellation")
	}
}

func TestACPCancelNotificationDoesNotWaitBehindBlockedWrite(t *testing.T) {
	updates := make(chan struct{}, 1)
	client, err := NewCommandClient(testACPCommand("read-one"), ClientOptions{
		OnUpdate: func(SessionUpdate) { updates <- struct{}{} },
	})
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()

	ctx, cancel := context.WithCancel(context.Background())
	promptDone := make(chan error, 1)
	go func() {
		_, err := client.Prompt(ctx, "test-session", "small prompt")
		promptDone <- err
	}()
	select {
	case <-updates:
	case <-time.After(2 * time.Second):
		t.Fatal("adapter did not read the prompt")
	}

	fillerDone := make(chan error, 1)
	go func() {
		fillerDone <- client.Notify("padding", map[string]string{"padding": strings.Repeat("x", 8<<20)})
	}()
	writeBlockedDeadline := time.Now().Add(2 * time.Second)
	for client.writeMu.TryLock() {
		client.writeMu.Unlock()
		if time.Now().After(writeBlockedDeadline) {
			t.Fatal("padding notification did not block on adapter stdin")
		}
		time.Sleep(5 * time.Millisecond)
	}
	cancel()

	select {
	case err := <-promptDone:
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("prompt error = %v, want context.Canceled", err)
		}
	case <-time.After(3 * time.Second):
		t.Fatal("prompt cancellation remained blocked sending session/cancel")
	}
	select {
	case <-fillerDone:
	case <-time.After(3 * time.Second):
		t.Fatal("blocked concurrent writer was not released")
	}
	select {
	case <-client.done:
	case <-time.After(3 * time.Second):
		t.Fatal("adapter process was not reaped after cancel-notification failure")
	}
}

func TestACPEOFUnblocksPendingRequest(t *testing.T) {
	client, err := NewCommandClient(testACPCommand("eof"), ClientOptions{})
	if err != nil {
		t.Fatal(err)
	}
	defer client.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	if err := client.Initialize(ctx); err == nil || !errors.Is(err, io.EOF) {
		t.Fatalf("initialize error = %v, want EOF", err)
	}
}

func TestNewCommandClientRequiresPath(t *testing.T) {
	if _, err := NewCommandClient(Command{}, ClientOptions{}); err == nil {
		t.Fatal("expected empty adapter path to fail")
	}
}
