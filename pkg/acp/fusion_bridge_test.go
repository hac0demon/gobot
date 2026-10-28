package acp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"os"
	"os/exec"
	"strings"
	"sync/atomic"
	"testing"
	"time"
)

func bridgeEnv(config MCPServerConfig, name string) string {
	for _, item := range config.Env {
		if item.Name == name {
			return item.Value
		}
	}
	return ""
}

func connectBridge(t *testing.T, config MCPServerConfig, tokenOverride string) (*net.UnixConn, *bufio.Reader, *bufio.Writer) {
	t.Helper()
	conn, err := net.DialUnix("unix", nil, &net.UnixAddr{Name: bridgeEnv(config, FusionBridgeSocketEnv), Net: "unix"})
	if err != nil {
		t.Fatal(err)
	}
	token := bridgeEnv(config, FusionBridgeTokenEnv)
	if tokenOverride != "" {
		token = tokenOverride
	}
	data, _ := json.Marshal(map[string]string{"token": token})
	if _, err := conn.Write(append(data, '\n')); err != nil {
		t.Fatal(err)
	}
	reader := bufio.NewReader(conn)
	writer := bufio.NewWriter(conn)
	ackLine, err := reader.ReadBytes('\n')
	if err != nil {
		t.Fatal(err)
	}
	var ack struct {
		OK bool `json:"ok"`
	}
	if err := json.Unmarshal(ackLine, &ack); err != nil {
		t.Fatal(err)
	}
	if !ack.OK {
		return conn, reader, writer
	}
	return conn, reader, writer
}

func bridgeCall(t *testing.T, writer *bufio.Writer, reader *bufio.Reader, req any, result any) {
	t.Helper()
	data, err := json.Marshal(req)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := writer.Write(append(data, '\n')); err != nil {
		t.Fatal(err)
	}
	if err := writer.Flush(); err != nil {
		t.Fatal(err)
	}
	line, err := reader.ReadBytes('\n')
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(line, result); err != nil {
		t.Fatal(err)
	}
}

func writeBridgeMessage(t *testing.T, writer *bufio.Writer, req any) {
	t.Helper()
	data, err := json.Marshal(req)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := writer.Write(append(data, '\n')); err != nil {
		t.Fatal(err)
	}
	if err := writer.Flush(); err != nil {
		t.Fatal(err)
	}
}

func readBridgeResponse(t *testing.T, reader *bufio.Reader) map[string]json.RawMessage {
	t.Helper()
	line, err := reader.ReadBytes('\n')
	if err != nil {
		t.Fatalf("read bridge response: %v", err)
	}
	var response map[string]json.RawMessage
	if err := json.Unmarshal(line, &response); err != nil {
		t.Fatal(err)
	}
	return response
}

func responseID(response map[string]json.RawMessage) string {
	return string(response["id"])
}

func TestFusionBridgeSerializesDelegateCalls(t *testing.T) {
	var active, maximum atomic.Int32
	entered := make(chan string, 2)
	release := make(chan struct{}, 2)
	bridge, err := NewFusionBridge(context.Background(), func(_ context.Context, task string) (string, error) {
		current := active.Add(1)
		for old := maximum.Load(); current > old && !maximum.CompareAndSwap(old, current); old = maximum.Load() {
		}
		entered <- task
		<-release
		active.Add(-1)
		return task, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	defer bridge.Close()
	conn, reader, writer := connectBridge(t, bridge.MCPServerConfig("fusion", "gobot", nil), "")
	defer conn.Close()
	call := func(id int, task string) map[string]any {
		return map[string]any{"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": map[string]any{
			"name": "fusion_delegate", "arguments": map[string]string{"task": task},
		}}
	}
	writeBridgeMessage(t, writer, call(1, "first"))
	select {
	case task := <-entered:
		if task != "first" {
			t.Fatalf("first delegate task = %q", task)
		}
	case <-time.After(time.Second):
		t.Fatal("first delegate call did not start")
	}
	writeBridgeMessage(t, writer, call(2, "second"))
	select {
	case task := <-entered:
		t.Fatalf("second delegate started before first finished: %q", task)
	case <-time.After(50 * time.Millisecond):
	}
	release <- struct{}{}
	select {
	case task := <-entered:
		if task != "second" {
			t.Fatalf("second delegate task = %q", task)
		}
	case <-time.After(time.Second):
		t.Fatal("queued second delegate call did not start")
	}
	release <- struct{}{}
	_ = conn.SetReadDeadline(time.Now().Add(time.Second))
	seen := map[string]bool{}
	for len(seen) < 2 {
		seen[responseID(readBridgeResponse(t, reader))] = true
	}
	if !seen["1"] || !seen["2"] || maximum.Load() != 1 {
		t.Fatalf("delegate call serialization failed: responses=%v max_active=%d", seen, maximum.Load())
	}
}

func TestFusionBridgeQueuedDelegateCancellation(t *testing.T) {
	firstStarted := make(chan struct{})
	finishFirst := make(chan struct{})
	var calls atomic.Int32
	bridge, err := NewFusionBridge(context.Background(), func(ctx context.Context, task string) (string, error) {
		calls.Add(1)
		if task == "first" {
			close(firstStarted)
			select {
			case <-finishFirst:
				return "done", nil
			case <-ctx.Done():
				return "", ctx.Err()
			}
		}
		return "unexpected", nil
	})
	if err != nil {
		t.Fatal(err)
	}
	defer bridge.Close()
	conn, reader, writer := connectBridge(t, bridge.MCPServerConfig("fusion", "gobot", nil), "")
	defer conn.Close()
	call := func(id int, task string) map[string]any {
		return map[string]any{"jsonrpc": "2.0", "id": id, "method": "tools/call", "params": map[string]any{
			"name": "fusion_delegate", "arguments": map[string]string{"task": task},
		}}
	}
	writeBridgeMessage(t, writer, call(1, "first"))
	select {
	case <-firstStarted:
	case <-time.After(time.Second):
		t.Fatal("first delegate call did not start")
	}
	writeBridgeMessage(t, writer, call(2, "queued"))
	writeBridgeMessage(t, writer, map[string]any{"jsonrpc": "2.0", "method": "notifications/cancelled", "params": map[string]any{"requestId": 2}})
	// A subsequent tools/list response confirms the bridge read the cancellation
	// notification while the first delegate callback remains active.
	writeBridgeMessage(t, writer, map[string]any{"jsonrpc": "2.0", "id": 99, "method": "tools/list", "params": map[string]any{}})
	_ = conn.SetReadDeadline(time.Now().Add(time.Second))
	seen := make(map[string]map[string]json.RawMessage)
	for seen["99"] == nil {
		response := readBridgeResponse(t, reader)
		seen[responseID(response)] = response
	}
	if calls.Load() != 1 {
		t.Fatalf("queued canceled delegate reached callback; calls=%d", calls.Load())
	}
	queued := seen["2"]
	if queued == nil {
		queued = readBridgeResponse(t, reader)
	}
	var queuedResult struct {
		Result struct {
			IsError bool `json:"isError"`
		} `json:"result"`
	}
	encoded, _ := json.Marshal(queued)
	_ = json.Unmarshal(encoded, &queuedResult)
	if responseID(queued) != "2" || !queuedResult.Result.IsError {
		t.Fatalf("queued cancellation response = %s", encoded)
	}
	close(finishFirst)
	for {
		response := readBridgeResponse(t, reader)
		if responseID(response) == "1" {
			break
		}
	}
}

func TestFusionBridgeServesOnlyFusionDelegate(t *testing.T) {
	var received string
	bridge, err := NewFusionBridge(context.Background(), func(_ context.Context, task string) (string, error) {
		received = task
		return "worker result", nil
	})
	if err != nil {
		t.Fatal(err)
	}
	defer bridge.Close()
	config := bridge.MCPServerConfig("fusion", "gobot", []string{"fusion-mcp"})
	if config.Name != "fusion" || config.Command != "gobot" || len(config.Args) != 1 || config.Args[0] != "fusion-mcp" {
		t.Fatalf("unexpected MCP config: %#v", config)
	}
	if len(config.Env) != 2 || bridgeEnv(config, FusionBridgeSocketEnv) == "" || bridgeEnv(config, FusionBridgeTokenEnv) == "" {
		t.Fatalf("bridge config missing auth env: %#v", config.Env)
	}
	info, err := os.Stat(filepathDir(bridgeEnv(config, FusionBridgeSocketEnv)))
	if err != nil || info.Mode().Perm() != 0700 {
		t.Fatalf("bridge directory mode = %v, err = %v; want 0700", info, err)
	}
	conn, reader, writer := connectBridge(t, config, "")
	defer conn.Close()
	var initialize struct {
		Result struct {
			ProtocolVersion string `json:"protocolVersion"`
		} `json:"result"`
	}
	bridgeCall(t, writer, reader, map[string]any{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": map[string]any{}}, &initialize)
	if initialize.Result.ProtocolVersion != "2024-11-05" {
		t.Fatalf("unexpected initialize response: %#v", initialize)
	}
	var listed struct {
		Result struct {
			Tools []struct {
				Name string `json:"name"`
			} `json:"tools"`
		} `json:"result"`
	}
	bridgeCall(t, writer, reader, map[string]any{"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": map[string]any{}}, &listed)
	if len(listed.Result.Tools) != 1 || listed.Result.Tools[0].Name != "fusion_delegate" {
		t.Fatalf("unexpected tools/list response: %#v", listed)
	}
	var called struct {
		Result struct {
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		} `json:"result"`
	}
	bridgeCall(t, writer, reader, map[string]any{"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": map[string]any{
		"name": "fusion_delegate", "arguments": map[string]string{"task": "summarize files"},
	}}, &called)
	if received != "summarize files" || len(called.Result.Content) != 1 || called.Result.Content[0].Text != "worker result" {
		t.Fatalf("delegate call not forwarded: task=%q result=%#v", received, called)
	}
	var rejected struct {
		Error struct {
			Code int `json:"code"`
		} `json:"error"`
	}
	bridgeCall(t, writer, reader, map[string]any{"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": map[string]any{
		"name": "shell", "arguments": map[string]string{"command": "true"},
	}}, &rejected)
	if rejected.Error.Code == 0 {
		t.Fatal("unsupported tool was not rejected")
	}
}

func TestFusionBridgeRejectsInvalidAuthentication(t *testing.T) {
	bridge, err := NewFusionBridge(context.Background(), func(context.Context, string) (string, error) { return "", nil })
	if err != nil {
		t.Fatal(err)
	}
	defer bridge.Close()
	conn, reader, _ := connectBridge(t, bridge.MCPServerConfig("fusion", "gobot", nil), "wrong")
	defer conn.Close()
	// connectBridge has already consumed the rejected acknowledgement. The
	// closed connection is observable as EOF; it cannot reach the delegate.
	_, err = reader.ReadByte()
	if err == nil {
		t.Fatal("unauthorized bridge connection remained open")
	}
}

func TestFusionBridgeCancellationReachesDelegate(t *testing.T) {
	started := make(chan struct{})
	bridge, err := NewFusionBridge(context.Background(), func(ctx context.Context, _ string) (string, error) {
		close(started)
		<-ctx.Done()
		return "", ctx.Err()
	})
	if err != nil {
		t.Fatal(err)
	}
	defer bridge.Close()
	conn, reader, writer := connectBridge(t, bridge.MCPServerConfig("fusion", "gobot", nil), "")
	defer conn.Close()
	data, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": map[string]any{
		"name": "fusion_delegate", "arguments": map[string]string{"task": "cancel me"},
	}})
	_, _ = writer.Write(append(data, '\n'))
	_ = writer.Flush()
	select {
	case <-started:
	case <-time.After(time.Second):
		t.Fatal("delegate was not started")
	}
	data, _ = json.Marshal(map[string]any{"jsonrpc": "2.0", "method": "notifications/cancelled", "params": map[string]any{"requestId": 7}})
	_, _ = writer.Write(append(data, '\n'))
	_ = writer.Flush()
	var response struct {
		ID     json.RawMessage `json:"id"`
		Result struct {
			IsError bool `json:"isError"`
		} `json:"result"`
	}
	_ = conn.SetReadDeadline(time.Now().Add(time.Second))
	line, err := reader.ReadBytes('\n')
	if err != nil {
		t.Fatalf("read cancelled call result: %v", err)
	}
	if err := json.Unmarshal(line, &response); err != nil {
		t.Fatal(err)
	}
	if string(response.ID) != "7" || !response.Result.IsError {
		t.Fatal("cancelled worker error was not surfaced to MCP")
	}
}

func TestFusionBridgeStdioSubprocessRoundTrip(t *testing.T) {
	bridge, err := NewFusionBridge(context.Background(), func(_ context.Context, task string) (string, error) { return "ok: " + task, nil })
	if err != nil {
		t.Fatal(err)
	}
	defer bridge.Close()
	config := bridge.MCPServerConfig("fusion", os.Args[0], []string{"-test.run=^TestACPHelperProcess$"})
	cmd := exec.Command(config.Command, config.Args...)
	cmd.Env = append(os.Environ(), "GOBOT_ACP_HELPER=mcpstdio")
	for _, entry := range config.Env {
		cmd.Env = append(cmd.Env, entry.Name+"="+entry.Value)
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		t.Fatal(err)
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		t.Fatal(err)
	}
	cmd.Stderr = os.Stderr
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	reader := bufio.NewReader(stdout)
	request := func(id int, method string, params any) map[string]json.RawMessage {
		t.Helper()
		data, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": id, "method": method, "params": params})
		_, _ = stdin.Write(append(data, '\n'))
		line, err := reader.ReadBytes('\n')
		if err != nil {
			t.Fatalf("read response: %v", err)
		}
		var result map[string]json.RawMessage
		if err := json.Unmarshal(line, &result); err != nil {
			t.Fatal(err)
		}
		return result
	}
	_ = request(1, "initialize", map[string]any{})
	response := request(2, "tools/call", map[string]any{"name": "fusion_delegate", "arguments": map[string]string{"task": "hello"}})
	var result struct {
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.Unmarshal(response["result"], &result); err != nil || len(result.Content) != 1 || result.Content[0].Text != "ok: hello" {
		t.Fatalf("stdio tool result = %s, err = %v", response["result"], err)
	}
	_ = stdin.Close()
	_ = cmd.Wait()
}

func TestFusionBridgeContextClosesSocket(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	bridge, err := NewFusionBridge(ctx, func(context.Context, string) (string, error) { return "", nil })
	if err != nil {
		t.Fatal(err)
	}
	socketPath := bridge.socketPath
	cancel()
	deadline := time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(socketPath); errors.Is(err, os.ErrNotExist) {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("bridge socket was not removed after context cancellation")
}

func TestFusionBridgeResultAndPromptBounds(t *testing.T) {
	bridge, err := NewFusionBridge(context.Background(), func(_ context.Context, task string) (string, error) {
		return strings.Repeat(task, maxBridgeResultBytes+1), nil
	})
	if err != nil {
		t.Fatal(err)
	}
	defer bridge.Close()
	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	if _, err := bridge.handleMCPRequest(ctx, rpcMessage{Method: "tools/call", Params: json.RawMessage(`{"name":"fusion_delegate","arguments":{"task":"x"}}`)}); err != nil {
		t.Fatal(err)
	}
	if _, err := bridge.handleMCPRequest(ctx, rpcMessage{Method: "tools/call", Params: json.RawMessage(`{"name":"fusion_delegate","arguments":{"task":""}}`)}); err == nil {
		t.Fatal("empty task should be rejected")
	}
	if _, err := bridge.handleMCPRequest(ctx, rpcMessage{Method: "unsupported"}); err == nil || !errors.Is(err, io.EOF) && !strings.Contains(err.Error(), "unsupported MCP method") {
		t.Fatalf("unsupported method error = %v", err)
	}
}

func filepathDir(path string) string {
	return path[:strings.LastIndex(path, string(os.PathSeparator))]
}
