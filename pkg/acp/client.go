package acp

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"sync"
	"sync/atomic"
)

type JSONRPCRequest struct {
	JSONRPC string      `json:"jsonrpc"`
	ID      int64       `json:"id,omitempty"`
	Method  string      `json:"method"`
	Params  interface{} `json:"params,omitempty"`
}

type JSONRPCResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      int64           `json:"id"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

type Client struct {
	cmd       *exec.Cmd
	stdin     io.WriteCloser
	stdout    *bufio.Reader
	seq       int64
	pendingMu sync.Mutex
	pending   map[int64]chan JSONRPCResponse
}

func NewClient(binaryPath string) (*Client, error) {
	cmd := exec.Command(binaryPath)
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdoutPipe, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}

	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("failed to start ACP binary '%s': %w", binaryPath, err)
	}

	c := &Client{
		cmd:     cmd,
		stdin:   stdin,
		stdout:  bufio.NewReader(stdoutPipe),
		pending: make(map[int64]chan JSONRPCResponse),
	}

	go c.listen()
	return c, nil
}

func (c *Client) listen() {
	for {
		line, err := c.stdout.ReadBytes('\n')
		if err != nil {
			break
		}

		var resp JSONRPCResponse
		if err := json.Unmarshal(line, &resp); err == nil && resp.ID != 0 {
			c.pendingMu.Lock()
			if ch, ok := c.pending[resp.ID]; ok {
				ch <- resp
				delete(c.pending, resp.ID)
			}
			c.pendingMu.Unlock()
		} else {
			var notif struct {
				Method string          `json:"method"`
				Params json.RawMessage `json:"params"`
			}
			if err := json.Unmarshal(line, &notif); err == nil && notif.Method == "session/update" {
				c.handleSessionUpdate(notif.Params)
			}
		}
	}
}

func (c *Client) handleSessionUpdate(rawParams json.RawMessage) {
	var params struct {
		SessionID string `json:"sessionId"`
		Update    struct {
			SessionUpdate string `json:"sessionUpdate"`
			Content       *struct {
				Type string `json:"type"`
				Text string `json:"text"`
			} `json:"content,omitempty"`
			Text string `json:"text,omitempty"`
		} `json:"update"`
	}

	if err := json.Unmarshal(rawParams, &params); err != nil {
		return
	}

	switch params.Update.SessionUpdate {
	case "agent_message_chunk":
		chunk := ""
		if params.Update.Content != nil && params.Update.Content.Text != "" {
			chunk = params.Update.Content.Text
		} else if params.Update.Text != "" {
			chunk = params.Update.Text
		}

		if chunk != "" {
			fmt.Print(chunk)
		}

	case "agent_message_complete":
		fmt.Println()

	default:
		// Filter out raw JSON command lists, metrics, and internal ACP metadata
	}
}

func (c *Client) Call(method string, params interface{}) (json.RawMessage, error) {
	id := atomic.AddInt64(&c.seq, 1)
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

	ch := make(chan JSONRPCResponse, 1)
	c.pendingMu.Lock()
	c.pending[id] = ch
	c.pendingMu.Unlock()

	if _, err := c.stdin.Write(append(data, '\n')); err != nil {
		return nil, err
	}

	resp := <-ch
	if resp.Error != nil {
		return nil, fmt.Errorf("ACP error [%d]: %s", resp.Error.Code, resp.Error.Message)
	}
	return resp.Result, nil
}

func (c *Client) Close() {
	_ = c.stdin.Close()
	_ = c.cmd.Process.Kill()
}

// DelegateTask executes the ACP handshake (initialize -> session/new -> session/prompt)
func DelegateTask(ctx context.Context, binaryPath string, prompt string) error {
	client, err := NewClient(binaryPath)
	if err != nil {
		return err
	}
	defer client.Close()

	// 1. Initialize Handshake (integer 1 for protocol version)
	cwd, _ := os.Getwd()
	_, err = client.Call("initialize", map[string]interface{}{
		"protocolVersion": 1,
		"clientInfo":      map[string]string{"name": "GoBot", "version": "1.0"},
	})
	if err != nil {
		return fmt.Errorf("ACP initialize failed: %w", err)
	}

	// 2. Create Session (mcpServers is required by ACP spec)
	newSessRes, err := client.Call("session/new", map[string]interface{}{
		"cwd":        cwd,
		"mcpServers": []interface{}{},
	})
	if err != nil {
		return fmt.Errorf("ACP session/new failed: %w", err)
	}

	var sess struct {
		SessionID string `json:"sessionId"`
	}
	_ = json.Unmarshal(newSessRes, &sess)

	fmt.Printf("\033[32m✔ ACP Session Established [%s]. Streaming response...\033[0m\n\n", sess.SessionID)

	// 3. Prompt Execution Turn
	_, err = client.Call("session/prompt", map[string]interface{}{
		"sessionId": sess.SessionID,
		"prompt": []map[string]string{
			{"type": "text", "text": prompt},
		},
	})

	fmt.Println()
	return err
}
