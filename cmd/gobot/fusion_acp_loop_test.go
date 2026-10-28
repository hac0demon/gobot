package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"gobot/pkg/acp"
	"gobot/pkg/agent"
	gobotCtx "gobot/pkg/context"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func TestFusionACPAgentLoopDelegatesThroughPrivateMCPAndPersistsCanonicalAnswer(t *testing.T) {
	loopCtx, workerPrompt := newFusionACPTestFixture(t)
	loop := newFusionACPTestLoop(nil)
	if err := loop.Run(context.Background(), loopCtx); err != nil {
		t.Fatalf("ACP Fusion loop: %v", err)
	}
	if !strings.Contains(*workerPrompt, "Refactor the parser safely.") || !strings.Contains(*workerPrompt, "Implement parser change") {
		t.Fatalf("worker prompt did not include goal and subtask: %q", *workerPrompt)
	}
	messages := *loopCtx.Messages
	if len(messages) != 5 || messages[2].Role != "assistant" || len(messages[2].ToolCalls) != 1 || messages[3].Role != "tool" || messages[3].ToolCallID != messages[2].ToolCalls[0].ID || messages[4].Role != "assistant" || !strings.HasPrefix(messages[4].Name, "codex-acp:fake-session") || !strings.Contains(messages[4].Content, "worker result verified") {
		t.Fatalf("ACP answer was not persisted canonically: %#v", messages)
	}
	state, err := loopCtx.TaskState.Load()
	if err != nil || state.Status != agent.TaskCompleted {
		t.Fatalf("durable task state = %#v, err=%v", state, err)
	}
}

func TestFusionACPRefusalPreservesPartialAnswerAndBlocksTask(t *testing.T) {
	loopCtx, _ := newFusionACPTestFixture(t)
	loop := newFusionACPTestLoop([]string{"GOBOT_TEST_FUSION_STOP_REASON=refusal", "GOBOT_TEST_FUSION_UPDATE_TEXT=I cannot continue with this request."})
	err := loop.Run(context.Background(), loopCtx)
	var outcome *agent.LoopOutcomeError
	if !errors.As(err, &outcome) || outcome.State != agent.TaskBlocked {
		t.Fatalf("refusal outcome = %v, want blocked", err)
	}
	messages := *loopCtx.Messages
	if len(messages) != 5 || !strings.Contains(messages[4].Content, "I cannot continue") {
		t.Fatalf("refusal partial answer was not persisted: %#v", messages)
	}
	state, stateErr := loopCtx.TaskState.Load()
	if stateErr != nil || state.Status != agent.TaskBlocked {
		t.Fatalf("durable refusal state = %#v, err=%v", state, stateErr)
	}
}

func TestFusionACPCancellationPreservesPartialAnswerAndCancelsTask(t *testing.T) {
	loopCtx, _ := newFusionACPTestFixture(t)
	loop := newFusionACPTestLoop([]string{"GOBOT_TEST_FUSION_DELAY_AFTER_UPDATE=1"})
	ctx, cancel := context.WithCancel(context.Background())
	loopCtx.OnDelta = func(types.StreamDelta) { cancel() }
	err := loop.Run(ctx, loopCtx)
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("canceled ACP loop error = %v", err)
	}
	messages := *loopCtx.Messages
	if len(messages) != 5 || !strings.Contains(messages[4].Content, "ACP partial response") {
		t.Fatalf("canceled partial answer was not persisted: %#v", messages)
	}
	state, stateErr := loopCtx.TaskState.Load()
	if stateErr != nil || state.Status != agent.TaskCanceled {
		t.Fatalf("durable cancellation state = %#v, err=%v", state, stateErr)
	}
}

func TestFusionACPCompletionHookFailureBlocksCompletion(t *testing.T) {
	loopCtx, _ := newFusionACPTestFixture(t)
	projectDir := t.TempDir()
	gobotDir := filepath.Join(projectDir, ".gobot")
	if err := os.MkdirAll(gobotDir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(gobotDir, "hooks.json"), []byte(`{"hooks":[{"event":"before_complete","command":["false"]}]}`), 0600); err != nil {
		t.Fatal(err)
	}
	loopCtx.Hooks = agent.NewHookRunner(projectDir, loopCtx.SessionDir, loopCtx.Security)
	err := newFusionACPTestLoop(nil).Run(context.Background(), loopCtx)
	if err == nil || !strings.Contains(err.Error(), "before_complete hook") || !strings.Contains(err.Error(), "failed") {
		t.Fatalf("completion hook error = %v", err)
	}
	state, stateErr := loopCtx.TaskState.Load()
	if stateErr != nil || state.Status != agent.TaskBlocked {
		t.Fatalf("durable hook failure state = %#v, err=%v", state, stateErr)
	}
	if len(*loopCtx.Messages) < 5 || !strings.Contains((*loopCtx.Messages)[4].Content, "worker result verified") {
		t.Fatalf("assistant response was not retained after hook failure: %#v", *loopCtx.Messages)
	}
}

func TestFusionACPDelegationPersistsOnlyPairedToolHistory(t *testing.T) {
	sessionDir := t.TempDir()
	callID := ""
	workerEntered := make(chan struct{})
	workerRelease := make(chan struct{})
	workerModel := "worker"
	workerMessages := []types.Message{{Role: "user", Content: "subtask"}}
	workerCtx := &agent.LoopContext{
		LLMClient: &fusionACPTestLLM{label: 2}, ModelID: &workerModel, Messages: &workerMessages,
		CtxManager: gobotCtx.NewContextManager(10, 8192, nil, "", nil), Security: agent.NewSecurityGuard(),
		SessionID: "worker-blocking", Registry: tools.NewRegistry(),
	}
	runtime, err := agent.NewFusionRuntime(agent.FusionRuntimeConfig{Factory: agent.FusionWorkerFactoryFunc(
		func(context.Context, agent.FusionTask) (*agent.FusionWorker, error) {
			return &agent.FusionWorker{Loop: fusionACPBlockingWorker{entered: workerEntered, release: workerRelease}, Context: workerCtx}, nil
		},
	)})
	if err != nil {
		t.Fatal(err)
	}
	registry := tools.NewRegistry()
	registry.Register(agent.NewFusionDelegateTool(runtime))
	security := agent.NewSecurityGuard()
	security.SetApprovalCallback(func(agent.ApprovalRequest) agent.ApprovalDecision { return agent.ApprovalAllowOnce })
	modelID := "orchestrator"
	messages := []types.Message{{Role: "system", Content: "instructions"}, {Role: "user", Content: "original goal"}}
	if err := agent.SaveSessionHistory(sessionDir, messages); err != nil {
		t.Fatal(err)
	}
	loopCtx := &agent.LoopContext{
		LLMClient: &fusionACPTestLLM{label: 1}, ModelID: &modelID, Messages: &messages,
		Registry: registry, Security: security, CtxManager: gobotCtx.NewContextManager(10, 8192, nil, "", nil),
		SessionID: "parent", SessionDir: sessionDir, Fusion: runtime, Role: agent.RoleOrchestrator,
	}
	finished := make(chan error, 1)
	go func() {
		_, err := dispatchFusionACPTask(context.Background(), loopCtx, "subtask", nil)
		finished <- err
	}()
	<-workerEntered
	data, err := os.ReadFile(filepath.Join(sessionDir, "history.json"))
	if err != nil {
		t.Fatal(err)
	}
	var persisted []types.Message
	if err := json.Unmarshal(data, &persisted); err != nil {
		t.Fatal(err)
	}
	if len(persisted) != 2 {
		t.Fatalf("disk history changed before the delegation result was available: %#v", persisted)
	}
	for _, message := range persisted {
		if message.Role == "assistant" && len(message.ToolCalls) > 0 {
			t.Fatalf("disk history contains an unpaired assistant tool call: %#v", persisted)
		}
	}
	if len(messages) != 3 || len(messages[2].ToolCalls) != 1 {
		t.Fatalf("in-memory history did not hold the active call: %#v", messages)
	}
	callID = messages[2].ToolCalls[0].ID
	close(workerRelease)
	if err := <-finished; err != nil {
		t.Fatalf("delegation failed: %v", err)
	}
	data, err = os.ReadFile(filepath.Join(sessionDir, "history.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &persisted); err != nil {
		t.Fatal(err)
	}
	if len(persisted) != 4 || persisted[2].Role != "assistant" || len(persisted[2].ToolCalls) != 1 || persisted[2].ToolCalls[0].ID != callID || persisted[3].Role != "tool" || persisted[3].ToolCallID != callID {
		t.Fatalf("completed delegation was not saved as a linked pair: %#v", persisted)
	}
}

func TestFusionACPWaitsForEarlyReturnedDelegateBeforePersistingAnswer(t *testing.T) {
	entered := make(chan struct{})
	loopCtx, _ := newFusionACPTestFixtureWithWorker(t, fusionACPBlockingWorker{entered: entered, release: make(chan struct{})})
	if err := agent.SaveSessionHistory(loopCtx.SessionDir, *loopCtx.Messages); err != nil {
		t.Fatal(err)
	}
	loop := newFusionACPTestLoop([]string{"GOBOT_TEST_FUSION_ASYNC_DELEGATE=1"})
	finished := make(chan error, 1)
	go func() { finished <- loop.Run(context.Background(), loopCtx) }()
	<-entered
	data, err := os.ReadFile(filepath.Join(loopCtx.SessionDir, "history.json"))
	if err != nil {
		t.Fatal(err)
	}
	var persisted []types.Message
	if err := json.Unmarshal(data, &persisted); err != nil {
		t.Fatal(err)
	}
	for _, message := range persisted {
		if message.Role == "assistant" && len(message.ToolCalls) > 0 {
			t.Fatalf("early ACP return persisted an unpaired tool call: %#v", persisted)
		}
	}
	if err := <-finished; err != nil {
		t.Fatalf("ACP turn failed after closing the in-flight delegate: %v", err)
	}
	data, err = os.ReadFile(filepath.Join(loopCtx.SessionDir, "history.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &persisted); err != nil {
		t.Fatal(err)
	}
	if len(persisted) != 5 || persisted[2].Role != "assistant" || len(persisted[2].ToolCalls) != 1 || persisted[3].Role != "tool" || persisted[3].ToolCallID != persisted[2].ToolCalls[0].ID || persisted[4].Role != "assistant" {
		t.Fatalf("ACP answer was saved before all in-flight tool history was paired: %#v", persisted)
	}
}

type fusionACPBlockingWorker struct {
	entered chan<- struct{}
	release <-chan struct{}
}

func (w fusionACPBlockingWorker) Run(ctx context.Context, loopCtx *agent.LoopContext) error {
	close(w.entered)
	select {
	case <-w.release:
		*loopCtx.Messages = append(*loopCtx.Messages, types.Message{Role: "assistant", Content: "worker done"})
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func newFusionACPTestFixture(t *testing.T) (*agent.LoopContext, *string) {
	return newFusionACPTestFixtureWithWorker(t, fusionACPTestWorkerLoop{})
}

func newFusionACPTestFixtureWithWorker(t *testing.T, workerLoop agent.AgentLoop) (*agent.LoopContext, *string) {
	t.Helper()
	sessionDir := t.TempDir()
	modelID := "orchestrator"
	llm := &fusionACPTestLLM{label: 1}
	registry := tools.NewRegistry()
	workerPrompt := new(string)
	runtime, err := agent.NewFusionRuntime(agent.FusionRuntimeConfig{
		Factory: agent.FusionWorkerFactoryFunc(func(_ context.Context, task agent.FusionTask) (*agent.FusionWorker, error) {
			*workerPrompt = task.OriginalGoal + "\n" + task.Prompt
			workerModel := "worker-model"
			workerMessages := []types.Message{{Role: "user", Content: task.Prompt}}
			workerCtx := &agent.LoopContext{
				LLMClient: &fusionACPTestLLM{label: 2}, ModelID: &workerModel, Messages: &workerMessages,
				CtxManager: gobotCtx.NewContextManager(10, 8192, nil, "", nil),
				Security:   agent.NewSecurityGuard(), SessionID: "worker-" + task.ID,
				Registry: tools.NewRegistry(),
			}
			return &agent.FusionWorker{Loop: workerLoop, Context: workerCtx}, nil
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	registry.Register(agent.NewFusionDelegateTool(runtime))
	security := agent.NewSecurityGuard()
	security.SetApprovalCallback(func(agent.ApprovalRequest) agent.ApprovalDecision { return agent.ApprovalAllowOnce })
	messages := []types.Message{
		{Role: "system", Content: "Follow the repository instructions."},
		{Role: "user", Content: "Refactor the parser safely."},
	}
	loopCtx := &agent.LoopContext{
		LLMClient: llm, ModelID: &modelID, Messages: &messages, Registry: registry,
		Security: security, CtxManager: gobotCtx.NewContextManager(10, 8192, nil, "", nil),
		SessionID: "parent-session", SessionDir: sessionDir, Fusion: runtime, Role: agent.RoleOrchestrator,
		TaskState: agent.NewTaskStateStore(sessionDir), MaxContextLength: 8192,
	}
	return loopCtx, workerPrompt
}

func newFusionACPTestLoop(env []string) *fusionACPAgentLoop {
	acpBinary, args := os.Args[0], []string{"-test.run=TestFusionACPHelperProcess"}
	mcpArgs := []string{"-test.run=TestFusionMCPHelperProcess"}
	commandEnv := append([]string{"GOBOT_TEST_FUSION_ACP_HELPER=1"}, env...)
	loop := &fusionACPAgentLoop{
		command:    acp.Command{Path: acpBinary, Args: args, Env: commandEnv},
		mcpCommand: acp.Command{Path: acpBinary, Args: mcpArgs},
	}
	return loop
}

type fusionACPTestLLM struct{ label int }

func (*fusionACPTestLLM) CallLLM(context.Context, types.ChatRequest) (*types.ChatResponse, error) {
	return nil, errors.New("ACP worker test must not call the model client")
}

type fusionACPTestWorkerLoop struct{}

func (fusionACPTestWorkerLoop) Run(_ context.Context, loopCtx *agent.LoopContext) error {
	*loopCtx.Messages = append(*loopCtx.Messages, types.Message{Role: "assistant", Content: "worker result verified"})
	return nil
}

func TestFusionMCPHelperProcess(t *testing.T) {
	if os.Getenv(acp.FusionBridgeSocketEnv) == "" || os.Getenv(acp.FusionBridgeTokenEnv) == "" {
		return
	}
	if err := acp.ServeMCPStdioFromEnv(context.Background()); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	os.Exit(0)
}

func TestFusionACPHelperProcess(t *testing.T) {
	if os.Getenv("GOBOT_TEST_FUSION_ACP_HELPER") != "1" {
		return
	}
	reader := bufio.NewReader(os.Stdin)
	for {
		line, err := reader.ReadBytes('\n')
		if err != nil {
			os.Exit(0)
		}
		var request struct {
			ID     json.RawMessage `json:"id"`
			Method string          `json:"method"`
			Params json.RawMessage `json:"params"`
		}
		if json.Unmarshal(line, &request) != nil {
			os.Exit(3)
		}
		switch request.Method {
		case "initialize":
			writeFusionACPProcessMessage(map[string]any{"jsonrpc": "2.0", "id": request.ID, "result": map[string]any{"protocolVersion": 1, "agentInfo": map[string]string{"name": "fake-acp", "version": "test"}}})
		case "initialized":
			continue
		case "session/new":
			var delegated string
			var err error
			if os.Getenv("GOBOT_TEST_FUSION_ASYNC_DELEGATE") != "" {
				delegated, err = startFusionMCPCallFromACP(request.Params)
			} else {
				delegated, err = callFusionMCPFromACP(request.Params)
			}
			if err != nil {
				os.Exit(4)
			}
			writeFusionACPProcessMessage(map[string]any{"jsonrpc": "2.0", "id": request.ID, "result": map[string]string{"sessionId": "fake-session"}})
			_ = os.Setenv("GOBOT_TEST_FUSION_DELEGATE_RESULT", delegated)
		case "session/prompt":
			delegated := os.Getenv("GOBOT_TEST_FUSION_DELEGATE_RESULT")
			updateText := os.Getenv("GOBOT_TEST_FUSION_UPDATE_TEXT")
			if updateText == "" {
				updateText = "ACP partial response: " + delegated
			}
			writeFusionACPProcessMessage(map[string]any{
				"jsonrpc": "2.0", "method": "session/update",
				"params": map[string]any{"sessionId": "fake-session", "update": map[string]any{"sessionUpdate": "agent_message_chunk", "content": map[string]string{"type": "text", "text": updateText}}},
			})
			if os.Getenv("GOBOT_TEST_FUSION_DELAY_AFTER_UPDATE") != "" {
				time.Sleep(2 * time.Second)
			}
			stopReason := os.Getenv("GOBOT_TEST_FUSION_STOP_REASON")
			if stopReason == "" {
				stopReason = "end_turn"
			}
			writeFusionACPProcessMessage(map[string]any{"jsonrpc": "2.0", "id": request.ID, "result": map[string]string{"stopReason": stopReason}})
			if os.Getenv("GOBOT_TEST_FUSION_ASYNC_DELEGATE") != "" {
				continue
			}
			os.Exit(0)
		default:
			os.Exit(5)
		}
	}
}

func startFusionMCPCallFromACP(params json.RawMessage) (string, error) {
	var session struct {
		MCPServers []acp.MCPServerConfig `json:"mcpServers"`
	}
	if err := json.Unmarshal(params, &session); err != nil || len(session.MCPServers) != 1 {
		return "", errors.New("fake ACP expected exactly one Fusion MCP server")
	}
	var socketPath, token string
	for _, item := range session.MCPServers[0].Env {
		switch item.Name {
		case acp.FusionBridgeSocketEnv:
			socketPath = item.Value
		case acp.FusionBridgeTokenEnv:
			token = item.Value
		}
	}
	conn, err := net.Dial("unix", socketPath)
	if err != nil {
		return "", err
	}
	if _, err := fmt.Fprintf(conn, "{\"token\":%s}\n", mustFusionJSON(token)); err != nil {
		_ = conn.Close()
		return "", err
	}
	reader := bufio.NewReader(conn)
	ack, err := reader.ReadBytes('\n')
	if err != nil || !strings.Contains(string(ack), `"ok":true`) {
		_ = conn.Close()
		return "", errors.New("fake ACP could not authenticate to Fusion MCP bridge")
	}
	initialize, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": map[string]any{"protocolVersion": "2024-11-05", "capabilities": map[string]any{}, "clientInfo": map[string]string{"name": "fake-acp", "version": "test"}}})
	if _, err := fmt.Fprintln(conn, string(initialize)); err != nil {
		_ = conn.Close()
		return "", err
	}
	if _, err := reader.ReadBytes('\n'); err != nil {
		_ = conn.Close()
		return "", err
	}
	call, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": map[string]any{"name": "fusion_delegate", "arguments": map[string]string{"task": "Implement parser change"}}})
	if _, err := fmt.Fprintln(conn, string(call)); err != nil {
		_ = conn.Close()
		return "", err
	}
	// Keep the authenticated MCP connection alive while the fake ACP prompt
	// returns. The parent closes the bridge and cancels this in-flight request.
	go func() {
		defer conn.Close()
		_, _ = reader.ReadBytes('\n')
	}()
	return "delegate request in flight", nil
}

func mustFusionJSON(value any) []byte {
	data, _ := json.Marshal(value)
	return data
}

func callFusionMCPFromACP(params json.RawMessage) (string, error) {
	var session struct {
		MCPServers []acp.MCPServerConfig `json:"mcpServers"`
	}
	if err := json.Unmarshal(params, &session); err != nil || len(session.MCPServers) != 1 {
		return "", errors.New("fake ACP expected exactly one Fusion MCP server")
	}
	server := session.MCPServers[0]
	command := exec.Command(server.Command, server.Args...)
	command.Env = os.Environ()
	for _, item := range server.Env {
		command.Env = append(command.Env, item.Name+"="+item.Value)
	}
	stdin, err := command.StdinPipe()
	if err != nil {
		return "", err
	}
	stdout, err := command.StdoutPipe()
	if err != nil {
		return "", err
	}
	command.Stderr = os.Stderr
	if err := command.Start(); err != nil {
		return "", err
	}
	reader := bufio.NewReader(stdout)
	defer func() {
		_ = stdin.Close()
		_ = command.Wait()
	}()
	if _, err := fusionMCPRoundTrip(reader, stdin, 1, "initialize", map[string]any{"protocolVersion": "2024-11-05", "capabilities": map[string]any{}, "clientInfo": map[string]string{"name": "fake-acp", "version": "test"}}); err != nil {
		return "", err
	}
	if _, err := fusionMCPRoundTrip(reader, stdin, 2, "tools/list", map[string]any{}); err != nil {
		return "", err
	}
	result, err := fusionMCPRoundTrip(reader, stdin, 3, "tools/call", map[string]any{
		"name": "fusion_delegate", "arguments": map[string]string{"task": "Implement parser change"},
	})
	if err != nil {
		return "", err
	}
	var content struct {
		Content []struct {
			Text string `json:"text"`
		} `json:"content"`
	}
	if err := json.Unmarshal(result, &content); err != nil || len(content.Content) != 1 {
		return "", errors.New("fake ACP received an invalid Fusion MCP tool result")
	}
	return content.Content[0].Text, nil
}

func fusionMCPRoundTrip(reader *bufio.Reader, writer io.Writer, id int, method string, params any) (json.RawMessage, error) {
	request, _ := json.Marshal(map[string]any{"jsonrpc": "2.0", "id": id, "method": method, "params": params})
	if _, err := fmt.Fprintln(writer, string(request)); err != nil {
		return nil, err
	}
	line, err := reader.ReadBytes('\n')
	if err != nil {
		return nil, err
	}
	var response struct {
		Result json.RawMessage `json:"result"`
		Error  *struct {
			Message string `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(line, &response); err != nil {
		return nil, err
	}
	if response.Error != nil {
		return nil, errors.New(response.Error.Message)
	}
	return response.Result, nil
}

func writeFusionACPProcessMessage(value any) {
	data, err := json.Marshal(value)
	if err != nil {
		os.Exit(6)
	}
	_, _ = fmt.Fprintln(os.Stdout, string(data))
}
