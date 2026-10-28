package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"gobot/pkg/agent"
	"gobot/pkg/config"
	gobotCtx "gobot/pkg/context"
	"gobot/pkg/prompts"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func TestFusionHTTPTwoProviderWorkerRoundTrip(t *testing.T) {
	var mu sync.Mutex
	var orchestratorRequests []types.ChatRequest
	var workerRequests []types.ChatRequest
	workerServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer r.Body.Close()
		var request types.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mu.Lock()
		workerRequests = append(workerRequests, request)
		mu.Unlock()
		if request.Model != "worker-model" {
			http.Error(w, "wrong worker model", http.StatusBadRequest)
			return
		}
		goalAndTask := false
		for _, message := range request.Messages {
			if message.Role == "user" && strings.Contains(message.Content, "Fix parser error handling") && strings.Contains(message.Content, "Implement the parser change") {
				goalAndTask = true
			}
		}
		if !goalAndTask {
			http.Error(w, "worker missed original goal or subtask", http.StatusBadRequest)
			return
		}
		writeFusionChatResponse(w, map[string]any{"role": "assistant", "content": "worker implemented parser error handling"})
	}))
	defer workerServer.Close()

	orchestratorServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer r.Body.Close()
		var request types.ChatRequest
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		mu.Lock()
		orchestratorRequests = append(orchestratorRequests, request)
		callNumber := len(orchestratorRequests)
		mu.Unlock()
		if request.Model != "orchestrator-model" {
			http.Error(w, "wrong orchestrator model", http.StatusBadRequest)
			return
		}
		if callNumber == 1 {
			guidanceFound := false
			for _, message := range request.Messages {
				if message.Role == "system" && strings.Contains(message.Content, "ACTIVE FUSION ORCHESTRATOR GUIDANCE") && strings.Contains(strings.ToLower(message.Content), "fusion_delegate") {
					guidanceFound = true
				}
			}
			encodedTools, _ := json.Marshal(request.Tools)
			toolFound := strings.Contains(string(encodedTools), agent.FusionDelegateToolName)
			if !guidanceFound || !toolFound {
				http.Error(w, "Fusion guidance or delegate schema missing", http.StatusBadRequest)
				return
			}
			writeFusionChatResponse(w, map[string]any{
				"role": "assistant", "content": "",
				"tool_calls": []any{map[string]any{
					"id": "delegate-1", "type": "function",
					"function": map[string]string{"name": agent.FusionDelegateToolName, "arguments": `{"task":"Implement the parser change"}`},
				}},
			})
			return
		}
		pairedResult := false
		for _, message := range request.Messages {
			if message.Role == "tool" && message.ToolCallID == "delegate-1" && strings.Contains(message.Content, "worker implemented parser error handling") {
				pairedResult = true
			}
		}
		if !pairedResult {
			http.Error(w, "orchestrator did not receive paired worker result", http.StatusBadRequest)
			return
		}
		writeFusionChatResponse(w, map[string]any{"role": "assistant", "content": "I reviewed the worker result and completed the parser fix."})
	}))
	defer orchestratorServer.Close()

	sessionDir := t.TempDir()
	modelID := "local-model"
	baseClient := &fusionACPTestLLM{label: 3}
	security := agent.NewSecurityGuard()
	var approvals []string
	security.SetApprovalCallback(func(request agent.ApprovalRequest) agent.ApprovalDecision {
		approvals = append(approvals, request.ToolName)
		return agent.ApprovalAllowOnce
	})
	messages := []types.Message{
		{Role: "system", Content: "Project instructions remain authoritative."},
		{Role: "user", Content: "Fix parser error handling"},
	}
	registry := tools.NewRegistry()
	ctxManager := gobotCtx.NewContextManager(20, 32768, nil, "", nil)
	loopCtx := &agent.LoopContext{
		LLMClient: baseClient, ModelID: &modelID, Messages: &messages, Registry: registry,
		Security: security, CtxManager: ctxManager, MaxContextLength: 32768,
		SessionID: "http-fusion-test", SessionDir: sessionDir,
		TaskState: agent.NewTaskStateStore(sessionDir),
	}
	mode := newFusionSession(t.TempDir(), loopCtx.SessionID, sessionDir, registry, &config.ModelsConfig{}, 30, 32, prompts.NewManager(t.TempDir()))
	mode.configLoader = func() (*config.FusionProviderConfig, error) {
		return &config.FusionProviderConfig{
			Orchestrator: config.FusionEndpointConfig{Endpoint: orchestratorServer.URL + "/v1", Model: "orchestrator-model", ContextLength: 32768},
			Worker:       config.FusionEndpointConfig{Endpoint: workerServer.URL + "/v1", Model: "worker-model", ContextLength: 32768},
		}, nil
	}
	if err := mode.enable(); err != nil {
		t.Fatal(err)
	}
	originalModelPointer := loopCtx.ModelID
	mode.apply(loopCtx)
	if got := mode.loopFor(agent.NewHierarchicalLoop(10, 6)); fmt.Sprintf("%T", got) != "*agent.ReActLoop" {
		t.Fatalf("HTTP Fusion loop = %T, want ReActLoop", got)
	}
	if err := mode.loopFor(agent.NewHierarchicalLoop(10, 6)).Run(context.Background(), loopCtx); err != nil {
		t.Fatalf("Fusion HTTP execution: %v", err)
	}
	if len(messages) != 5 || messages[4].Role != "assistant" || !strings.Contains(messages[4].Content, "reviewed the worker result") {
		t.Fatalf("canonical conversation is incomplete: %#v", messages)
	}
	if len(workerRequests) != 1 || len(orchestratorRequests) != 2 {
		t.Fatalf("provider request counts: worker=%d orchestrator=%d", len(workerRequests), len(orchestratorRequests))
	}
	if len(approvals) != 1 || approvals[0] != agent.FusionDelegateToolName {
		t.Fatalf("delegate authorization was not routed through the security guard: %#v", approvals)
	}
	if strings.Contains(messages[0].Content, "ACTIVE FUSION ORCHESTRATOR GUIDANCE") {
		t.Fatal("temporary Fusion guidance mutated canonical system instructions")
	}
	if err := mode.disable(); err != nil {
		t.Fatal(err)
	}
	mode.apply(loopCtx)
	if loopCtx.ModelID != originalModelPointer || *loopCtx.ModelID != "local-model" || loopCtx.Fusion != nil || loopCtx.Role != agent.RoleStandard {
		t.Fatalf("Fusion off did not restore original model/session role: model=%v role=%v fusion=%p", loopCtx.ModelID, loopCtx.Role, loopCtx.Fusion)
	}
}

func writeFusionChatResponse(w http.ResponseWriter, message any) {
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(map[string]any{"choices": []any{map[string]any{"message": message}}})
}
