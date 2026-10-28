package main

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"strings"
	"testing"

	"gobot/pkg/agent"
	"gobot/pkg/config"
	"gobot/pkg/tools"
)

func TestFusionCommandTransitionsAndStatus(t *testing.T) {
	enabled := false
	commands := &fusionCommand{
		enabled: func() bool { return enabled },
		on:      func() error { enabled = true; return nil },
		off:     func() error { enabled = false; return nil },
		status: func(out io.Writer) error {
			_, err := fmt.Fprintf(out, "Fusion: enabled=%t\n", enabled)
			return err
		},
	}
	var output bytes.Buffer
	if err := commands.handle([]string{"/fusion", "ON"}, &output); err != nil {
		t.Fatal(err)
	}
	if !enabled || !strings.Contains(output.String(), "enabled for the next turn") {
		t.Fatalf("on did not enable Fusion: enabled=%t output=%q", enabled, output.String())
	}
	output.Reset()
	if err := commands.handle([]string{"/fusion", "status"}, &output); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(output.String(), "enabled=true") {
		t.Fatalf("status did not report current state: %q", output.String())
	}
	output.Reset()
	if err := commands.handle([]string{"/fusion", "off"}, &output); err != nil {
		t.Fatal(err)
	}
	if enabled || !strings.Contains(output.String(), "disabled for the next turn") {
		t.Fatalf("off did not disable Fusion: enabled=%t output=%q", enabled, output.String())
	}
}

func TestFusionStatusRedactsProviderKeys(t *testing.T) {
	mode := &fusionSession{
		config: &config.FusionProviderConfig{
			Orchestrator: config.FusionEndpointConfig{Endpoint: "https://orch.example/v1", Model: "orch", APIKey: "orchestrator-secret", ContextLength: 8192},
			Worker:       config.FusionEndpointConfig{Endpoint: "https://worker.example/v1", Model: "worker", APIKey: "worker-secret", ContextLength: 4096},
		},
	}
	var output bytes.Buffer
	if err := mode.status(&output); err != nil {
		t.Fatal(err)
	}
	if strings.Contains(output.String(), "orchestrator-secret") || strings.Contains(output.String(), "worker-secret") {
		t.Fatalf("status output leaked a provider key: %s", output.String())
	}
	if !strings.Contains(output.String(), `"configured": true`) || !strings.Contains(output.String(), `"api_key_configured": true`) {
		t.Fatalf("status did not report provider readiness safely: %s", output.String())
	}
}

func TestFusionModelBindingDoesNotLeakAcrossTurns(t *testing.T) {
	workerRuntime, err := agent.NewFusionRuntime(agent.FusionRuntimeConfig{
		Factory: agent.FusionWorkerFactoryFunc(func(context.Context, agent.FusionTask) (*agent.FusionWorker, error) {
			return nil, errors.New("factory should not be called")
		}),
	})
	if err != nil {
		t.Fatal(err)
	}
	mode := &fusionSession{
		enabled: true, orchestrator: &httpFusionOrchestrator{model: "fusion-model", context: 8192},
		workerRuntime: workerRuntime, maxMessages: 32, defaults: make(map[*agent.LoopContext]fusionLoopDefaults),
	}
	globalModel := "local-model"
	firstTurn := &agent.LoopContext{ModelID: &globalModel}
	mode.apply(firstTurn)
	if globalModel != "local-model" {
		t.Fatalf("shared model pointer changed on first activation: %q", globalModel)
	}
	if firstTurn.ModelID == &globalModel || *firstTurn.ModelID != "fusion-model" {
		t.Fatalf("first turn did not receive an isolated Fusion model: %#v", firstTurn.ModelID)
	}
	mode.release(firstTurn)

	secondTurn := &agent.LoopContext{ModelID: &globalModel}
	mode.apply(secondTurn)
	if *secondTurn.ModelID != "fusion-model" || globalModel != "local-model" {
		t.Fatalf("second turn did not preserve the local model: local=%q active=%q", globalModel, *secondTurn.ModelID)
	}
	mode.enabled = false
	mode.apply(secondTurn)
	if secondTurn.ModelID != &globalModel || *secondTurn.ModelID != "local-model" {
		t.Fatalf("off did not restore the original model pointer: %#v local=%q", secondTurn.ModelID, globalModel)
	}
}

func TestFusionSessionACPEnableApplyAndDisable(t *testing.T) {
	t.Setenv(fusionACPCommandEnv, "sh")
	t.Setenv(fusionACPArgsEnv, "")
	registry := tools.NewRegistry()
	mode := newFusionSession(t.TempDir(), "session-acp", t.TempDir(), registry, &config.ModelsConfig{}, 30, 32, nil)
	mode.configLoader = func() (*config.FusionProviderConfig, error) {
		return &config.FusionProviderConfig{Worker: config.FusionEndpointConfig{
			Endpoint: "http://127.0.0.1:8000/v1", Model: "worker", ContextLength: 8192,
		}}, nil
	}
	if err := mode.enable(); err != nil {
		t.Fatal(err)
	}
	localModel := "local"
	baseClient := &fusionACPTestLLM{label: 4}
	loopCtx := &agent.LoopContext{ModelID: &localModel, LLMClient: baseClient, Role: agent.RoleStandard}
	mode.apply(loopCtx)
	if loopCtx.Role != agent.RoleOrchestrator || loopCtx.Fusion != mode.workerRuntime || loopCtx.LLMClient != baseClient || loopCtx.ModelID != &localModel {
		t.Fatalf("ACP mode did not bind safely: role=%v fusion=%p client=%T model=%v", loopCtx.Role, loopCtx.Fusion, loopCtx.LLMClient, loopCtx.ModelID)
	}
	if _, ok := mode.loopFor(agent.NewHierarchicalLoop(10, 6)).(*fusionACPAgentLoop); !ok {
		t.Fatal("ACP configuration did not select the ACP AgentLoop")
	}
	if err := mode.disable(); err != nil {
		t.Fatal(err)
	}
	mode.apply(loopCtx)
	if loopCtx.Role != agent.RoleStandard || loopCtx.Fusion != nil || loopCtx.LLMClient != baseClient || loopCtx.ModelID != &localModel {
		t.Fatalf("ACP mode did not restore local loop state: role=%v fusion=%p model=%v", loopCtx.Role, loopCtx.Fusion, loopCtx.ModelID)
	}
}

func TestFusionCommandRejectsInvalidAndFailedTransitions(t *testing.T) {
	enabled := false
	wantErr := errors.New("provider configuration is incomplete")
	commands := &fusionCommand{
		enabled: func() bool { return enabled },
		on:      func() error { return wantErr },
		off:     func() error { enabled = false; return nil },
	}
	if err := commands.handle([]string{"/fusion"}, nil); err == nil || !strings.Contains(err.Error(), "usage:") {
		t.Fatalf("missing subcommand error = %v", err)
	}
	if err := commands.handle([]string{"/fusion", "enable"}, nil); err == nil || !strings.Contains(err.Error(), "usage:") {
		t.Fatalf("unknown subcommand error = %v", err)
	}
	if err := commands.handle([]string{"/fusion", "on"}, nil); !errors.Is(err, wantErr) {
		t.Fatalf("on error = %v, want %v", err, wantErr)
	}
	if enabled {
		t.Fatal("failed provider setup changed enabled state")
	}
}
