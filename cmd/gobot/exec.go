package main

import (
	"context"
	"flag"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"time"

	"gobot/pkg/agent"
	"gobot/pkg/config"
	"gobot/pkg/events"
	"gobot/pkg/prompts"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func runHeadlessExec(args []string) {
	execFlags := flag.NewFlagSet("exec", flag.ExitOnError)
	promptFlag := execFlags.String("prompt", "", "Prompt instruction for headless execution")
	fileFlag := execFlags.String("file", "", "Path to task specification file")
	outputFormat := execFlags.String("output", "stream-json", "Output format: text, json, stream-json")
	modeFlag := execFlags.String("mode", "auto", "Security mode: auto, accept-edits, plan, manual")
	timeoutSec := execFlags.Int("timeout", 1200, "Execution timeout in seconds")

	_ = execFlags.Parse(args)

	sessionID := fmt.Sprintf("exec_%s", time.Now().Format("20060102_150405"))
	emitter := &events.Emitter{
		Format:    *outputFormat,
		SessionID: sessionID,
	}

	emitter.Emit(events.EventSessionStart, map[string]string{
		"mode":   *modeFlag,
		"output": *outputFormat,
	})

	// 1. Validate Input Source
	var taskPrompt string
	if *fileFlag != "" {
		data, err := os.ReadFile(filepath.Clean(*fileFlag))
		if err != nil {
			emitter.Emit(events.EventError, fmt.Sprintf("Failed reading task file '%s': %v", *fileFlag, err))
			os.Exit(1)
		}
		taskPrompt = string(data)
	} else if *promptFlag != "" {
		taskPrompt = *promptFlag
	} else {
		emitter.Emit(events.EventError, "Either --prompt or --file must be provided for headless execution.")
		os.Exit(1)
	}

	// 2. Security Guard Setup (Non-Interactive Fail-Fast)
	security := agent.NewSecurityGuard()
	switch *modeFlag {
	case "accept-edits":
		security.SetMode(agent.ModeAcceptEdits)
	case "plan":
		security.SetMode(agent.ModePlan)
	case "manual":
		security.SetMode(agent.ModeManual)
	default:
		security.SetMode(agent.ModeAuto)
	}

	// 3. System Initialization
	modelsCfg, err := config.LoadModelsConfig()
	if err != nil {
		emitter.Emit(events.EventError, fmt.Sprintf("Failed loading models config: %v", err))
		os.Exit(1)
	}

	client := &http.Client{Timeout: time.Duration(*timeoutSec) * time.Second}
	llmClient := agent.NewDefaultLLMClient(client, agent.GetBaseURL())

	targetModel := modelsCfg.DefaultLocalModel
	maxCtx := agent.GetModelContextLength(client, agent.GetBaseURL(), targetModel)

	registry := tools.NewRegistry()
	tools.RegisterDefaultTools(registry)
	tools.RegisterGitTools(registry)

	promptManager := prompts.NewManager(filepath.Join(".gobot", "prompts"))
	commonPrompt, _ := promptManager.LoadCommonPrompt()

	messages := []types.Message{
		{Role: "system", Content: commonPrompt},
		{Role: "user", Content: taskPrompt},
	}

	loopCtx := &agent.LoopContext{
		HTTPClient:       client,
		LLMClient:        llmClient,
		ModelID:          &targetModel,
		Registry:         registry,
		Security:         security,
		Messages:         &messages,
		MaxContextLength: maxCtx,
		ModelsConfig:     modelsCfg,
		SessionDir:       filepath.Join(".gobot", "sessions", sessionID),
		Emitter:          emitter,
	}

	ctx, cancel := context.WithTimeout(context.Background(), time.Duration(*timeoutSec)*time.Second)
	defer cancel()

	// 4. Run Execution Loop
	var execErr error
	if security.GetMode() == agent.ModePlan {
		planner := agent.NewPlanExecuteLoop(10)
		execErr = planner.Run(ctx, loopCtx)
	} else {
		loop := agent.NewHierarchicalLoop(10, 6)
		execErr = loop.Run(ctx, loopCtx)
	}

	// 5. Exit Code Mapping
	if execErr != nil {
		emitter.Emit(events.EventError, map[string]string{
			"error": execErr.Error(),
		})

		// Return Exit Code 2 for security permission denials, Exit Code 1 for standard runtime failures
		if execErr.Error() == "User disallowed execution." {
			os.Exit(2)
		}
		os.Exit(1)
	}

	emitter.Emit(events.EventTurnComplete, map[string]string{
		"status": "success",
	})
	os.Exit(0)
}
