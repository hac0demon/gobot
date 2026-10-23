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
	gobotCtx "gobot/pkg/context"
	"gobot/pkg/events"
	"gobot/pkg/experience"
	"gobot/pkg/prompts"
	"gobot/pkg/rules"
	"gobot/pkg/skills"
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

	sessionID := newHeadlessSessionID()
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

	// 3. System Initialization
	modelsCfg, err := config.LoadModelsConfig()
	if err != nil {
		emitter.Emit(events.EventError, fmt.Sprintf("Failed loading models config: %v", err))
		os.Exit(1)
	}

	client := agent.NewConfiguredHTTPClient(*timeoutSec)
	llmClient := agent.NewDefaultLLMClient(client, agent.GetBaseURL())

	targetModel := modelsCfg.DefaultLocalModel
	maxCtx := agent.GetModelContextLength(client, agent.GetBaseURL(), targetModel)

	loopCtx, err := newHeadlessLoopContext(sessionID, taskPrompt, targetModel, maxCtx, modelsCfg, client, llmClient, emitter, *modeFlag)
	if err != nil {
		emitter.Emit(events.EventError, fmt.Sprintf("Failed initializing headless session: %v", err))
		os.Exit(1)
	}
	security := loopCtx.Security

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

func newHeadlessSessionID() string {
	return fmt.Sprintf("exec_%s_%s", time.Now().Format("20060102_150405"), types.NewRequestID()[4:])
}

func newHeadlessLoopContext(
	sessionID, taskPrompt, targetModel string,
	maxCtx int,
	modelsCfg *config.ModelsConfig,
	client *http.Client,
	llmClient types.LLMClient,
	emitter *events.Emitter,
	mode string,
) (*agent.LoopContext, error) {
	security := agent.NewSecurityGuard()
	security.SetNonInteractive(true)
	switch mode {
	case "accept-edits":
		security.SetMode(agent.ModeAcceptEdits)
	case "plan":
		security.SetMode(agent.ModePlan)
	case "manual":
		security.SetMode(agent.ModeManual)
	default:
		security.SetMode(agent.ModeAuto)
	}

	registry := tools.NewRegistry()
	tools.RegisterDefaultTools(registry)
	tools.RegisterGitTools(registry)
	expStore, _ := experience.NewStore("")
	registry.Register(experience.NewTool(expStore))
	ruleRegistry := rules.NewRegistry()
	registry.Register(&tools.ReadLocalFileTool{RuleReg: ruleRegistry})

	sessionDir := filepath.Join(".gobot", "sessions", sessionID)
	if err := os.MkdirAll(sessionDir, 0755); err != nil {
		return nil, fmt.Errorf("create session directory: %w", err)
	}
	promptManager := prompts.NewManager(filepath.Join(".gobot", "prompts"))
	sessionPromptPath, err := promptManager.CreateSessionPrompt(sessionDir)
	if err != nil {
		return nil, fmt.Errorf("initialize session prompt: %w", err)
	}
	dynamicSystemPrompt, err := promptManager.LoadSessionPrompt(sessionPromptPath)
	if err != nil {
		dynamicSystemPrompt, err = promptManager.LoadCommonPrompt()
		if err != nil {
			return nil, fmt.Errorf("load common prompt: %w", err)
		}
	}
	skillsLoader := skills.NewLoader()
	discoveredSkills, _ := skillsLoader.Discover()
	fullSystemContent := dynamicSystemPrompt + loadProjectInstructions() + loadClaudeRules() + promptManager.DiscoverNestedPrompts() + skillsLoader.BuildSkillsContext(discoveredSkills)
	userTurnContent := taskPrompt
	if memoryContext := experience.NewInjector(expStore).BuildMemoryContext(taskPrompt); memoryContext != "" {
		userTurnContent += "\n\n--- DYNAMIC CONTEXT (TAIL) ---\n[RELEVANT MEMORY CONTEXT]:\n" + memoryContext
	}
	messages := []types.Message{{Role: "system", Content: fullSystemContent}, {Role: "user", Content: userTurnContent}}
	return &agent.LoopContext{
		HTTPClient:       client,
		LLMClient:        llmClient,
		ModelID:          &targetModel,
		Registry:         registry,
		Security:         security,
		Messages:         &messages,
		MaxContextLength: maxCtx,
		ModelsConfig:     modelsCfg,
		CtxManager:       gobotCtx.NewContextManager(64, maxCtx, client, agent.GetBaseURL(), promptManager),
		PromptManager:    promptManager,
		SessionDir:       sessionDir,
		SessionID:        sessionID,
		Emitter:          emitter,
	}, nil
}
