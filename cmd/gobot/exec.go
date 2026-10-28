package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"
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

func runHeadlessExec(args []string) int {
	execFlags := flag.NewFlagSet("exec", flag.ExitOnError)
	promptFlag := execFlags.String("prompt", "", "Prompt instruction for headless execution")
	fileFlag := execFlags.String("file", "", "Path to task specification file")
	outputFormat := execFlags.String("output", "stream-json", "Output format: text, json, stream-json")
	modeFlag := execFlags.String("mode", "auto", "Security mode: auto, accept-edits, plan, manual")
	timeoutSec := execFlags.Int("timeout", 1200, "Execution timeout in seconds")
	fusionFlag := execFlags.Bool("fusion", false, "Enable configured Fusion orchestration for this run")
	sandboxFlag := execFlags.Bool("sandbox", false, "Contain shell subprocesses in the OS sandbox")
	sandboxNoNetworkFlag := execFlags.Bool("sandbox-no-network", false, "Disable network access for sandboxed shell subprocesses")

	_ = execFlags.Parse(args)

	sessionID := newHeadlessSessionID()
	stdout := os.Stdout
	emitter := &events.Emitter{
		Format:    *outputFormat,
		SessionID: sessionID,
		Writer:    stdout,
	}
	if *outputFormat != "text" && *outputFormat != "json" && *outputFormat != "stream-json" {
		emitHeadlessError(emitter, stdout, *outputFormat, fmt.Errorf("unsupported output format %q", *outputFormat))
		return 1
	}
	redirectStdout := *outputFormat == "json" || *outputFormat == "stream-json"
	if redirectStdout {
		os.Stdout = os.Stderr
		defer func() { os.Stdout = stdout }()
	}
	sandboxConfig, err := config.ResolveShellSandboxConfig(*sandboxFlag, *sandboxNoNetworkFlag)
	if err != nil {
		emitHeadlessError(emitter, stdout, *outputFormat, fmt.Errorf("invalid shell sandbox configuration: %w", err))
		return 1
	}

	if *outputFormat == "stream-json" {
		emitter.Emit(events.EventSessionStart, map[string]string{
			"mode":          *modeFlag,
			"output":        *outputFormat,
			"shell_sandbox": formatShellSandboxStatus(sandboxConfig),
		})
	} else if *outputFormat == "text" {
		fmt.Fprintln(os.Stderr, formatShellSandboxStatus(sandboxConfig))
	}

	// 1. Validate Input Source
	var taskPrompt string
	if *fileFlag != "" {
		data, err := os.ReadFile(filepath.Clean(*fileFlag))
		if err != nil {
			emitHeadlessError(emitter, stdout, *outputFormat, fmt.Errorf("failed reading task file %q: %w", *fileFlag, err))
			return 1
		}
		taskPrompt = string(data)
	} else if *promptFlag != "" {
		taskPrompt = *promptFlag
	} else {
		emitHeadlessError(emitter, stdout, *outputFormat, errors.New("either --prompt or --file must be provided for headless execution"))
		return 1
	}

	// 3. System Initialization
	modelsCfg, err := config.LoadModelsConfig()
	if err != nil {
		emitHeadlessError(emitter, stdout, *outputFormat, fmt.Errorf("failed loading models config: %w", err))
		return 1
	}

	client := agent.NewConfiguredHTTPClient(*timeoutSec)
	llmClient := agent.NewDefaultLLMClient(client, agent.GetBaseURL())

	targetModel := modelsCfg.DefaultLocalModel
	maxCtx := 0
	var fusionMode *fusionSession
	if *fusionFlag {
		acpCommand, acpConfigured, acpErr := loadFusionACPCommand()
		if acpErr != nil {
			emitHeadlessError(emitter, stdout, *outputFormat, acpErr)
			return 1
		}
		fusionConfig, configErr := config.LoadFusionProviderConfigFromEnv()
		if configErr != nil {
			emitHeadlessError(emitter, stdout, *outputFormat, fmt.Errorf("load Fusion provider configuration: %w", configErr))
			return 1
		}
		if fusionConfig == nil || fusionConfig.Worker.Endpoint == "" || fusionConfig.Worker.Model == "" || fusionConfig.Worker.ContextLength <= 0 {
			emitHeadlessError(emitter, stdout, *outputFormat, errors.New("Fusion requires a configured worker endpoint, model, and context length"))
			return 1
		}
		if acpConfigured {
			if fusionConfig.Orchestrator.Endpoint != "" || fusionConfig.Orchestrator.Model != "" || fusionConfig.Orchestrator.ContextLength > 0 {
				emitHeadlessError(emitter, stdout, *outputFormat, errors.New("configure either the HTTP orchestrator or ACP command, not both"))
				return 1
			}
			if !fusionACPCommandAvailable(acpCommand) {
				emitHeadlessError(emitter, stdout, *outputFormat, fmt.Errorf("configured ACP orchestrator command %q was not found; install/configure the adapter or unset %s", acpCommand.Path, fusionACPCommandEnv))
				return 1
			}
			targetModel = "codex-acp"
			maxCtx = fusionConfig.Worker.ContextLength
		} else {
			if fusionConfig.Orchestrator.Endpoint == "" || fusionConfig.Orchestrator.Model == "" || fusionConfig.Orchestrator.ContextLength <= 0 {
				emitHeadlessError(emitter, stdout, *outputFormat, fmt.Errorf("Fusion requires orchestrator endpoint, model, and context length, or %s", fusionACPCommandEnv))
				return 1
			}
			targetModel = fusionConfig.Orchestrator.Model
			maxCtx = fusionConfig.Orchestrator.ContextLength
		}
	} else {
		maxCtx = agent.GetModelContextLength(client, agent.GetBaseURL(), targetModel)
	}

	loopCtx, shellJobs, err := newHeadlessLoopContext(sessionID, taskPrompt, targetModel, maxCtx, modelsCfg, client, llmClient, emitter, *modeFlag, sandboxConfig)
	if err != nil {
		emitHeadlessError(emitter, stdout, *outputFormat, fmt.Errorf("failed initializing headless session: %w", err))
		return 1
	}
	defer func() { _ = shellJobs.Close() }()
	if *fusionFlag {
		workspaceRoot, rootErr := os.Getwd()
		if rootErr != nil {
			emitHeadlessError(emitter, stdout, *outputFormat, fmt.Errorf("resolve workspace root: %w", rootErr))
			return 1
		}
		fusionMode = newFusionSession(workspaceRoot, sessionID, loopCtx.SessionDir, loopCtx.Registry, modelsCfg, *timeoutSec, 64, loopCtx.PromptManager)
		if sandboxConfig.Enabled {
			fusionMode.shellSandbox = &sandboxConfig
		}
		fusionMode.workerMode = explicitFusionWorkerMode(*modeFlag)
		if err := fusionMode.enable(); err != nil {
			emitHeadlessError(emitter, stdout, *outputFormat, fmt.Errorf("enable Fusion mode: %w", err))
			return 1
		}
		fusionMode.apply(loopCtx)
	}
	security := loopCtx.Security

	signalCtx, stopSignals := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stopSignals()
	ctx, cancel := context.WithTimeout(signalCtx, time.Duration(*timeoutSec)*time.Second)
	defer cancel()

	// 4. Run Execution Loop
	var execErr error
	if *outputFormat == "text" {
		loopCtx.OnDelta = func(delta types.StreamDelta) { _, _ = fmt.Fprint(stdout, delta.Content) }
	} else if *outputFormat == "stream-json" {
		loopCtx.OnDelta = func(delta types.StreamDelta) {
			emitter.Emit(events.EventLLMChunk, map[string]string{"content": delta.Content, "reasoning": delta.Reasoning})
		}
	}
	if security.GetMode() == agent.ModePlan {
		planner := agent.NewPlanExecuteLoop(10)
		execErr = fusionMode.loopFor(planner).Run(ctx, loopCtx)
	} else {
		loop := agent.NewHierarchicalLoop(10, 6)
		execErr = fusionMode.loopFor(loop).Run(ctx, loopCtx)
	}
	if *outputFormat == "text" && loopCtx.OnDelta != nil {
		fmt.Fprintln(stdout)
	}

	// 5. Exit Code Mapping
	if execErr != nil {
		emitHeadlessError(emitter, stdout, *outputFormat, execErr)

		// Return Exit Code 2 for security permission denials, Exit Code 1 for standard runtime failures
		if execErr.Error() == "User disallowed execution." {
			return 2
		}
		return 1
	}

	if *outputFormat == "stream-json" {
		emitter.Emit(events.EventTurnComplete, map[string]string{
			"status": "success", "shell_sandbox": formatShellSandboxStatus(sandboxConfig),
		})
	} else if *outputFormat == "json" {
		_ = json.NewEncoder(stdout).Encode(headlessResult{
			SessionID: sessionID, Status: "success", Message: latestAssistantMessage(loopCtx.Messages),
			ShellSandbox: sandboxConfig,
		})
	}
	return 0
}

type headlessResult struct {
	SessionID    string                    `json:"session_id"`
	Status       agent.TaskStatus          `json:"status"`
	Message      string                    `json:"message,omitempty"`
	Error        string                    `json:"error,omitempty"`
	Question     *agent.QuestionRequest    `json:"question,omitempty"`
	Evidence     string                    `json:"evidence,omitempty"`
	ShellSandbox config.ShellSandboxConfig `json:"shell_sandbox,omitempty"`
}

func latestAssistantMessage(messages *[]types.Message) string {
	if messages == nil {
		return ""
	}
	for i := len(*messages) - 1; i >= 0; i-- {
		if (*messages)[i].Role == "assistant" && (*messages)[i].Content != "" {
			return (*messages)[i].Content
		}
	}
	return ""
}

func emitHeadlessError(emitter *events.Emitter, output io.Writer, format string, err error) {
	result := headlessResult{Status: agent.TaskFailed, Error: err.Error()}
	if emitter != nil {
		result.SessionID = emitter.SessionID
	}
	var outcome *agent.LoopOutcomeError
	if errors.As(err, &outcome) {
		result.Status = outcome.State
		result.Question = outcome.Question
		result.Evidence = outcome.Evidence
	}
	switch format {
	case "stream-json":
		emitter.Emit(events.EventError, result)
	case "json":
		_ = json.NewEncoder(output).Encode(result)
	default:
		fmt.Fprintln(os.Stderr, err)
	}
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
	sandboxConfigs ...config.ShellSandboxConfig,
) (*agent.LoopContext, *tools.ShellJobTools, error) {
	sessionDir := filepath.Join(".gobot", "sessions", sessionID)
	return newHeadlessLoopContextAt(sessionID, sessionDir, taskPrompt, targetModel, maxCtx, modelsCfg, client, llmClient, emitter, mode, false, sandboxConfigs...)
}

func newHeadlessLoopContextAt(
	sessionID, sessionDir, taskPrompt, targetModel string,
	maxCtx int,
	modelsCfg *config.ModelsConfig,
	client *http.Client,
	llmClient types.LLMClient,
	emitter *events.Emitter,
	mode string,
	privateSession bool,
	sandboxConfigs ...config.ShellSandboxConfig,
) (*agent.LoopContext, *tools.ShellJobTools, error) {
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
	tools.RegisterGitTools(registry)
	expStore, _ := experience.NewStore("")
	registry.Register(experience.NewTool(expStore))
	ruleRegistry := rules.NewRegistry()
	registry.Register(&tools.ReadLocalFileTool{RuleReg: ruleRegistry})

	permissions := os.FileMode(0755)
	if privateSession {
		permissions = 0700
	}
	if err := os.MkdirAll(sessionDir, permissions); err != nil {
		return nil, nil, fmt.Errorf("create session directory: %w", err)
	}
	workspaceRoot, err := os.Getwd()
	if err != nil {
		return nil, nil, fmt.Errorf("resolve workspace root: %w", err)
	}
	sandboxConfig := config.ShellSandboxConfig{}
	if len(sandboxConfigs) > 0 {
		sandboxConfig = sandboxConfigs[0]
	}
	shellSandbox, err := newShellSandbox(sandboxConfig, workspaceRoot)
	if err != nil {
		return nil, nil, fmt.Errorf("initialize shell sandbox: %w", err)
	}
	if shellSandbox != nil {
		tools.RegisterDefaultToolsWithSandbox(registry, shellSandbox)
	} else {
		tools.RegisterDefaultTools(registry)
	}
	registry.Register(&tools.ApplyPatchTool{WorkspaceRoot: workspaceRoot})
	shellJobs, err := tools.NewShellJobTools(sessionDir, workspaceRoot)
	if err != nil {
		return nil, nil, fmt.Errorf("initialize session shell jobs: %w", err)
	}
	if err := attachShellSandbox(shellJobs, shellSandbox); err != nil {
		_ = shellJobs.Close()
		return nil, nil, fmt.Errorf("configure shell job sandbox: %w", err)
	}
	registry.RegisterMulti(shellJobs)
	promptManager := prompts.NewManager(filepath.Join(".gobot", "prompts"))
	sessionPromptPath, err := promptManager.CreateSessionPrompt(sessionDir)
	if err != nil {
		_ = shellJobs.Close()
		return nil, nil, fmt.Errorf("initialize session prompt: %w", err)
	}
	dynamicSystemPrompt, err := promptManager.LoadSessionPrompt(sessionPromptPath)
	if err != nil {
		dynamicSystemPrompt, err = promptManager.LoadCommonPrompt()
		if err != nil {
			_ = shellJobs.Close()
			return nil, nil, fmt.Errorf("load common prompt: %w", err)
		}
	}
	skillsLoader := skills.NewLoader()
	discoveredSkills, _ := skillsLoader.Discover()
	taskPrompt, _ = expandSkillInvocation(taskPrompt, discoveredSkills)
	fullSystemContent := dynamicSystemPrompt + loadProjectInstructions() + loadClaudeRules() + promptManager.DiscoverNestedPrompts() + skillsLoader.BuildSkillsContext(discoveredSkills)
	userTurnContent := taskPrompt
	if memoryContext := experience.NewInjector(expStore).BuildMemoryContext(taskPrompt); memoryContext != "" {
		userTurnContent += "\n\n--- DYNAMIC CONTEXT (TAIL) ---\n[RELEVANT MEMORY CONTEXT]:\n" + memoryContext
	}
	messages := []types.Message{{Role: "system", Content: fullSystemContent}, {Role: "user", Content: userTurnContent}}
	loopCtx := &agent.LoopContext{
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
	}
	if emitter != nil {
		loopCtx.OnDelta = func(delta types.StreamDelta) {
			emitter.Emit(events.EventLLMChunk, delta)
		}
	}
	loopCtx.ContextState, err = agent.NewSessionContextState(workspaceRoot, sessionDir, maxCtx)
	if err != nil {
		_ = shellJobs.Close()
		return nil, nil, fmt.Errorf("load session context: %w", err)
	}
	loopCtx.Metrics = &agent.SessionMetrics{}
	if err := agent.ConfigureSessionRuntime(loopCtx, workspaceRoot); err != nil {
		_ = shellJobs.Close()
		return nil, nil, fmt.Errorf("configure headless session runtime: %w", err)
	}
	return loopCtx, shellJobs, nil
}
