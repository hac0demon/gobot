package main

import (
	"bufio"
	"context"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"time"

	"gobot/pkg/acp"
	"gobot/pkg/agent"
	"gobot/pkg/config"
	gobotCtx "gobot/pkg/context"
	"gobot/pkg/experience"
	"gobot/pkg/mcp"
	"gobot/pkg/prompts"
	"gobot/pkg/rules"
	"gobot/pkg/skills"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func main() {
	if len(os.Args) > 1 && os.Args[1] == "fusion-mcp" {
		if err := acp.ServeMCPStdioFromEnv(context.Background()); err != nil {
			fmt.Fprintln(os.Stderr, err)
			os.Exit(1)
		}
		return
	}
	if len(os.Args) > 1 && os.Args[1] == "exec" {
		os.Exit(runHeadlessExec(os.Args[2:]))
	}
	// 1. Declare standard CLI flags
	enableRouter := flag.Bool("enable-router", false, "Enable dynamic LLM router classification (default: false)")
	timeoutSec := flag.Int("timeout", 360, "Timeout in seconds for API communications")
	maxMsgs := flag.Int("max-messages", 64, "Maximum conversation turns before trimming")
	disableEscalationFlag := flag.Bool("no-escalation", false, "Disable automatic model tier escalation")
	resumeFlag := flag.Bool("resume", false, "Interactive menu to select and resume a previous session")
	sandboxFlag := flag.Bool("sandbox", false, "Contain shell subprocesses in the OS sandbox")
	sandboxNoNetworkFlag := flag.Bool("sandbox-no-network", false, "Disable network access for sandboxed shell subprocesses")
	dialectFlag := flag.String("dialect", "", "Model API dialect: openai (default) or anthropic")
	orchestratorFlag := flag.Bool("orchestrator", false, "Start in Fusion orchestrator mode using the configured Fusion providers")

	// 2. Discover available MCP servers and register dynamic --mcp-<name> flags BEFORE flag.Parse()
	mcpManager := mcp.NewManager()
	mcpFlags := make(map[string]*bool)
	serverNames := mcpManager.GetAvailableServerNames()

	for _, name := range serverNames {
		flagName := "mcp-" + name
		mcpFlags[name] = flag.Bool(flagName, false, fmt.Sprintf("Enable %s MCP connector", name))
	}

	// 3. Parse all flags in a single pass
	flag.Parse()

	// 4. Collect enabled MCP servers
	enabledMCPs := make(map[string]bool)
	for name, flagPtr := range mcpFlags {
		if *flagPtr {
			enabledMCPs[name] = true
		}
	}

	modelsCfg, err := config.LoadModelsConfig()
	if err != nil {
		fmt.Printf("\033[33m[Warning] Models config error: %v. Using defaults.\033[0m\n", err)
	}
	dialect, err := config.ResolveDialect(*dialectFlag, modelsCfg)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Invalid model dialect: %v\n", err)
		os.Exit(2)
	}
	sandboxConfig, err := config.ResolveShellSandboxConfig(*sandboxFlag, *sandboxNoNetworkFlag)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Invalid shell sandbox configuration: %v\n", err)
		os.Exit(2)
	}
	projectRoot, rootErr := os.Getwd()
	if rootErr != nil && sandboxConfig.Enabled {
		fmt.Fprintf(os.Stderr, "Could not resolve workspace root: %v\n", rootErr)
		os.Exit(1)
	}
	if rootErr != nil {
		projectRoot = ""
	}
	shellSandbox, err := newShellSandbox(sandboxConfig, projectRoot)
	if err != nil {
		fmt.Fprintf(os.Stderr, "Could not initialize shell sandbox: %v\n", err)
		os.Exit(1)
	}

	client := agent.NewConfiguredHTTPClient(*timeoutSec)
	defaultLLMClient := agent.NewDefaultLLMClient(client, agent.GetBaseURL())
	llmClient := types.LLMClient(defaultLLMClient)
	if dialect == config.DialectAnthropic {
		anthropicClient, err := agent.NewAnthropicLLMClient(client, agent.GetBaseURL(), strings.TrimSpace(os.Getenv("GOBOT_LLM_API_KEY")))
		if err != nil {
			fmt.Fprintf(os.Stderr, "Could not configure Anthropic model client: %v\n", err)
			os.Exit(1)
		}
		llmClient = anthropicClient
	}

	// Resolve every configured tier against the models this provider can actually
	// serve, so a single-model backend is used as-is instead of a Gemma-only tier.
	tiers, providerModels, err := resolveProviderTiers(client, modelsCfg)
	if err != nil {
		fmt.Printf("\033[31mError connecting to LLM server: %v\033[0m\n", err)
		os.Exit(1)
	}

	modelID := tiers.ActiveModel
	maxContextLength := tiers.ContextLength
	// With one model on the provider the only way to make the agent stronger after a
	// failure is to deepen that model's thinking, so track the levels it offers.
	reasoningState := agent.ReasoningStateForModel(modelID, providerModels)
	if err := applyReasoningEnvOverride(reasoningState); err != nil {
		fmt.Printf("\033[33m[Warning] %v\033[0m\n", err)
	}
	if modelsCfg != nil {
		if tiers.SingleModel {
			fmt.Printf("\033[36mℹ️ Provider %s serves 1 model [%s] (context %d). Router and tier escalation are disabled.\033[0m\n",
				agent.GetBaseURL(), modelID, maxContextLength)
		} else if tiers.RoutingModel == "" || tiers.ComplexModel == "" {
			fmt.Printf("\033[36mℹ️ Provider %s serves %d models; unavailable tiers are disabled.\033[0m\n",
				agent.GetBaseURL(), len(tiers.AvailableModels))
		}
	}
	if levels := reasoningState.Ladder(); len(levels) > 0 {
		fmt.Printf("\033[36mℹ️ Thinking levels for [%s]: %s (current: %s). Use /thinking <level> to change it.\033[0m\n",
			modelID, strings.Join(levels, ", "), reasoningState.CurrentEffort())
	}

	stdinReader := bufio.NewReader(os.Stdin)

	var sessionID string
	var sessionDir string
	var messages []types.Message

	baseSessionsDir := filepath.Join(".gobot", "sessions")

	if *resumeFlag {
		sessionID, sessionDir, messages = selectAndResumeSession(stdinReader, baseSessionsDir)
	}

	if sessionID == "" {
		sessionID = time.Now().Format("20060102_150405")
		sessionDir = filepath.Join(baseSessionsDir, sessionID)
		_ = os.MkdirAll(sessionDir, 0755)
	}
	historyWarningShown := false
	if err := configureTerminalHistory(projectRoot); err != nil {
		fmt.Printf("\033[33m[Warning] Could not configure input history: %v\033[0m\n", err)
		historyWarningShown = true
	}

	expStore, _ := experience.NewStore("")
	expInjector := experience.NewInjector(expStore)

	skillsLoader := skills.NewLoader()
	discoveredSkills, _ := skillsLoader.Discover()

	security := agent.NewSecurityGuard()
	registry := tools.NewRegistry()
	if shellSandbox != nil {
		tools.RegisterDefaultToolsWithSandbox(registry, shellSandbox)
	} else {
		tools.RegisterDefaultTools(registry)
	}
	tools.RegisterGitTools(registry)
	registry.Register(experience.NewTool(expStore))

	ruleRegistry := rules.NewRegistry()
	registry.Register(&tools.ReadLocalFileTool{RuleReg: ruleRegistry})

	mcpCount := mcpManager.LoadAndRegisterConnectors(registry, enabledMCPs)
	if mcpCount > 0 {
		fmt.Printf("\033[32m✔ Loaded %d external MCP tools\033[0m\n", mcpCount)
	} else {
		fmt.Println("ℹ️ Running in lightweight mode (All MCP servers detached).")
	}
	defer mcpManager.CloseAll()
	cliRuntime, err := newCLISessionRuntime(projectRoot, sessionID, sessionDir, maxContextLength)
	if err != nil {
		fmt.Printf("\033[31mError initializing session runtime: %v\033[0m\n", err)
		return
	}
	cliRuntime.registerTools(registry)
	if err := attachShellSandbox(cliRuntime.jobs, shellSandbox); err != nil {
		fmt.Fprintf(os.Stderr, "Could not configure shell job sandbox: %v\n", err)
		os.Exit(1)
	}
	inspector := &inspectCommands{
		workspace: projectRoot, sessionID: sessionID, model: modelID,
		context: maxContextLength, messages: &messages, registry: registry, sandbox: sandboxConfig,
	}
	cliRuntime.setInspector(inspector, os.Stdout)
	defer func() {
		if cliRuntime.jobs != nil {
			if err := cliRuntime.jobs.Close(); err != nil {
				fmt.Printf("\033[33mCould not close session jobs: %v\033[0m\n", err)
			}
		}
	}()

	// Advisory micro-model safety bouncer. It is interactive-only: headless stays
	// fail-closed. A confident NO lets the guard skip the human prompt for a call
	// it already classified as dangerous; any YES/uncertainty/timeout/absent route
	// still prompts. The guard remains the sole authority. A dedicated client is
	// used so bouncer traffic never inherits the main client's timeout mutations.
	if safetyRoute, safetyErr := agent.ResolveAuxRoute(modelsCfg, config.AuxSafety, defaultLLMClient, modelID, nil, 15); safetyErr != nil {
		fmt.Printf("\033[33m[Warning] Safety bouncer route unavailable: %v. Dangerous calls will always prompt.\033[0m\n", safetyErr)
	} else if safetyRoute.Slot == string(config.AuxSafety) {
		security.SetSafetyBouncer(agent.NewSafetyBouncer(safetyRoute, func() string {
			return latestUserGoal(messages)
		}, cliRuntime.metrics))
		fmt.Printf("\033[36mℹ️ Micro-model safety bouncer enabled [%s]. A confident NO auto-runs a dangerous call; YES or any uncertainty still prompts you.\033[0m\n", safetyRoute.ModelID)
	}

	promptManager := prompts.NewManager(filepath.Join(".gobot", "prompts"))
	sessionPromptPath, _ := promptManager.CreateSessionPrompt(sessionDir)
	fusionMode := newFusionSession(projectRoot, sessionID, sessionDir, registry, modelsCfg, *timeoutSec, *maxMsgs, promptManager)
	if sandboxConfig.Enabled {
		fusionMode.shellSandbox = &sandboxConfig
	}
	fusionCommand := fusionToolCommand(fusionMode)
	fusionCommand.on = func() error {
		mode := security.GetMode()
		if mode != agent.ModeAuto {
			selected := mode
			fusionMode.workerMode = &selected
		} else {
			fusionMode.workerMode = nil
		}
		return fusionMode.enable()
	}
	inspector.fusion = fusionCommand
	inspector.syncFusion = fusionMode.apply
	if orchestratorRequested(*orchestratorFlag) {
		if mode := security.GetMode(); mode != agent.ModeAuto {
			fusionMode.workerMode = &mode
		}
		if err := fusionMode.enable(); err != nil {
			fmt.Fprintf(os.Stderr, "Orchestrator mode: %v\n", err)
			fmt.Fprintln(os.Stderr, "Configure GOBOT_FUSION_ORCHESTRATOR_* and GOBOT_FUSION_WORKER_* (or GOBOT_FUSION_ORCHESTRATOR_ACP_COMMAND) before enabling orchestrator mode.")
			os.Exit(1)
		}
		fmt.Println("🧠 Orchestrator mode enabled: this session plans and delegates; workers cannot delegate further.")
	}

	ctxManager := gobotCtx.NewContextManager(*maxMsgs, maxContextLength, client, agent.GetBaseURL(), promptManager)
	fmt.Println("==================================================")
	fmt.Printf("✔ Connection:   %s 📦 Active Model: \033[1m%s\033[1m Context: \033[1m%d\033[0m Dialect: %s\n", agent.GetBaseURL(), modelID, maxContextLength, dialect)
	fmt.Printf("🛠️  Active Tools: \033[1m%d Registered (%d MCP Tools)\033[0m\n", len(registry.GetDefinitions()), mcpCount)
	fmt.Printf("🧱 %s\n", formatShellSandboxStatus(sandboxConfig))
	if modelsCfg != nil {
		fmt.Printf("🤖 %s\n", modelsCfg.AgentSandbox.Describe())
	}
	fmt.Printf("💻 Skills:       %d Loaded | 📜 Session: \033[36m%s\033[0m (%d msgs)\n", len(discoveredSkills), sessionID, len(messages))
	fmt.Println("--------------------------------------------------")
	fmt.Println("⚡ Modes Available (Press Shift-Tab to switch):")
	fmt.Println(" ⚡ AUTO MODE      - Auto-approves safe tools; prompts for dangerous commands. ✏️  ACCEPT EDITS  - Auto-approves file edits")
	fmt.Println(" 🔍 PLAN MODE (RO) - Read-Only mode; blocks/prompts for any mutative edits.    🛡️  MANUAL MODE   - Prompts for authorization on every single operation")
	fmt.Println(" ↑/↓ history | Ctrl+R search | Ctrl+J newline | Enter submit | Ctrl+A/E start/end | Ctrl+W/U/K edit line | Ctrl+C cancels active turn")
	fmt.Println(" ✏️  Ctrl+G edits the current draft | /edit [text] edits a draft | /copy [code] copies the last answer | /last shows the last tool result")
	fmt.Println("==================================================")

	projectInstructions := loadProjectInstructions()
	claudeRulesContext := loadClaudeRules()
	nestedPromptsContext := promptManager.DiscoverNestedPrompts()
	skillsContext := skillsLoader.BuildSkillsContext(discoveredSkills)

	dynamicSystemPrompt, err := promptManager.LoadSessionPrompt(sessionPromptPath)
	if err != nil {
		dynamicSystemPrompt = "You are an autonomous local developer agent."
	}
	fullSystemContent := dynamicSystemPrompt + projectInstructions + claudeRulesContext + nestedPromptsContext + skillsContext

	// Ensure system message is initialized or refreshed with current environment rules
	if len(messages) == 0 {
		messages = append(messages, types.Message{Role: "system", Content: fullSystemContent})
	} else {
		// Update system prompt for resumed session without losing user/assistant turn history
		messages[0] = types.Message{Role: "system", Content: fullSystemContent}

		// -------- ADD THIS BLOCK HERE --------
		// If resuming, print a clean replay of the recent history for context
		if *resumeFlag {
			agent.PrintSessionResumePreview(messages, 8)
		}
		// -------------------------------------
	}

	// Pre-warm model synchronously so cold load completes BEFORE prompt input
	if *enableRouter && modelsCfg != nil && modelsCfg.RoutingModel != "" {
		agent.EnsureModelPrewarmed(client, agent.GetBaseURL(), modelsCfg.RoutingModel, messages[0])
	}
	agent.EnsureModelPrewarmed(client, agent.GetBaseURL(), modelID, messages[0])

	var nextInputDraft string
	var deferredInputs []string
	// newLoopContext is the single builder for every interactive-loop turn. It
	// captures the stable session dependencies and reads their current values at
	// call time; the per-turn ModelID pointer, PromptManager, and escalation
	// toggle are passed explicitly so each call site keeps its exact semantics.
	newLoopContext := func(modelIDPtr *string, pm *prompts.Manager, disableEscalation bool) *agent.LoopContext {
		return &agent.LoopContext{
			HTTPClient:        client,
			LLMClient:         llmClient,
			ModelID:           modelIDPtr,
			Registry:          registry,
			Security:          security,
			CtxManager:        ctxManager,
			PromptManager:     pm,
			Messages:          &messages,
			MaxContextLength:  maxContextLength,
			ModelsConfig:      modelsCfg,
			SessionDir:        sessionDir,
			SessionID:         sessionID,
			DisableEscalation: disableEscalation,
			Reasoning:         reasoningState,
		}
	}
	for {
		var activeLoop agent.AgentLoop
		if security.GetMode() == agent.ModePlan {
			activeLoop = agent.NewPlanExecuteLoop(10)
		} else {
			activeLoop = agent.NewHierarchicalLoop(10, 6)
		}

		fmt.Printf("\033[1m%s > \033[0m", security.GetMode().Emoji())

		var input string
		fromDeferred := false
		if len(deferredInputs) > 0 {
			input, deferredInputs, nextInputDraft, fromDeferred = popDeferredInput(deferredInputs, nextInputDraft)
			fmt.Printf("%s\n", input)
		} else {
			input, err = readInputWithInitial(stdinReader, security, nextInputDraft)
			nextInputDraft = ""
		}
		if err != nil {
			if errors.Is(err, io.EOF) {
				fmt.Println("\nSession terminated. Goodbye!")
				break
			}
			fmt.Println("\nSession terminated. Goodbye!")
			break
		}
		if strings.TrimSpace(input) == "" {
			continue
		}
		if !fromDeferred {
			if err := rememberTerminalInput(input); err != nil {
				if !historyWarningShown {
					fmt.Printf("\033[33m[Warning] Could not save input history: %v\033[0m\n", err)
					historyWarningShown = true
				}
			}
		}

		disableEscalationState := *disableEscalationFlag
		commandInput := strings.TrimSpace(input)
		inspector.model = modelID
		inspector.context = maxContextLength
		if handled, inspectErr := inspector.handleInput(input, os.Stdout); handled {
			if inspectErr != nil {
				fmt.Printf("\033[31mCommand error: %v\033[0m\n", inspectErr)
			}
			continue
		}

		// --- SLASH COMMAND DISPATCHER ---
		if strings.HasPrefix(commandInput, "/") {
			parts := strings.Fields(commandInput)
			cmd := strings.ToLower(parts[0])
			if handled, branchErr := dispatchBranchCommand(commandInput, branchCommandHandlers{
				fork: func(label string) error {
					fork, forkErr := forkSession(context.Background(), baseSessionsDir, sessionDir, label, messages)
					if forkErr != nil {
						return fmt.Errorf("could not fork session: %w", forkErr)
					}
					copyMessages, cloneErr := cloneCanonicalMessages(messages)
					if cloneErr != nil {
						return fmt.Errorf("could not load fork history: %w", cloneErr)
					}
					if err := cliRuntime.switchToFork(projectRoot, fork, registry, inspector, os.Stdout); err != nil {
						return fmt.Errorf("could not switch to fork: %w", err)
					}
					sessionID, sessionDir, messages = fork.ID, fork.Dir, copyMessages
					if fusionErr := fusionMode.bindSession(sessionID, sessionDir); fusionErr != nil {
						fmt.Printf("\033[33mFusion mode is off in the fork: %v\033[0m\n", fusionErr)
					}
					sessionPromptPath = filepath.Join(sessionDir, "system_prompt.md")
					inspector.messages = &messages
					inspector.sessionID = sessionID
					fmt.Printf("\033[32mForked session %s (%s).\033[0m\n", sessionID, fork.Label)
					return nil
				},
				worktree: func(path string, options WorktreeOptions) error {
					created, err := createGitWorktree(context.Background(), projectRoot, path, options)
					if err != nil {
						return fmt.Errorf("could not create worktree: %w", err)
					}
					fmt.Printf("\033[32mWorktree created at %s\033[0m\n", created.Path)
					if created.Detached {
						fmt.Println("Branch: detached HEAD")
					} else {
						fmt.Printf("Branch: %s\n", created.Branch)
					}
					fmt.Printf("Change directory with: cd %q\n", created.Path)
					return nil
				},
			}); handled {
				if branchErr != nil {
					fmt.Printf("\033[31mCommand error: %v\033[0m\n", branchErr)
				}
				continue
			}

			if cmd == "/edit" {
				if !isTerminalFD(int(os.Stdin.Fd())) || !isTerminalFD(int(os.Stdout.Fd())) {
					fmt.Println("\033[33m/edit requires an interactive terminal; this input was not submitted.\033[0m")
					continue
				}
				initial := commandArgument(input, commandInput)
				updated, editErr := editDraft(initial)
				nextInputDraft = updated
				if editErr != nil {
					fmt.Printf("\033[31mCould not open editor: %v\033[0m\n", editErr)
					continue
				}
				fmt.Println("\033[32mDraft loaded for review. Press Enter to submit or edit it further.\033[0m")
				continue
			}

			if cmd == "/help" {
				fmt.Println("Ctrl+G edits the current draft. /edit [text] opens the editor and returns a draft for review; both require an interactive terminal.")
				fmt.Println("/copy [code] copies the latest assistant answer or its last fenced code block. /last pages the complete latest tool result.")
				fmt.Println("/diff, /context, /status inspect the current session. /pin @path[:L1-L2], /unpin, /pins manage context references.")
				fmt.Println("/fusion on|off|status enables explicit Fusion orchestration, disables it, or reports provider/task status. /orchestrator is its alias.")
				fmt.Println("/cache reports actual prompt-cache reuse and whether the request prefix stayed stable.")
				fmt.Println("/tools [full|compact|enable NAME|list], /fork [label], /worktree <path> [branch] or /worktree <path> --new <branch].")
				fmt.Println("Up/Down: history | Ctrl+R: search | Ctrl+J: newline | Enter: submit | Ctrl+A/E: start/end | Ctrl+W/U/K: edit line")
				fmt.Println("During a turn, submitted text is queued at the next completed tool batch. Ctrl+C cancels the current turn and keeps its history.")
				continue
			}

			if cmd == "/copy" {
				answer, copyErr := lastAssistantAnswer(messages)
				if copyErr == nil && len(parts) > 1 {
					if strings.EqualFold(parts[1], "code") && len(parts) == 2 {
						answer, copyErr = lastFencedCodeBlock(answer)
					} else {
						copyErr = fmt.Errorf("usage: /copy [code]")
					}
				}
				if copyErr == nil {
					copyErr = copyToClipboard(answer)
				}
				if copyErr != nil {
					fmt.Printf("\033[31mCould not copy answer: %v\033[0m\n", copyErr)
				} else {
					fmt.Println("\033[32mCopied the last assistant answer.\033[0m")
				}
				continue
			}

			if cmd == "/last" {
				if len(parts) != 1 {
					fmt.Println("\033[33mUsage: /last\033[0m")
					continue
				}
				interactiveTTY := isTerminalFD(int(os.Stdin.Fd())) && isTerminalFD(int(os.Stdout.Fd()))
				if err := showLastToolResult(messages, sessionDir, os.Stdout, os.Getenv("PAGER"), interactiveTTY); err != nil {
					fmt.Printf("\033[31mCould not display last tool result: %v\033[0m\n", err)
				}
				continue
			}

			if cmd == "/model" {
				if len(parts) > 1 && modelsCfg != nil {
					switch strings.ToLower(parts[1]) {
					case "routing":
						if modelsCfg.RoutingModel == "" {
							fmt.Printf("\033[33m[Warning] No routing model is available on this provider.\033[0m\n\n")
							continue
						}
						modelID = modelsCfg.RoutingModel
						reasoningState = agent.ReasoningStateForModel(modelID, providerModels)
						client.Timeout = 60 * time.Second
						fmt.Printf("\033[32m✔ Active model set to Routing Tier: %s\033[0m\n\n", modelID)
						continue
					case "default":
						modelID = modelsCfg.DefaultLocalModel
						reasoningState = agent.ReasoningStateForModel(modelID, providerModels)
						client.Timeout = 420 * time.Second
						fmt.Printf("\033[32m✔ Active model set to Default Local Tier: %s\033[0m\n\n", modelID)
						continue
					case "complex":
						if modelsCfg.ComplexLocalModel == "" {
							fmt.Printf("\033[33m[Warning] No escalation model is available on this provider.\033[0m\n\n")
							continue
						}
						modelID = modelsCfg.ComplexLocalModel
						reasoningState = agent.ReasoningStateForModel(modelID, providerModels)
						client.Timeout = 1200 * time.Second
						fmt.Printf("\033[32m✔ Active model set to Complex Local Tier: %s\033[0m\n\n", modelID)
						continue
					}
				}
				if models, changed := handleModelCommand(client, &modelID, &maxContextLength, ctxManager, stdinReader); models != nil {
					// Refresh provider metadata so the thinking ladder reflects the
					// selected model, and scale the request timeout to its context.
					providerModels = models
					reasoningState = agent.ReasoningStateForModel(modelID, providerModels)
					if changed {
						client.Timeout = requestTimeoutForContext(maxContextLength)
					}
				}
				fmt.Println()
				continue
			}

			if cmd == "/thinking" || cmd == "/reasoning" {
				ladder := reasoningState.Ladder()
				if len(parts) < 2 {
					fmt.Printf("Current thinking level: %s\nAvailable: %s\n\n",
						reasoningState.CurrentEffort(), strings.Join(ladder, ", "))
					continue
				}
				level := strings.ToLower(strings.TrimSpace(parts[1]))
				if level == "list" || level == "help" {
					if len(ladder) == 0 {
						fmt.Printf("\033[33m[Warning] [%s] does not expose thinking levels.\033[0m\n\n", modelID)
					} else {
						fmt.Printf("Available thinking levels: %s (current: %s)\n\n",
							strings.Join(ladder, ", "), reasoningState.CurrentEffort())
					}
					continue
				}
				if reasoningState.SetEffort(level) {
					fmt.Printf("\033[32m✔ Thinking level set to [%s]\033[0m\n\n", level)
				} else {
					fmt.Printf("\033[33m[Warning] [%s] does not support thinking level %q. Available: %s\033[0m\n\n",
						modelID, level, strings.Join(ladder, ", "))
				}
				continue
			}

			if cmd == "/no-escalation" || cmd == "/escalation" {
				if len(parts) > 1 {
					switch strings.ToLower(parts[1]) {
					case "on", "true", "enable":
						disableEscalationState = false
					case "off", "false", "disable":
						disableEscalationState = true
					}
				} else {
					disableEscalationState = !disableEscalationState
				}
				status := "DISABLED"
				if !disableEscalationState {
					status = "ENABLED"
				}
				fmt.Printf("\033[32m✔ Model Tier Escalation is now %s\033[0m\n\n", status)
				continue
			}

			if cmd == "/undo" {
				handleUndoCommand()
				fmt.Println()
				continue
			}

			if cmd == "/claude" || cmd == "/external" {
				taskPrompt := strings.TrimSpace(strings.TrimPrefix(commandInput, parts[0]))
				if taskPrompt == "" {
					fmt.Println("\033[33m💡 Usage: /claude <complex task prompt>\033[0m")
					continue
				}

				dynamicSystemPrompt, _ := promptManager.LoadSessionPrompt(sessionPromptPath)
				memoryContext := expInjector.BuildMemoryContext(taskPrompt)
				fullSystemContent := dynamicSystemPrompt + projectInstructions + claudeRulesContext + nestedPromptsContext + skillsContext + memoryContext

				loopCtx := newLoopContext(&modelID, promptManager, disableEscalationState)
				if err := cliRuntime.attach(loopCtx); err != nil {
					fmt.Printf("\033[31mCould not initialize session runtime: %v\033[0m\n", err)
					continue
				}

				handleExternalDelegation(modelsCfg, security, promptManager, fullSystemContent, taskPrompt, loopCtx)
				fusionMode.release(loopCtx)
				fmt.Println()
				continue
			}

			if cmd == "/claude-plan" {
				taskPrompt := strings.TrimSpace(strings.TrimPrefix(commandInput, parts[0]))
				if taskPrompt == "" {
					fmt.Println("\033[33m💡 Usage: /claude-plan <feature or architectural prompt>\033[0m")
					continue
				}

				dynamicSystemPrompt, _ := promptManager.LoadSessionPrompt(sessionPromptPath)
				memoryContext := expInjector.BuildMemoryContext(taskPrompt)
				fullSystemContent := dynamicSystemPrompt + projectInstructions + claudeRulesContext + nestedPromptsContext + skillsContext + memoryContext

				handleClaudePlanCommand(modelsCfg, security, promptManager, fullSystemContent, taskPrompt)
				fmt.Println()
				continue
			}

			if cmd == "/plan" {
				arg := strings.TrimSpace(strings.TrimPrefix(commandInput, parts[0]))
				shouldRun := handlePlanCommand(security, promptManager, arg)
				if !shouldRun {
					fmt.Println()
					continue
				}
				input = arg
			}

			if cmd == "/run-tasks" {
				loopCtx := newLoopContext(&modelID, promptManager, disableEscalationState)
				if err := cliRuntime.attach(loopCtx); err != nil {
					fmt.Printf("\033[31mCould not initialize session runtime: %v\033[0m\n", err)
					continue
				}
				handleRunTasksCommand(context.Background(), loopCtx)
				fusionMode.release(loopCtx)
				fmt.Println()
				continue
			}

			if cmd == "/init" {
				initLLMClient := agent.NewDefaultLLMClient(&http.Client{Timeout: 15 * time.Minute}, agent.GetBaseURL())
				initHooks := agent.NewHookRunner(projectRoot, sessionDir, security)
				handleInitCommand(context.Background(), initLLMClient, modelID, registry, security, ctxManager, &messages, maxContextLength, types.RequestIdentity{SessionID: sessionID}, initHooks)
				fmt.Println()
				continue
			}

			if cmd == "/review" {
				arg := strings.TrimSpace(strings.TrimPrefix(commandInput, parts[0]))
				handleReviewCommand(
					context.Background(),
					llmClient,
					modelID,
					security,
					promptManager,
					arg,
					maxContextLength,
					types.RequestIdentity{SessionID: sessionID},
				)
				fmt.Println()
				continue
			}

			if cmd == "/btw" {
				query := strings.TrimSpace(commandInput[len("/btw"):])
				if query == "" {
					fmt.Println("\n\033[33m💡 Usage: /btw <your question>\033[0m")
					continue
				}
				dynamicSystemPrompt, _ := promptManager.LoadSessionPrompt(sessionPromptPath)
				memoryContext := expInjector.BuildMemoryContext(query)
				fullSystemContent := dynamicSystemPrompt + projectInstructions + claudeRulesContext + nestedPromptsContext + skillsContext + memoryContext

				handleBtwCommand(context.Background(), llmClient, modelID, security, messages, fullSystemContent, query, maxContextLength, types.RequestIdentity{SessionID: sessionID})
				fmt.Println()
				continue
			}

			var matchedSkill *skills.Skill
			for _, s := range discoveredSkills {
				if "/"+strings.ToLower(s.Name) == cmd {
					matchedSkill = &s
					break
				}
			}

			if matchedSkill != nil {
				args := strings.TrimSpace(strings.TrimPrefix(commandInput, parts[0]))
				fmt.Printf("\033[35m⚡ Executing Skill: /%s [%s]\033[0m\n", matchedSkill.Name, matchedSkill.FilePath)
				skillPrompt := buildSkillInvocationPrompt(matchedSkill, args)

				messages = append(messages, types.Message{Role: "user", Content: skillPrompt})

				loopCtx := newLoopContext(&modelID, nil, disableEscalationState)
				if err := cliRuntime.attach(loopCtx); err != nil {
					fmt.Printf("\033[31mCould not initialize session runtime: %v\033[0m\n", err)
					continue
				}

				loopErr, pending := runInteractiveTask(fusionMode.loopFor(activeLoop), loopCtx, stdinReader, security, cliRuntime.controller)
				fusionMode.release(loopCtx)
				deferredInputs = append(deferredInputs, pending...)
				if draft := cliRuntime.controller.TakeDraft(); draft != "" {
					nextInputDraft = draft
				}
				if loopErr != nil {
					fmt.Printf("\033[31mSkill Execution Error: %v\033[0m\n\n", loopErr)
				}
				continue
			}
		}

		if tryDirectExecutionWithSandbox(input, security, shellSandbox) {
			fmt.Println()
			continue
		}

		// UserPromptSubmit hook: fires when a real prompt (not a slash command)
		// is submitted, before routing or the model. A block stops the turn;
		// additionalContext is injected into the user turn below.
		promptHooks := agent.NewHookRunner(projectRoot, sessionDir, security)
		promptResult, promptHookErr := promptHooks.RunUserPromptSubmit(context.Background(), input, sessionID)
		if promptHookErr != nil {
			fmt.Printf("\033[31mUserPromptSubmit hook error: %v\033[0m\n", promptHookErr)
			continue
		}
		if promptResult.SystemMessage != "" {
			fmt.Printf("\033[36m%s\033[0m\n", promptResult.SystemMessage)
		}
		if promptResult.Blocked {
			reason := promptResult.BlockReason
			if reason == "" {
				reason = "prompt blocked by UserPromptSubmit hook"
			}
			fmt.Printf("\033[33m⚠️ Prompt not submitted: %s\033[0m\n", reason)
			continue
		}

		targetModelID := modelID

		if *enableRouter && modelsCfg != nil && modelsCfg.RoutingModel != "" && !fusionMode.orchestratorMode() {
			var routeDecision RouteDecision
			var routeReason string

			if decision, ok := fastPathCheck(input); ok {
				routeDecision = decision
				routeReason = "Fast-path: Single-file edit / code explanation / basic script detected"
			} else {
				stopSpinner := startSpinner("Evaluating prompt route with Router Model", security.GetMode().Emoji(), messages, maxContextLength)
				result := classifyWithRouter(context.Background(), llmClient, modelsCfg, input, types.RequestIdentity{SessionID: sessionID})
				stopSpinner()

				routeDecision = result.Route
				routeReason = result.Reason
			}

			switch routeDecision {
			case RouteClaude:
				fmt.Printf("\033[35m🎯 [Router Decision] -> Claude Code Delegate | Reason: %s\033[0m\n", routeReason)

				dynamicSystemPrompt, _ := promptManager.LoadSessionPrompt(sessionPromptPath)
				memoryContext := expInjector.BuildMemoryContext(input)
				fullSystemContent := dynamicSystemPrompt + projectInstructions + claudeRulesContext + nestedPromptsContext + skillsContext + memoryContext

				loopCtx := newLoopContext(&modelID, promptManager, disableEscalationState)
				if err := cliRuntime.attach(loopCtx); err != nil {
					fmt.Printf("\033[31mCould not initialize session runtime: %v\033[0m\n", err)
					continue
				}

				handleExternalDelegation(modelsCfg, security, promptManager, fullSystemContent, input, loopCtx)
				fusionMode.release(loopCtx)
				fmt.Println()
				continue

			case RouteComplex:
				targetModelID = modelsCfg.ComplexLocalModel
				if targetModelID == "" {
					targetModelID = modelsCfg.DefaultLocalModel
				}
				fmt.Printf("\033[35m🎯 [Router Decision] -> Complex Local Model [%s] | Reason: %s\033[0m\n", targetModelID, routeReason)

			case RouteDefault:
				fallthrough
			default:
				targetModelID = modelsCfg.DefaultLocalModel
				fmt.Printf("\033[35m🎯 [Router Decision] -> Default Local Model [%s] | Reason: %s\033[0m\n", targetModelID, routeReason)
			}
		}

		var userTurnContent strings.Builder
		userTurnContent.WriteString(input)
		memoryContext := expInjector.BuildMemoryContext(input)
		if memoryContext != "" {
			userTurnContent.WriteString("\n\n--- DYNAMIC CONTEXT (TAIL) ---")
			userTurnContent.WriteString(fmt.Sprintf("\n[RELEVANT MEMORY CONTEXT]:\n%s", memoryContext))
		}
		if promptResult.AdditionalContext != "" {
			userTurnContent.WriteString("\n\n--- HOOK CONTEXT (UserPromptSubmit) ---")
			userTurnContent.WriteString(fmt.Sprintf("\n%s", promptResult.AdditionalContext))
		}

		messages = append(messages, types.Message{
			Role:    "user",
			Content: userTurnContent.String(),
		})

		loopCtx := newLoopContext(&targetModelID, nil, disableEscalationState)
		if err := cliRuntime.attach(loopCtx); err != nil {
			fmt.Printf("\033[31mCould not initialize session runtime: %v\033[0m\n", err)
			continue
		}

		loopErr, pending := runInteractiveTask(fusionMode.loopFor(activeLoop), loopCtx, stdinReader, security, cliRuntime.controller)
		fusionMode.release(loopCtx)
		deferredInputs = append(deferredInputs, pending...)
		if draft := cliRuntime.controller.TakeDraft(); draft != "" {
			nextInputDraft = draft
		}
		if loopErr != nil {
			fmt.Printf("\033[31mLoop Execution Error: %v\033[0m\n\n", loopErr)
		}
	}
}

// latestUserGoal returns the most recent user request text, stripped of the
// injected dynamic-context tail, for the advisory safety bouncer prompt.
func latestUserGoal(messages []types.Message) string {
	for i := len(messages) - 1; i >= 0; i-- {
		if messages[i].Role != "user" {
			continue
		}
		content := messages[i].Content
		if idx := strings.Index(content, "--- DYNAMIC CONTEXT (TAIL) ---"); idx >= 0 {
			content = content[:idx]
		}
		return strings.TrimSpace(content)
	}
	return ""
}
