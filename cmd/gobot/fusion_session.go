package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"path/filepath"
	"strings"

	"gobot/pkg/acp"
	"gobot/pkg/agent"
	"gobot/pkg/config"
	gobotCtx "gobot/pkg/context"
	"gobot/pkg/prompts"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

type fusionOrchestrator interface {
	LLMClient() types.LLMClient
	Model() string
	ContextLength() int
	Label() string
}

type fusionOrchestratorFactory func(*http.Client, config.FusionEndpointConfig) (fusionOrchestrator, error)

type httpFusionOrchestrator struct {
	client  types.LLMClient
	model   string
	context int
	label   string
}

func (p *httpFusionOrchestrator) LLMClient() types.LLMClient { return p.client }
func (p *httpFusionOrchestrator) Model() string              { return p.model }
func (p *httpFusionOrchestrator) ContextLength() int         { return p.context }
func (p *httpFusionOrchestrator) Label() string              { return p.label }

func newHTTPFusionOrchestrator(client *http.Client, endpoint config.FusionEndpointConfig) (fusionOrchestrator, error) {
	provider, err := agent.NewDialectLLMClient(client, endpoint.Endpoint, endpoint.APIKey, endpoint.Dialect)
	if err != nil {
		return nil, err
	}
	return &httpFusionOrchestrator{client: provider, model: endpoint.Model, context: endpoint.ContextLength, label: endpoint.Endpoint}, nil
}

type fusionLoopDefaults struct {
	llmClient         types.LLMClient
	modelID           *string
	fusionModelID     *string
	maxContextLength  int
	contextManager    *gobotCtx.ContextManager
	disableEscalation bool
}

type fusionSession struct {
	workspace      string
	sessionID      string
	sessionDir     string
	registry       *tools.Registry
	modelsConfig   *config.ModelsConfig
	timeoutSeconds int
	maxMessages    int
	promptManager  *prompts.Manager
	configLoader   func() (*config.FusionProviderConfig, error)
	orchestratorFn fusionOrchestratorFactory
	workerMode     *agent.OperatingMode
	shellSandbox   *config.ShellSandboxConfig

	config        *config.FusionProviderConfig
	orchestrator  fusionOrchestrator
	acpCommand    *acp.Command
	workerRuntime *agent.FusionRuntime
	enabled       bool
	defaults      map[*agent.LoopContext]fusionLoopDefaults
}

func newFusionSession(workspace, sessionID, sessionDir string, registry *tools.Registry, modelsConfig *config.ModelsConfig, timeoutSeconds, maxMessages int, promptManager *prompts.Manager) *fusionSession {
	return &fusionSession{
		workspace: workspace, sessionID: sessionID, sessionDir: sessionDir, registry: registry,
		modelsConfig: modelsConfig, timeoutSeconds: timeoutSeconds, maxMessages: maxMessages,
		promptManager: promptManager, configLoader: config.LoadFusionProviderConfigFromEnv,
		orchestratorFn: newHTTPFusionOrchestrator, defaults: make(map[*agent.LoopContext]fusionLoopDefaults),
	}
}

func (s *fusionSession) isEnabled() bool { return s != nil && s.enabled }

func (s *fusionSession) enable() error {
	if s == nil {
		return fmt.Errorf("Fusion mode is unavailable")
	}
	if s.enabled {
		return nil
	}
	if err := s.configure(); err != nil {
		return err
	}
	if s.registry == nil {
		return fmt.Errorf("Fusion tool registry is unavailable")
	}
	s.registry.Register(agent.NewFusionDelegateTool(s.workerRuntime))
	s.enabled = true
	return nil
}

func (s *fusionSession) configure() error {
	if s.configLoader == nil {
		return fmt.Errorf("Fusion provider configuration is unavailable")
	}
	cfg, err := s.configLoader()
	if err != nil {
		return err
	}
	if cfg == nil {
		return fmt.Errorf("Fusion providers are not configured")
	}
	if cfg.Worker.Endpoint == "" || cfg.Worker.Model == "" || cfg.Worker.ContextLength <= 0 {
		return fmt.Errorf("Fusion worker endpoint, model, and context length are required")
	}
	command, acpConfigured, err := loadFusionACPCommand()
	if err != nil {
		return err
	}
	if command != nil && s.modelsConfig != nil {
		path, args, applied := s.modelsConfig.AgentSandbox.WrapCommand(command.Path, command.Args)
		command = &acp.Command{Path: path, Args: args}
		if applied {
			fmt.Printf("🤖 Delegated agents run under %s\n", s.modelsConfig.AgentSandbox.Describe())
		}
	}
	var orchestrator fusionOrchestrator
	if acpConfigured {
		if cfg.Orchestrator.Endpoint != "" || cfg.Orchestrator.Model != "" || cfg.Orchestrator.ContextLength > 0 {
			return fmt.Errorf("configure either the HTTP orchestrator or ACP command, not both")
		}
		if !fusionACPCommandAvailable(command) {
			return fmt.Errorf("configured ACP orchestrator command %q was not found; install/configure the adapter or unset %s", command.Path, fusionACPCommandEnv)
		}
	} else {
		if cfg.Orchestrator.Endpoint == "" || cfg.Orchestrator.Model == "" || cfg.Orchestrator.ContextLength <= 0 {
			return fmt.Errorf("Fusion orchestrator endpoint, model, and context length are required (or configure %s)", fusionACPCommandEnv)
		}
		client := agent.NewConfiguredHTTPClient(s.timeoutSeconds)
		orchestrator, err = s.orchestratorFn(client, cfg.Orchestrator)
		if err != nil {
			return fmt.Errorf("configure Fusion orchestrator: %w", err)
		}
	}
	factory := agent.FusionWorkerFactoryFunc(func(ctx context.Context, task agent.FusionTask) (*agent.FusionWorker, error) {
		workerClient := agent.NewConfiguredHTTPClient(s.timeoutSeconds)
		provider, err := agent.NewDialectLLMClient(workerClient, cfg.Worker.Endpoint, cfg.Worker.APIKey, cfg.Worker.Dialect)
		if err != nil {
			return nil, fmt.Errorf("configure Fusion worker provider: %w", err)
		}
		workerID := s.sessionID + "_fusion_" + task.ID
		workerDir := filepath.Join(s.sessionDir, "fusion", task.ID)
		workerPrompt := fmt.Sprintf("[USER GOAL]\n%s\n\n[SUBTASK]\n%s", task.OriginalGoal, task.Prompt)
		workerSandbox := []config.ShellSandboxConfig(nil)
		if s.shellSandbox != nil {
			workerSandbox = append(workerSandbox, *s.shellSandbox)
		}
		workerContext, jobs, err := newHeadlessLoopContextAt(
			workerID, workerDir, workerPrompt, cfg.Worker.Model, cfg.Worker.ContextLength,
			s.modelsConfig, workerClient, provider, nil, "auto", true, workerSandbox...,
		)
		if err != nil {
			return nil, err
		}
		workerContext.CtxManager = gobotCtx.NewContextManager(s.maxMessages, cfg.Worker.ContextLength, workerClient, cfg.Worker.Endpoint, workerContext.PromptManager)
		workerContext.DisableEscalation = true
		return &agent.FusionWorker{
			Loop: agent.NewReActLoop(10), Context: workerContext,
			Close: jobs.Close,
		}, nil
	})
	workerRuntime, err := agent.NewFusionRuntime(agent.FusionRuntimeConfig{Factory: factory, WorkerMode: s.workerMode})
	if err != nil {
		return fmt.Errorf("initialize Fusion worker runtime: %w", err)
	}
	s.config, s.orchestrator, s.acpCommand, s.workerRuntime = cfg, orchestrator, command, workerRuntime
	return nil
}

func (s *fusionSession) disable() error {
	if s == nil {
		return fmt.Errorf("Fusion mode is unavailable")
	}
	s.enabled = false
	return nil
}

func (s *fusionSession) bindSession(sessionID, sessionDir string) error {
	if s == nil {
		return nil
	}
	wasEnabled := s.enabled
	s.sessionID, s.sessionDir = sessionID, sessionDir
	s.enabled = false
	s.config, s.orchestrator, s.acpCommand, s.workerRuntime = nil, nil, nil, nil
	s.defaults = make(map[*agent.LoopContext]fusionLoopDefaults)
	if wasEnabled {
		return s.enable()
	}
	return nil
}

func (s *fusionSession) apply(loopCtx *agent.LoopContext) {
	if s == nil || loopCtx == nil {
		return
	}
	if s.enabled && s.workerRuntime != nil && (s.orchestrator != nil || s.acpCommand != nil) {
		defaults, ok := s.defaults[loopCtx]
		if !ok {
			fusionModel := ""
			if s.orchestrator != nil {
				fusionModel = s.orchestrator.Model()
			}
			defaults = fusionLoopDefaults{
				llmClient: loopCtx.LLMClient, modelID: loopCtx.ModelID, fusionModelID: &fusionModel,
				maxContextLength: loopCtx.MaxContextLength,
				contextManager:   loopCtx.CtxManager, disableEscalation: loopCtx.DisableEscalation,
			}
			s.defaults[loopCtx] = defaults
		}
		loopCtx.Fusion = s.workerRuntime
		loopCtx.Role = agent.RoleOrchestrator
		if s.orchestrator != nil {
			loopCtx.LLMClient = s.orchestrator.LLMClient()
		}
		if defaults.fusionModelID != nil && s.orchestrator != nil {
			*defaults.fusionModelID = s.orchestrator.Model()
			loopCtx.ModelID = defaults.fusionModelID
		}
		loopCtx.DisableEscalation = true
		if s.orchestrator != nil {
			loopCtx.MaxContextLength = s.orchestrator.ContextLength()
			loopCtx.CtxManager = gobotCtx.NewContextManager(s.maxMessages, s.orchestrator.ContextLength(), loopCtx.HTTPClient, s.orchestrator.Label(), loopCtx.PromptManager)
		}
		return
	}
	if defaults, ok := s.defaults[loopCtx]; ok {
		loopCtx.Fusion = nil
		loopCtx.Role = agent.RoleStandard
		loopCtx.LLMClient = defaults.llmClient
		loopCtx.ModelID = defaults.modelID
		loopCtx.MaxContextLength = defaults.maxContextLength
		loopCtx.CtxManager = defaults.contextManager
		loopCtx.DisableEscalation = defaults.disableEscalation
		delete(s.defaults, loopCtx)
	}
}

func (s *fusionSession) loopFor(fallback agent.AgentLoop) agent.AgentLoop {
	if s == nil || !s.enabled {
		return fallback
	}
	if s.acpCommand != nil {
		return &fusionACPAgentLoop{command: *s.acpCommand}
	}
	return agent.NewReActLoop(10)
}

func (s *fusionSession) release(loopCtx *agent.LoopContext) {
	if s != nil && loopCtx != nil {
		delete(s.defaults, loopCtx)
	}
}

func (s *fusionSession) status(out io.Writer) error {
	if out == nil {
		out = io.Discard
	}
	cfg := s.config
	if cfg == nil && s.configLoader != nil {
		loaded, err := s.configLoader()
		if err != nil {
			return err
		}
		cfg = loaded
	}
	type endpointStatus struct {
		Endpoint         string `json:"endpoint,omitempty"`
		Model            string `json:"model,omitempty"`
		ContextLength    int    `json:"context_length,omitempty"`
		APIKeyConfigured bool   `json:"api_key_configured"`
	}
	type status struct {
		Enabled          bool                       `json:"enabled"`
		Configured       bool                       `json:"configured"`
		OrchestratorMode string                     `json:"orchestrator_mode,omitempty"`
		ACPCommand       string                     `json:"acp_command,omitempty"`
		AgentSandbox     string                     `json:"agent_sandbox,omitempty"`
		Orchestrator     endpointStatus             `json:"orchestrator"`
		Worker           endpointStatus             `json:"worker"`
		Tasks            []agent.FusionTaskSnapshot `json:"tasks,omitempty"`
	}
	value := status{Enabled: s.enabled}
	if s.modelsConfig != nil {
		value.AgentSandbox = s.modelsConfig.AgentSandbox.Describe()
	}
	command, acpConfigured, err := loadFusionACPCommand()
	if err != nil {
		return err
	}
	if command != nil && s.modelsConfig != nil {
		path, args, applied := s.modelsConfig.AgentSandbox.WrapCommand(command.Path, command.Args)
		command = &acp.Command{Path: path, Args: args}
		_ = applied
	}
	if acpConfigured {
		value.OrchestratorMode = "acp"
		value.ACPCommand = command.Path
	} else if cfg != nil {
		value.OrchestratorMode = "http"
	}
	if cfg != nil {
		value.Orchestrator = endpointStatus{Endpoint: cfg.Orchestrator.Endpoint, Model: cfg.Orchestrator.Model, ContextLength: cfg.Orchestrator.ContextLength, APIKeyConfigured: cfg.Orchestrator.APIKey != ""}
		value.Worker = endpointStatus{Endpoint: cfg.Worker.Endpoint, Model: cfg.Worker.Model, ContextLength: cfg.Worker.ContextLength, APIKeyConfigured: cfg.Worker.APIKey != ""}
		workerConfigured := cfg.Worker.Endpoint != "" && cfg.Worker.Model != "" && cfg.Worker.ContextLength > 0
		if acpConfigured {
			value.Configured = command.Path != "" && workerConfigured
		} else {
			value.Configured = cfg.Orchestrator.Endpoint != "" && cfg.Orchestrator.Model != "" && cfg.Orchestrator.ContextLength > 0 && workerConfigured
		}
	}
	if s.workerRuntime != nil {
		value.Tasks = s.workerRuntime.Status()
	}
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	_, err = fmt.Fprintln(out, string(data))
	return err
}

func fusionToolCommand(s *fusionSession) *fusionCommand {
	return &fusionCommand{enabled: s.isEnabled, on: s.enable, off: s.disable, status: s.status}
}

func explicitFusionWorkerMode(mode string) *agent.OperatingMode {
	var value agent.OperatingMode
	switch strings.ToLower(strings.TrimSpace(mode)) {
	case "accept-edits":
		value = agent.ModeAcceptEdits
	case "plan":
		value = agent.ModePlan
	case "manual":
		value = agent.ModeManual
	default:
		return nil
	}
	return &value
}

func (s *fusionSession) orchestratorMode() bool { return s != nil && s.enabled }
