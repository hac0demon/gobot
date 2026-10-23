package agent

import (
	"context"
	"net/http"

	"gobot/pkg/config"
	gobotCtx "gobot/pkg/context"
	"gobot/pkg/events"
	"gobot/pkg/prompts"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

// LoopContext holds all dependencies required for an agent execution turn
type LoopContext struct {
	HTTPClient        *http.Client
	LLMClient         types.LLMClient
	ModelID           *string
	Registry          *tools.Registry
	Security          *SecurityGuard
	CtxManager        *gobotCtx.ContextManager
	CompactionCount   int
	PromptManager     *prompts.Manager
	Messages          *[]types.Message
	MaxContextLength  int
	ModelsConfig      *config.ModelsConfig
	SessionDir        string          // Path to active .sessions/<id> directory
	SessionID         string          // Stable identifier shared by every request in this session
	UserID            string          // Optional caller identity propagated to the model server
	Emitter           *events.Emitter // Stream-JSON event emitter for headless mode
	DisableEscalation bool
	TaskState         *TaskStateStore
	PendingQuestion   *QuestionRequest
	Hooks             *HookRunner
	ContextState      *SessionContextState
	SkipTaskLifecycle bool
	Metrics           *SessionMetrics
	ToolProfile       tools.ToolProfile
	EnabledTools      []string
	ToolProfileState  *tools.ToolProfileState
	AtSafePoint       func(context.Context, *LoopContext) error
}

// AgentLoop defines the execution strategy for model-tool interactions
type AgentLoop interface {
	Run(ctx context.Context, loopCtx *LoopContext) error
}

func (lctx *LoopContext) safePoint(ctx context.Context) error {
	if lctx == nil || lctx.AtSafePoint == nil {
		return nil
	}
	return lctx.AtSafePoint(ctx, lctx)
}
