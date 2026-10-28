package agent

import (
	"context"
	"net/http"
	"strings"

	"gobot/pkg/config"
	gobotCtx "gobot/pkg/context"
	"gobot/pkg/events"
	"gobot/pkg/prompts"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

// LoopContext holds all dependencies required for an agent execution turn
type LoopContext struct {
	HTTPClient       *http.Client
	LLMClient        types.LLMClient
	ModelID          *string
	Registry         *tools.Registry
	Security         *SecurityGuard
	CtxManager       *gobotCtx.ContextManager
	CompactionCount  int
	PromptManager    *prompts.Manager
	Messages         *[]types.Message
	MaxContextLength int
	ModelsConfig     *config.ModelsConfig
	SessionDir       string          // Path to active .sessions/<id> directory
	SessionID        string          // Stable identifier shared by every request in this session
	UserID           string          // Optional caller identity propagated to the model server
	Emitter          *events.Emitter // Stream-JSON event emitter for headless mode
	// OnDelta receives display-safe model content and reasoning while a worker
	// response is being generated. Planner requests deliberately leave it unset.
	OnDelta           func(types.StreamDelta)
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
	// Fusion is set only while the session is explicitly acting as an
	// orchestrator. Worker contexts must leave it nil.
	Fusion *FusionRuntime
	Role   AgentRole
}

// streamDeltaCapture keeps the exact text already shown by a streaming UI so
// a failed/incomplete response can be retained in history without ever parsing
// it as a tool call.
type streamDeltaCapture struct {
	content   strings.Builder
	reasoning strings.Builder
}

func (c *streamDeltaCapture) onDelta(forward func(types.StreamDelta)) func(types.StreamDelta) {
	if forward == nil {
		return nil
	}
	return func(delta types.StreamDelta) {
		c.content.WriteString(delta.Content)
		c.reasoning.WriteString(delta.Reasoning)
		forward(delta)
	}
}

func (c *streamDeltaCapture) message() (types.Message, bool) {
	if c.content.Len() == 0 && c.reasoning.Len() == 0 {
		return types.Message{}, false
	}
	return types.Message{Role: "assistant", Content: c.content.String(), ReasoningContent: c.reasoning.String()}, true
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
