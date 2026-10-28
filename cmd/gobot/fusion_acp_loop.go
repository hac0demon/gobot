package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"sync"

	"gobot/pkg/acp"
	"gobot/pkg/agent"
	"gobot/pkg/types"
)

const (
	fusionACPCommandEnv = "GOBOT_FUSION_ORCHESTRATOR_ACP_COMMAND"
	fusionACPArgsEnv    = "GOBOT_FUSION_ORCHESTRATOR_ACP_ARGS"
	maxFusionACPPrompt  = 1 << 20
)

type fusionACPAgentLoop struct {
	command    acp.Command
	mcpCommand acp.Command
}

func loadFusionACPCommand() (*acp.Command, bool, error) {
	path := strings.TrimSpace(os.Getenv(fusionACPCommandEnv))
	argsText := strings.TrimSpace(os.Getenv(fusionACPArgsEnv))
	if path == "" && argsText == "" {
		return nil, false, nil
	}
	if path == "" {
		return nil, true, fmt.Errorf("%s is required when ACP args are configured", fusionACPCommandEnv)
	}
	var args []string
	if argsText != "" {
		if err := json.Unmarshal([]byte(argsText), &args); err != nil {
			return nil, true, fmt.Errorf("%s must be a JSON string array: %w", fusionACPArgsEnv, err)
		}
	}
	return &acp.Command{Path: path, Args: args}, true, nil
}

func (l *fusionACPAgentLoop) Run(ctx context.Context, loopCtx *agent.LoopContext) error {
	if l == nil || strings.TrimSpace(l.command.Path) == "" {
		return errors.New("ACP orchestrator command is not configured")
	}
	if loopCtx == nil || loopCtx.Messages == nil || loopCtx.Fusion == nil || loopCtx.Role != agent.RoleOrchestrator {
		return errors.New("ACP orchestration requires an active Fusion session")
	}
	return agent.RunWithTaskLifecycle(ctx, loopCtx, func() error {
		return l.runACP(ctx, loopCtx)
	})
}

func (l *fusionACPAgentLoop) runACP(ctx context.Context, loopCtx *agent.LoopContext) (runErr error) {
	prompt, err := buildFusionACPPrompt(loopCtx)
	if err != nil {
		return err
	}
	var output strings.Builder
	var updateMu sync.Mutex
	chunkSeen := false
	acpSessionID := ""
	historySaved := false
	var bridge *acp.FusionBridge
	var bridgeCloseOnce sync.Once
	var bridgeCloseErr error
	closeBridge := func() error {
		if bridge != nil {
			bridgeCloseOnce.Do(func() { bridgeCloseErr = bridge.Close() })
		}
		return bridgeCloseErr
	}
	defer func() {
		if historySaved {
			return
		}
		updateMu.Lock()
		partial := strings.TrimSpace(output.String())
		updateMu.Unlock()
		if partial == "" {
			return
		}
		if err := persistFusionACPMessage(loopCtx, partial, "codex-acp:"+acpSessionID); err != nil {
			runErr = errors.Join(runErr, err)
		}
	}()
	var historyMu sync.Mutex
	bridge, err = acp.NewFusionBridge(ctx, func(callCtx context.Context, task string) (string, error) {
		return dispatchFusionACPTask(callCtx, loopCtx, task, &historyMu)
	})
	if err != nil {
		return fmt.Errorf("start private Fusion ACP bridge: %w", err)
	}
	defer func() {
		if err := closeBridge(); err != nil {
			runErr = errors.Join(runErr, fmt.Errorf("close Fusion ACP bridge: %w", err))
		}
	}()

	mcpCommand := l.mcpCommand
	if strings.TrimSpace(mcpCommand.Path) == "" {
		serverBinary, err := os.Executable()
		if err != nil {
			return fmt.Errorf("resolve Gobot executable for ACP bridge: %w", err)
		}
		mcpCommand = acp.Command{Path: serverBinary, Args: []string{"fusion-mcp"}}
	}
	servers := []acp.MCPServerConfig{bridge.MCPServerConfig("gobot-fusion", mcpCommand.Path, mcpCommand.Args)}
	client, err := acp.NewCommandClient(l.command, acp.ClientOptions{
		Stderr: os.Stderr,
		OnUpdate: func(update acp.SessionUpdate) {
			if update.Kind != "agent_message_chunk" && update.Kind != "agent_message" {
				return
			}
			if update.Text == "" {
				return
			}
			updateMu.Lock()
			if update.Kind == "agent_message" && chunkSeen {
				updateMu.Unlock()
				return
			}
			if update.Kind == "agent_message_chunk" {
				chunkSeen = true
			}
			output.WriteString(update.Text)
			updateMu.Unlock()
			if loopCtx.OnDelta != nil {
				loopCtx.OnDelta(types.StreamDelta{Content: update.Text})
			}
		},
		// No permission callback is installed. ACP permission requests therefore
		// fail closed, independently of the Gobot Fusion delegate tool.
	})
	if err != nil {
		return fmt.Errorf("start ACP orchestrator: %w", err)
	}
	defer client.Close()
	if err := client.Initialize(ctx); err != nil {
		return fmt.Errorf("initialize ACP orchestrator: %w", err)
	}
	workspace, err := os.Getwd()
	if err != nil {
		return fmt.Errorf("resolve ACP workspace: %w", err)
	}
	acpSession, err := client.NewSession(ctx, workspace, servers)
	if err != nil {
		return fmt.Errorf("create ACP orchestrator session: %w", err)
	}
	acpSessionID = acpSession.SessionID
	result, err := client.Prompt(ctx, acpSession.SessionID, prompt)
	if err != nil {
		return fmt.Errorf("run ACP orchestrator prompt: %w", err)
	}
	client.Close()
	if err := closeBridge(); err != nil {
		return fmt.Errorf("close Fusion ACP bridge: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	switch strings.ToLower(result.StopReason) {
	case "end_turn":
	case "cancelled", "canceled":
		return context.Canceled
	case "refusal":
		return &agent.LoopOutcomeError{State: agent.TaskBlocked, Err: errors.New("ACP orchestrator refused the request")}
	default:
		return fmt.Errorf("ACP orchestrator stopped without a complete turn (stop_reason=%q)", result.StopReason)
	}
	updateMu.Lock()
	answer := strings.TrimSpace(output.String())
	updateMu.Unlock()
	if answer == "" {
		return errors.New("ACP orchestrator completed without an assistant message")
	}
	if err := persistFusionACPMessage(loopCtx, answer, "codex-acp:"+acpSession.SessionID); err != nil {
		return err
	}
	historySaved = true
	return nil
}

func dispatchFusionACPTask(ctx context.Context, loopCtx *agent.LoopContext, task string, historyMu *sync.Mutex) (string, error) {
	if loopCtx == nil || loopCtx.Messages == nil {
		return "", errors.New("Fusion ACP parent history is unavailable")
	}
	if historyMu != nil {
		historyMu.Lock()
		defer historyMu.Unlock()
	}
	callID := types.NewRequestID()
	arguments, err := json.Marshal(map[string]string{"task": task})
	if err != nil {
		return "", err
	}
	call := types.ToolCall{
		ID: callID, Type: "function",
		Function: types.ToolCallFunction{Name: agent.FusionDelegateToolName, Arguments: string(arguments)},
	}
	*loopCtx.Messages = append(*loopCtx.Messages, types.Message{Role: "assistant", ToolCalls: []types.ToolCall{call}})
	outcome := agent.ExecuteToolCallWithOutcome(ctx, loopCtx, call)
	toolResult := outcome.Text
	if outcome.Err != nil && toolResult == "" {
		toolResult = outcome.Err.Error()
	}
	*loopCtx.Messages = append(*loopCtx.Messages, types.Message{Role: "tool", ToolCallID: callID, Content: toolResult})
	if loopCtx.SessionDir != "" {
		if err := agent.SaveSessionHistory(loopCtx.SessionDir, *loopCtx.Messages); err != nil {
			return toolResult, fmt.Errorf("persist ACP Fusion tool result: %w", err)
		}
	}
	if outcome.Err != nil {
		return toolResult, outcome.Err
	}
	if outcome.Status != agent.ToolStatusSuccess {
		return toolResult, fmt.Errorf("Fusion delegation failed: %s", outcome.Status)
	}
	return toolResult, nil
}

func persistFusionACPMessage(loopCtx *agent.LoopContext, content string, name ...string) error {
	message := types.Message{Role: "assistant", Name: "codex-acp", Content: content}
	if len(name) > 0 && name[0] != "" {
		message.Name = name[0]
	}
	*loopCtx.Messages = append(*loopCtx.Messages, message)
	if loopCtx.SessionDir != "" {
		if err := agent.SaveSessionHistory(loopCtx.SessionDir, *loopCtx.Messages); err != nil {
			*loopCtx.Messages = (*loopCtx.Messages)[:len(*loopCtx.Messages)-1]
			return fmt.Errorf("persist ACP orchestrator response: %w", err)
		}
	}
	return nil
}

func buildFusionACPPrompt(loopCtx *agent.LoopContext) (string, error) {
	var prompt strings.Builder
	prompt.WriteString("You are Gobot's explicitly selected ACP orchestrator. Coordinate the user's request and delegate implementation work through the `fusion_delegate` MCP tool. Review each worker result, then return a concise answer. The tool delegates to an isolated Gobot worker with its own local tools and security policy.\n\n[SESSION CONVERSATION]\n")
	for _, message := range *loopCtx.Messages {
		if message.Role == "system" && strings.TrimSpace(message.Content) == "" {
			continue
		}
		if message.Content == "" && len(message.ToolCalls) == 0 {
			continue
		}
		prompt.WriteString("\n[")
		prompt.WriteString(message.Role)
		prompt.WriteString("]\n")
		prompt.WriteString(message.Content)
		if len(message.ToolCalls) > 0 {
			prompt.WriteString("\n[Previous tool calls: ")
			for i, call := range message.ToolCalls {
				if i > 0 {
					prompt.WriteString(", ")
				}
				prompt.WriteString(call.Function.Name)
			}
			prompt.WriteString("]")
		}
		if prompt.Len() > maxFusionACPPrompt {
			return "", fmt.Errorf("ACP orchestration context exceeds %d bytes", maxFusionACPPrompt)
		}
	}
	return prompt.String(), nil
}

func fusionACPCommandAvailable(command *acp.Command) bool {
	if command == nil || strings.TrimSpace(command.Path) == "" {
		return false
	}
	if filepath.IsAbs(command.Path) || strings.ContainsRune(command.Path, os.PathSeparator) {
		_, err := os.Stat(command.Path)
		return err == nil
	}
	_, err := exec.LookPath(command.Path)
	return err == nil
}
