package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"gobot/pkg/events"
	"gobot/pkg/types"
)

// ExecuteToolCall validates security permissions and executes a requested tool call
func ExecuteToolCall(ctx context.Context, lctx *LoopContext, toolCall types.ToolCall) string {
	toolName := toolCall.Function.Name
	rawArgs := RepairToolCallArguments(toolCall.Function.Arguments)
	detail := extractToolDetail(toolName, json.RawMessage(rawArgs))

	fmt.Printf("\033[36m⚡ Executing Tool: %s\033[0m\n", toolName)

	tool, registered := lctx.Registry.Get(toolName)
	if !registered {
		return fmt.Sprintf("Error: Tool '%s' is not registered.", toolName)
	}

	if allowed, err := lctx.Security.AuthorizeExecution(toolName, tool.IsDangerous(), detail); !allowed {
		fmt.Printf("\033[31m⛔ Security Guard Blocked Tool [%s]: %v\033[0m\n", toolName, err)
		return fmt.Sprintf("Error: Execution of tool '%s' was blocked by security policy.", toolName)
	}

	if lctx.Emitter != nil {
		lctx.Emitter.Emit(events.EventToolCall, map[string]any{
			"tool_id":   toolCall.ID,
			"tool_name": toolCall.Function.Name,
			"arguments": toolCall.Function.Arguments,
		})
	}

	toolResult, err := lctx.Registry.Execute(ctx, toolName, json.RawMessage(rawArgs))
	if lctx.Emitter != nil {
		lctx.Emitter.Emit(events.EventToolResult, map[string]any{
			"tool_id":   toolCall.ID,
			"tool_name": toolCall.Function.Name,
			"result":    toolResult,
			"error":     err != nil,
		})
	}
	if err != nil {
		fmt.Printf("\033[31m❌ Tool Error [%s]: %v\033[0m\n", toolName, err)
		return fmt.Sprintf("Tool '%s' execution failed with error: %v", toolName, err)
	}

	return toolResult
}
