package agent

import (
	"context"
	"encoding/json"
	"fmt"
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

	result, err := lctx.Registry.Execute(ctx, toolName, json.RawMessage(rawArgs))
	if err != nil {
		fmt.Printf("\033[31m❌ Tool Error [%s]: %v\033[0m\n", toolName, err)
		return fmt.Sprintf("Tool '%s' execution failed with error: %v", toolName, err)
	}

	return result
}
