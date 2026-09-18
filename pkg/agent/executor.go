package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"gobot/pkg/events"
	"gobot/pkg/types"
)

const maxToolOutputBytes = 6000 // ~1,500 tokens

func truncateAndOffloadToolOutput(toolName string, output string) string {
	if len(output) <= maxToolOutputBytes {
		return output
	}

	// 1. Offload raw output to disk
	logsDir := filepath.Join(".gobot", "logs")
	_ = os.MkdirAll(logsDir, 0755)
	logPath := filepath.Join(logsDir, "last_tool_output.log")
	_ = os.WriteFile(logPath, []byte(output), 0644)

	// 2. Extract Head (first 25 lines) and Tail (last 35 lines)
	lines := strings.Split(output, "\n")
	headLines := 25
	tailLines := 35

	if len(lines) <= headLines+tailLines {
		return output
	}

	head := strings.Join(lines[:headLines], "\n")
	tail := strings.Join(lines[len(lines)-tailLines:], "\n")

	truncatedBytes := len(output) - (len(head) + len(tail))

	return fmt.Sprintf(
		"[TOOL OUTPUT TRUNCATED - Showing first %d lines and last %d lines]:\n%s\n\n"+
			"--- [%d bytes truncated. Full log saved to %s] ---\n\n%s",
		headLines, tailLines, head, truncatedBytes, logPath, tail,
	)
}

// ExecuteToolCall validates security permissions, creates workspace checkpoints, and executes a requested tool call
func ExecuteToolCall(ctx context.Context, lctx *LoopContext, toolCall types.ToolCall) string {
	toolName := toolCall.Function.Name
	rawArgs := RepairToolCallArguments(toolCall.Function.Arguments)
	detail := extractToolDetail(toolName, json.RawMessage(rawArgs))

	fmt.Printf("\033[36m⚡ Executing Tool: %s\033[0m\n", toolName)

	tool := lctx.Registry.Get(toolName)
	if tool == nil {
		return fmt.Sprintf("Error: Tool '%s' is not registered.", toolName)
	}

	// 1. Authorize execution via SecurityGuard
	if allowed, err := lctx.Security.AuthorizeExecution(toolName, tool.IsDangerous, detail); !allowed {
		fmt.Printf("\033[31m⛔ Security Guard Blocked Tool [%s]: %v\033[0m\n", toolName, err)
		return fmt.Sprintf("Error: Execution of tool '%s' was blocked by security policy.", toolName)
	}

	// 2. Create git stash checkpoint BEFORE mutative execution (Change 4)
	if tool.IsDangerous {
		CreateWorkspaceCheckpoint(toolName)
	}

	// 3. Emit Tool Call Event to stream JSON / headless listeners
	if lctx.Emitter != nil {
		lctx.Emitter.Emit(events.EventToolCall, map[string]any{
			"tool_id":   toolCall.ID,
			"tool_name": toolCall.Function.Name,
			"arguments": toolCall.Function.Arguments,
		})
	}

	// 4. Execute tool
	toolResult, err := lctx.Registry.Execute(ctx, toolName, json.RawMessage(rawArgs))

	// 5. Emit Tool Result Event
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

	// 6. Truncate large output and offload to disk before returning to LLM (Change 1)
	return truncateAndOffloadToolOutput(toolName, toolResult)
}
