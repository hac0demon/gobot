package agent

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"time"

	"gobot/pkg/types"
)

// ToolAdapter defines how a specific model interacts with tools
type ToolAdapter interface {
	SystemPromptInstructions() string
	ParseToolCalls(msgContent string) ([]types.ToolCall, string)
}

// GetToolAdapter is the factory that returns the correct adapter for the active model
func GetToolAdapter(modelID string) ToolAdapter {
	if strings.Contains(strings.ToLower(modelID), "gemma") {
		return &GemmaAdapter{}
	}
	return &OpenAIAdapter{}
}

// ----------------------------------------------------------------------
// OPENAI ADAPTER (Standard JSON format)
// ----------------------------------------------------------------------
type OpenAIAdapter struct{}

func (a *OpenAIAdapter) SystemPromptInstructions() string {
	return `### Tool Calling Format (JSON)
- **Native JSON Schema Only**: ALWAYS invoke tools using standard JSON function call objects.
- **Strict JSON Parameters**: Ensure all function parameters pass valid JSON keys and string values.
- Keys MUST be in double quotes. String values MUST be wrapped in double quotes with properly escaped newlines (\n) and internal quotes (\").`
}

func (a *OpenAIAdapter) ParseToolCalls(content string) ([]types.ToolCall, string) {
	var calls []types.ToolCall

	// 1. Extreme Fallback: Greedy JSON Extraction
	start := strings.Index(content, "{")
	end := strings.LastIndex(content, "}")

	if start != -1 && end != -1 && end > start {
		rawJson := content[start : end+1]
		rawJson = strings.ReplaceAll(rawJson, "\u00a0", " ")
		rawJson = strings.ReplaceAll(rawJson, "“", "\"")
		rawJson = strings.ReplaceAll(rawJson, "”", "\"")

		toolName := ""
		if regexp.MustCompile(`(?i)"pattern"\s*:`).MatchString(rawJson) && regexp.MustCompile(`(?i)"replacement"\s*:`).MatchString(rawJson) {
			toolName = "modify_file_regex"
		} else if regexp.MustCompile(`(?i)"action"\s*:`).MatchString(rawJson) && regexp.MustCompile(`(?i)"filepath"\s*:`).MatchString(rawJson) {
			toolName = "code_editor"
		} else if regexp.MustCompile(`(?i)"command"\s*:`).MatchString(rawJson) {
			toolName = "run_terminal_command"
		} else if regexp.MustCompile(`(?i)"files"\s*:`).MatchString(rawJson) {
			toolName = "batch_write_files"
		} else if regexp.MustCompile(`(?i)"query"\s*:`).MatchString(rawJson) {
			toolName = "search_grep"
		}

		if toolName != "" {
			rawJson = RepairToolCallArguments(rawJson)
			calls = append(calls, types.ToolCall{
				ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
				Type:     "function",
				Function: types.ToolCallFunction{Name: toolName, Arguments: rawJson},
			})
			return calls, "" // Erase content if JSON was found
		}
	}

	return catchNakedBash(content)
}

// ----------------------------------------------------------------------
// GEMMA ADAPTER (Native Fine-Tuned Format)
// ----------------------------------------------------------------------
type GemmaAdapter struct{}

func (a *GemmaAdapter) SystemPromptInstructions() string {
	return `### Tool Calling Format (Gemma Native)
- ALWAYS use your native Gemma tool calling format.
- Format: <|tool_call|>call:tool_name{key:<|"|>value<|"|>}
- Example: <|tool_call|>call:code_editor{action:<|"|>write<|"|>,filepath:<|"|>main.go<|"|>,content:<|"|>package main<|"|>}
- NEVER use markdown JSON blocks (` + "```" + `json) for tool calls.
- Use <|"|> to wrap all string values. DO NOT use standard quotes or backticks.`
}

func (a *GemmaAdapter) ParseToolCalls(content string) ([]types.ToolCall, string) {
	var calls []types.ToolCall

	// Match <|tool_call|>call:tool_name{...}
	re := regexp.MustCompile(`(?s)<\|tool_call\|?>call:([a-zA-Z0-9_]+)\{(.*?)\}(?:<\|tool_call\|?>)?`)
	matches := re.FindAllStringSubmatch(content, -1)

	if len(matches) == 0 {
		// If Gemma hallucinated JSON instead of native format, gracefully fallback to OpenAI parser
		fallback := &OpenAIAdapter{}
		return fallback.ParseToolCalls(content)
	}

	for _, match := range matches {
		toolName := match[1]
		rawArgs := match[2]

		// Extract key:<|"|>value<|"|> or key:`value`
		argsMap := make(map[string]string)
		argRe := regexp.MustCompile(`(?s)([a-zA-Z0-9_]+):\s*(?:<\|"\|>|` + "`" + `)(.*?)(?:<\|"\|>|` + "`" + `)`)
		argMatches := argRe.FindAllStringSubmatch(rawArgs, -1)

		for _, argMatch := range argMatches {
			argsMap[argMatch[1]] = argMatch[2]
		}

		// Convert to standard JSON for the internal tool executors
		jsonBytes, _ := json.Marshal(argsMap)

		calls = append(calls, types.ToolCall{
			ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
			Type:     "function",
			Function: types.ToolCallFunction{Name: toolName, Arguments: string(jsonBytes)},
		})
	}

	newContent := re.ReplaceAllString(content, "")
	return calls, strings.TrimSpace(newContent)
}

// ----------------------------------------------------------------------
// SHARED UTILITIES
// ----------------------------------------------------------------------

// catchNakedBash preserves the logic that intercepts rogue 'grep' and 'cat' blocks
func catchNakedBash(content string) ([]types.ToolCall, string) {
	nakedBashRe := regexp.MustCompile("(?s)```(?:bash|sh|shell)?[\\s\u00a0]*(.*?)(?:```|$)")
	matches := nakedBashRe.FindAllStringSubmatch(content, -1)

	for _, m := range matches {
		if len(m) >= 2 {
			cmd := strings.TrimSpace(m[1])
			cmd = strings.TrimPrefix(cmd, "$")
			cmd = strings.TrimPrefix(cmd, ">")
			cmd = strings.TrimSpace(cmd)

			if strings.HasPrefix(cmd, "grep") || strings.HasPrefix(cmd, "ls") || strings.HasPrefix(cmd, "cat") || strings.HasPrefix(cmd, "find") || strings.HasPrefix(cmd, "bazel query") {
				argsJSON, _ := json.Marshal(map[string]string{"command": cmd})
				call := types.ToolCall{
					ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
					Type:     "function",
					Function: types.ToolCallFunction{Name: "run_terminal_command", Arguments: string(argsJSON)},
				}
				newContent := strings.TrimSpace(strings.Replace(content, m[0], "", 1))
				return []types.ToolCall{call}, newContent
			}
		}
	}
	return nil, content
}

// InjectAdapterInstructions dynamically injects the correct rules into the system prompt
func InjectAdapterInstructions(messages *[]types.Message, adapter ToolAdapter) {
	if len(*messages) == 0 || (*messages)[0].Role != "system" {
		return
	}

	sysContent := (*messages)[0].Content
	startMarker := "=== DYNAMIC MODEL-SPECIFIC TOOL RULES ==="
	endMarker := "========================================="

	// Strip out previously injected rules (if switching models mid-session)
	startIdx := strings.Index(sysContent, startMarker)
	if startIdx != -1 {
		endIdx := strings.Index(sysContent, endMarker)
		if endIdx != -1 {
			sysContent = sysContent[:startIdx] + sysContent[endIdx+len(endMarker):]
		}
	}

	// Append the new rules
	newBlock := fmt.Sprintf("\n\n%s\n%s\n%s\n", startMarker, adapter.SystemPromptInstructions(), endMarker)
	(*messages)[0].Content = strings.TrimSpace(sysContent) + newBlock
}
