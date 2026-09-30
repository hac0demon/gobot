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
	PrepareMessagesForRequest(messages []types.Message) []types.Message
}

// GetToolAdapter is the factory that returns the correct adapter for the active model
func GetToolAdapter(modelID string) ToolAdapter {
	modelIDLower := strings.ToLower(modelID)

	if strings.Contains(modelIDLower, "gemma") {
		return &GemmaAdapter{}
	} else if strings.Contains(modelIDLower, "oss") || strings.Contains(modelIDLower, "gpt-oss") {
		return &Oss20bAdapter{}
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

func (a *OpenAIAdapter) PrepareMessagesForRequest(messages []types.Message) []types.Message {
	// Native OpenAI models support 'role: "tool"' as-is
	return messages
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

	// DO NOT erase the native tool call string from content.
	// Keep it so the model remembers its history.
	return calls, strings.TrimSpace(content)
}

func (a *GemmaAdapter) PrepareMessagesForRequest(messages []types.Message) []types.Message {
	return convertToolMessagesToUser(messages)
}

// ----------------------------------------------------------------------
// OSS-20B ADAPTER (Native Broadcom/OSS Format)
// ----------------------------------------------------------------------
type Oss20bAdapter struct{}

func (a *Oss20bAdapter) SystemPromptInstructions() string {
	return `### Tool Calling Format (Native OSS)
- ALWAYS use your native tool calling format for tools.
- Do NOT use standard markdown JSON blocks.
- Put your reasoning in an analysis block first: analysis<|message|>reasoning here<|end|>
- Format your tool execution EXACTLY like this: <|start|>assistant to=functions.tool_name <|constrain|>json<|message|>{"key": "value"}`
}

func (a *Oss20bAdapter) ParseToolCalls(content string) ([]types.ToolCall, string) {
	var calls []types.ToolCall

	// 1. Match the <|start|> tool block
	// e.g., <|start|>assistantcommentary to=functions.search_grep <|constrain|>json<|message|>{"path":""}
	re := regexp.MustCompile(`(?s)<\|start\|>.*?to=functions\.([a-zA-Z0-9_]+).*?<\|message\|>\s*(\{.*?\})`)
	matches := re.FindAllStringSubmatch(content, -1)

	if len(matches) == 0 {
		// Fallback if it hallucinated normal JSON
		fallback := &OpenAIAdapter{}
		return fallback.ParseToolCalls(content)
	}

	for _, match := range matches {
		toolName := match[1]
		rawArgs := match[2]

		calls = append(calls, types.ToolCall{
			ID:       fmt.Sprintf("call_%d", time.Now().UnixNano()),
			Type:     "function",
			Function: types.ToolCallFunction{Name: toolName, Arguments: rawArgs},
		})
	}

	// 2. Strip the analysis blocks so they don't spam the terminal,
	// but PRESERVE the tool call strings so the model remembers its history!
	analysisRe := regexp.MustCompile(`(?s)analysis<\|message\|>.*?<\|end\|>`)
	cleanedContent := analysisRe.ReplaceAllString(content, "")

	return calls, strings.TrimSpace(cleanedContent)
}

func (a *Oss20bAdapter) PrepareMessagesForRequest(messages []types.Message) []types.Message {
	return convertToolMessagesToUser(messages)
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

// Helper function to sanitize text-based tool adapter history for Jinja templates
func convertToolMessagesToUser(messages []types.Message) []types.Message {
	sanitized := make([]types.Message, len(messages))
	for i, msg := range messages {
		cp := msg
		if cp.Role == "tool" {
			// Convert tool response role to 'user' so Jinja templates accept it
			cp.Role = "user"
			if cp.Name != "" {
				cp.Content = fmt.Sprintf("[TOOL RESULT (%s)]:\n%s", cp.Name, cp.Content)
			} else {
				cp.Content = fmt.Sprintf("[TOOL RESULT]:\n%s", cp.Content)
			}
			cp.ToolCallID = ""
		} else if cp.Role == "assistant" {
			// Clear native tool_calls slice on outgoing text payload
			cp.ToolCalls = nil
		}
		sanitized[i] = cp
	}
	return sanitized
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
