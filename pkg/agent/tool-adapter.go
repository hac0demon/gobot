package agent

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"time"

	"gobot/pkg/config"
	gobotTools "gobot/pkg/tools"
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
	profile := config.ProfileForModel(modelID)
	switch profile.ToolProtocol {
	case "gemma":
		return &GemmaAdapter{}
	case "hermes":
		return &HermesAdapter{}
	case "oss":
		return &Oss20bAdapter{}
	case "qwen":
		return &QwenAdapter{}
	}
	return &OpenAIAdapter{}
}

// ParseToolCallsForRequest uses tool schemas when the selected adapter supports
// schema-aware parsing. Structured API tool_calls should remain authoritative;
// callers use this only to recover calls encoded in message content.
func ParseToolCallsForRequest(adapter ToolAdapter, content string, definitions []gobotTools.ToolDefinition) ([]types.ToolCall, string) {
	if schemaAdapter, ok := adapter.(interface {
		ParseToolCallsWithSchemas(string, map[string]json.RawMessage) ([]types.ToolCall, string)
	}); ok {
		schemas := make(map[string]json.RawMessage, len(definitions))
		for _, definition := range definitions {
			name := definition.Function.Name
			if name == "" || definition.Function.Parameters == nil {
				continue
			}
			encoded, err := json.Marshal(definition.Function.Parameters)
			if err == nil && json.Valid(encoded) {
				schemas[name] = encoded
			}
		}
		return schemaAdapter.ParseToolCallsWithSchemas(content, schemas)
	}
	return adapter.ParseToolCalls(content)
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
	// Structured calls arrive through the API's tool_calls field. Text content,
	// including JSON examples and shell snippets, never becomes executable.
	return nil, content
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
- Format: <|tool_call>call:tool_name{key:<|"|>string<|"|>, count:2, enabled:true, items:[...], options:{...}}<tool_call|>
- String values use <|"|> delimiters. Arrays, objects, numbers, booleans, and null use JSON-like literals.
- NEVER use markdown JSON blocks (` + "```" + `json) for tool calls.
- Use <|"|> to wrap all string values. DO NOT use standard quotes or backticks.`
}

func (a *GemmaAdapter) ParseToolCalls(content string) ([]types.ToolCall, string) {
	return ParseGemmaToolCalls(content)
}

func (a *GemmaAdapter) PrepareMessagesForRequest(messages []types.Message) []types.Message {
	return messages
}

// HermesAdapter handles Mellum's explicitly tagged JSON tool call protocol.
type HermesAdapter struct{}

func (a *HermesAdapter) SystemPromptInstructions() string {
	return `### Tool Calling Format (Mellum / Hermes)
- Invoke tools only with <tool_call>{"name":"tool_name","arguments":{"key":"value"}}</tool_call>.
- Keep reasoning in the separate reasoning channel when available. Do not use bare JSON or shell examples as tool calls.`
}
func (a *HermesAdapter) ParseToolCalls(content string) ([]types.ToolCall, string) {
	return ParseHermesToolCalls(content)
}
func (a *HermesAdapter) PrepareMessagesForRequest(messages []types.Message) []types.Message {
	return messages
}

// QwenAdapter handles the native XML-like function/parameter format used by
// Qwen3.6, Qwen3.7, and Qwen3.8 model templates.
type QwenAdapter struct{}

func (a *QwenAdapter) SystemPromptInstructions() string {
	return `### Tool Calling Format (Qwen Native XML)
- Invoke tools only with the exact nested format below; do not use JSON, Hermes tags, Markdown fences, or suffix text after a call:
<tool_call>
<function=tool_name>
<parameter=parameter_name>
value
</parameter>
</function>
</tool_call>
- Put each argument in its own <parameter=name> block. Required parameters must be included.
- Preserve literal strings and multiline file content exactly between the parameter tags. Use JSON literals only for schema-typed numbers, booleans, arrays, objects, or null.
- Never turn examples, fenced snippets, or reasoning into tool calls. Put optional reasoning before the call.`
}

func (a *QwenAdapter) ParseToolCalls(content string) ([]types.ToolCall, string) {
	return ParseQwenToolCalls(content)
}

func (a *QwenAdapter) ParseToolCallsWithSchemas(content string, schemas map[string]json.RawMessage) ([]types.ToolCall, string) {
	return ParseQwenToolCallsWithSchemas(content, schemas)
}

func (a *QwenAdapter) PrepareMessagesForRequest(messages []types.Message) []types.Message {
	return messages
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
		return nil, content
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
	return messages
}

// ----------------------------------------------------------------------
// SHARED UTILITIES
// ----------------------------------------------------------------------

// PrepareMessagesForRequest preserves canonical assistant/tool role history.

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
		endIdx := strings.Index(sysContent[startIdx+len(startMarker):], endMarker)
		if endIdx != -1 {
			blockEnd := startIdx + len(startMarker) + endIdx + len(endMarker)
			sysContent = sysContent[:startIdx] + sysContent[blockEnd:]
		}
	}

	// Append the new rules
	newBlock := fmt.Sprintf("\n\n%s\n%s\n%s\n", startMarker, adapter.SystemPromptInstructions(), endMarker)
	(*messages)[0].Content = strings.TrimSpace(sysContent) + newBlock
}
