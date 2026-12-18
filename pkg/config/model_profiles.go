package config

import "strings"

// ModelProfile describes protocol capabilities that must be selected explicitly
// for a model family; tool syntax is never inferred from arbitrary response text.
type ModelProfile struct {
	Name                    string
	ToolProtocol            string
	SupportsThinking        bool
	ThinkingDefault         bool
	PreserveReasoning       bool
	PreserveThinkingDefault bool
	ReasoningEffortDefault  string
	ReasoningEfforts        []string
	DefaultTemperature      float64
	DefaultTopP             float64
	DefaultTopK             int
}

var (
	OpenAIModelProfile = ModelProfile{Name: "openai", ToolProtocol: "openai", PreserveReasoning: true}
	GemmaModelProfile  = ModelProfile{Name: "gemma", ToolProtocol: "gemma", SupportsThinking: true, ThinkingDefault: false}
	MellumModelProfile = ModelProfile{Name: "mellum", ToolProtocol: "hermes", PreserveReasoning: true}
	OSSModelProfile    = ModelProfile{Name: "oss", ToolProtocol: "oss", PreserveReasoning: true}
	// DeepSeek reasoning models expose thinking through the server's native
	// template controls. Tool calls stay structured OpenAI-style JSON on the
	// OpenAI-compatible route and become tool_use blocks on the Anthropic route.
	DeepSeekModelProfile = ModelProfile{
		Name: "deepseek", ToolProtocol: "openai", SupportsThinking: true, ThinkingDefault: true,
		PreserveReasoning: true, PreserveThinkingDefault: true,
		DefaultTemperature: 1, DefaultTopP: 0.95,
	}
	Qwen36ModelProfile = ModelProfile{
		Name: "qwen3.6", ToolProtocol: "qwen", SupportsThinking: true, ThinkingDefault: true,
		PreserveReasoning: true, PreserveThinkingDefault: false,
		DefaultTemperature: 0.6, DefaultTopP: 0.95, DefaultTopK: 20,
	}
	Qwen37ModelProfile = ModelProfile{
		Name: "qwen3.7", ToolProtocol: "qwen", SupportsThinking: true, ThinkingDefault: true,
		PreserveReasoning: true, PreserveThinkingDefault: false,
		DefaultTemperature: 0.6, DefaultTopP: 0.95, DefaultTopK: 20,
	}
	Qwen38ModelProfile = ModelProfile{
		Name: "qwen3.8", ToolProtocol: "qwen", SupportsThinking: true, ThinkingDefault: true,
		PreserveReasoning: true, PreserveThinkingDefault: true, ReasoningEffortDefault: "xhigh",
		ReasoningEfforts:   []string{"low", "medium", "xhigh"},
		DefaultTemperature: 1, DefaultTopP: 0.95, DefaultTopK: 20,
	}
)

// ProfileForModel resolves only recognized model families. Unknown IDs use the
// standard structured OpenAI-compatible protocol.
func ProfileForModel(modelID string) ModelProfile {
	id := strings.ToLower(modelID)
	if version := qwenVersion(id); version != "" {
		switch version {
		case "3.6":
			return Qwen36ModelProfile
		case "3.7":
			return Qwen37ModelProfile
		case "3.8":
			return Qwen38ModelProfile
		}
	}
	switch {
	case strings.Contains(id, "mellum"):
		return MellumModelProfile
	case strings.Contains(id, "gemma"):
		return GemmaModelProfile
	case strings.Contains(id, "oss"):
		return OSSModelProfile
	case strings.Contains(id, "deepseek"):
		return DeepSeekModelProfile
	default:
		return OpenAIModelProfile
	}
}

func qwenVersion(modelID string) string {
	for _, alias := range []struct{ version, marker string }{
		{"3.6", "qwen3.6"}, {"3.6", "qwen-3.6"}, {"3.6", "qwen_3.6"}, {"3.6", "qwen3_6"},
		{"3.7", "qwen3.7"}, {"3.7", "qwen-3.7"}, {"3.7", "qwen_3.7"}, {"3.7", "qwen3_7"},
		{"3.8", "qwen3.8"}, {"3.8", "qwen-3.8"}, {"3.8", "qwen_3.8"}, {"3.8", "qwen3_8"},
	} {
		for from := 0; ; {
			index := strings.Index(modelID[from:], alias.marker)
			if index < 0 {
				break
			}
			index += from
			end := index + len(alias.marker)
			leftOK := index == 0 || isModelIDSeparator(modelID[index-1])
			rightOK := end == len(modelID) || isModelIDSeparator(modelID[end])
			if leftOK && rightOK {
				return alias.version
			}
			from = end
		}
	}
	return ""
}

func isASCIIDigit(value byte) bool { return value >= '0' && value <= '9' }

func isModelIDSeparator(value byte) bool {
	return value == '-' || value == '_' || value == '/' || value == '.' || value == ':'
}
