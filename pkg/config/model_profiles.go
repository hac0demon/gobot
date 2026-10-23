package config

import "strings"

// ModelProfile describes protocol capabilities that must be selected explicitly
// for a model family; tool syntax is never inferred from arbitrary response text.
type ModelProfile struct {
	Name              string
	ToolProtocol      string
	SupportsThinking  bool
	ThinkingDefault   bool
	PreserveReasoning bool
}

var (
	OpenAIModelProfile = ModelProfile{Name: "openai", ToolProtocol: "openai", PreserveReasoning: true}
	GemmaModelProfile  = ModelProfile{Name: "gemma", ToolProtocol: "gemma", SupportsThinking: true, ThinkingDefault: false}
	MellumModelProfile = ModelProfile{Name: "mellum", ToolProtocol: "hermes", PreserveReasoning: true}
	OSSModelProfile    = ModelProfile{Name: "oss", ToolProtocol: "oss", PreserveReasoning: true}
)

// ProfileForModel resolves only recognized model families. Unknown IDs use the
// standard structured OpenAI-compatible protocol.
func ProfileForModel(modelID string) ModelProfile {
	id := strings.ToLower(modelID)
	switch {
	case strings.Contains(id, "mellum"):
		return MellumModelProfile
	case strings.Contains(id, "gemma"):
		return GemmaModelProfile
	case strings.Contains(id, "oss"):
		return OSSModelProfile
	default:
		return OpenAIModelProfile
	}
}
