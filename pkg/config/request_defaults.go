package config

import "gobot/pkg/types"

// ApplyRequestProfileDefaults fills unset sampling and thinking options from a
// recognized model profile. Explicit chat_template_kwargs take precedence over
// profile defaults when the matching top-level request field is unset.
func ApplyRequestProfileDefaults(req types.ChatRequest) types.ChatRequest {
	profile := ProfileForModel(req.Model)
	kwargs := cloneStringAnyMap(req.ChatTemplateKwargs)
	if req.TopP == nil && profile.DefaultTopP > 0 {
		value := profile.DefaultTopP
		req.TopP = &value
	}
	if req.TopK == nil && profile.DefaultTopK > 0 {
		value := profile.DefaultTopK
		req.TopK = &value
	}
	if req.Thinking == nil && profile.SupportsThinking {
		if value, ok := kwargs["enable_thinking"].(bool); ok {
			req.Thinking = &value
		} else {
			value := profile.ThinkingDefault
			req.Thinking = &value
		}
	}
	if req.PreserveThinking == nil && profile.SupportsThinking {
		if value, ok := kwargs["preserve_thinking"].(bool); ok {
			req.PreserveThinking = &value
		} else {
			value := profile.PreserveThinkingDefault
			req.PreserveThinking = &value
		}
	}
	if req.ReasoningEffort == "" {
		if value, ok := kwargs["reasoning_effort"].(string); ok {
			req.ReasoningEffort = value
		} else {
			req.ReasoningEffort = profile.ReasoningEffortDefault
		}
	}
	if profile.ToolProtocol == "qwen" {
		if req.Thinking != nil {
			kwargs["enable_thinking"] = *req.Thinking
		}
		if req.PreserveThinking != nil {
			kwargs["preserve_thinking"] = *req.PreserveThinking
		}
		if req.ReasoningEffort != "" {
			kwargs["reasoning_effort"] = req.ReasoningEffort
		}
		req.ChatTemplateKwargs = kwargs
	}
	return req
}

func cloneStringAnyMap(values map[string]any) map[string]any {
	cloned := make(map[string]any, len(values)+3)
	for key, value := range values {
		cloned[key] = value
	}
	return cloned
}
