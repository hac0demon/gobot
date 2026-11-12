package agent

import (
	"sort"
	"strings"
	"time"

	"gobot/pkg/config"
	"gobot/pkg/types"
)

// reasoningEffortRank orders the thinking levels local providers commonly expose.
// Labels the map does not know keep their relative position after the known ones.
var reasoningEffortRank = map[string]int{
	"none": 0, "off": 0, "minimal": 1, "low": 2, "medium": 3, "high": 4, "xhigh": 5, "max": 6,
}

// ReasoningState is the session's thinking configuration. It is shared by every
// loop of a session, so raising the thinking level during one turn carries into the
// next one. A provider that serves a single model has no larger tier to escalate
// to, so the only way to make the agent stronger is to deepen the model's thinking.
type ReasoningState struct {
	// Effort is the thinking level currently in use.
	Effort string
	// Efforts lists every thinking level the connected provider actually offers.
	Efforts []string
	// Thinking, when non-nil, forces the model's reasoning channel on or off.
	Thinking *bool
	// SupportsThinking records whether the active model has a reasoning channel at all.
	SupportsThinking bool
	// ModelID identifies the model these settings apply to.
	ModelID string
	// deepestNoticeShown keeps the "already at the deepest level" notice from
	// repeating on every failed tool call.
	deepestNoticeShown bool
}

// NewReasoningState builds the thinking state for a model from what the provider
// reports about it. A nil provider means no capability data was available, so the
// model profile is used.
func NewReasoningState(modelID string, provider *ProviderModel) *ReasoningState {
	profile := config.ProfileForModel(modelID)
	ladder := []string{}
	defaultEffort := ""
	if provider != nil {
		ladder = normalizeReasoningEfforts(provider.ReasoningEfforts)
		defaultEffort = provider.ReasoningEffortName
	}
	if len(ladder) == 0 {
		ladder = normalizeReasoningEfforts(profile.ReasoningEfforts)
	}
	if defaultEffort == "" {
		defaultEffort = profile.ReasoningEffortDefault
	}
	return &ReasoningState{
		Effort:           strings.ToLower(defaultEffort),
		Efforts:          ladder,
		SupportsThinking: profile.SupportsThinking,
		ModelID:          modelID,
	}
}

// ReasoningStateForModel finds the provider entry for a model and builds its
// thinking state, falling back to the profile when the provider does not list it.
func ReasoningStateForModel(modelID string, available []ProviderModel) *ReasoningState {
	for i := range available {
		if available[i].ID == modelID {
			return NewReasoningState(modelID, &available[i])
		}
	}
	return NewReasoningState(modelID, nil)
}

// normalizeReasoningEfforts lowercases, deduplicates and orders effort labels from
// the cheapest to the deepest thinking.
func normalizeReasoningEfforts(efforts []string) []string {
	normalized := make([]string, 0, len(efforts))
	seen := make(map[string]bool, len(efforts))
	for _, effort := range efforts {
		label := strings.ToLower(strings.TrimSpace(effort))
		if label == "" || seen[label] {
			continue
		}
		seen[label] = true
		normalized = append(normalized, label)
	}
	sort.SliceStable(normalized, func(i, j int) bool {
		return reasoningEffortRankOf(normalized[i]) < reasoningEffortRankOf(normalized[j])
	})
	return normalized
}

func reasoningEffortRankOf(effort string) int {
	if rank, ok := reasoningEffortRank[strings.ToLower(strings.TrimSpace(effort))]; ok {
		return rank
	}
	return len(reasoningEffortRank)
}

// Ladder returns the thinking levels this session can request.
func (s *ReasoningState) Ladder() []string {
	if s == nil {
		return nil
	}
	return normalizeReasoningEfforts(s.Efforts)
}

// CurrentEffort reports the thinking level in use.
func (s *ReasoningState) CurrentEffort() string {
	if s == nil {
		return ""
	}
	if s.Effort != "" {
		return s.Effort
	}
	return strings.ToLower(config.ProfileForModel(s.ModelID).ReasoningEffortDefault)
}

// SetEffort selects a thinking level the provider offers. Unknown levels are
// rejected so a typo never silently changes the request.
func (s *ReasoningState) SetEffort(effort string) bool {
	if s == nil {
		return false
	}
	label := strings.ToLower(strings.TrimSpace(effort))
	if label == "" {
		return false
	}
	if !s.EffortAccepted(label) {
		return false
	}
	s.Effort = label
	return true
}

// EffortAccepted reports whether the model can run at the given thinking level.
func (s *ReasoningState) EffortAccepted(effort string) bool {
	label := strings.ToLower(strings.TrimSpace(effort))
	if label == "" {
		return false
	}
	for _, level := range s.Ladder() {
		if level == label {
			return true
		}
	}
	return label == s.CurrentEffort()
}

// raiseEffort moves to the next deeper thinking level the provider supports.
func (s *ReasoningState) raiseEffort() (string, bool) {
	ladder := s.Ladder()
	if len(ladder) == 0 {
		return "", false
	}
	currentRank := reasoningEffortRankOf(s.CurrentEffort())
	for _, level := range ladder {
		if reasoningEffortRankOf(level) > currentRank {
			s.Effort = level
			return level, true
		}
	}
	return "", false
}

// enableThinking turns on the reasoning channel for models that support thinking
// but do not expose named effort levels.
func (s *ReasoningState) enableThinking() bool {
	if s == nil || !s.SupportsThinking {
		return false
	}
	if s.Thinking != nil {
		return false
	}
	if config.ProfileForModel(s.ModelID).ThinkingDefault {
		return false
	}
	enabled := true
	s.Thinking = &enabled
	return true
}

// Deepen raises the thinking level of the current model. The returned note always
// describes the outcome: the bool is true when the level actually changed, and
// false when the model is already at the deepest level the provider offers.
func (s *ReasoningState) Deepen() (string, bool) {
	if s == nil {
		return "", false
	}
	if level, ok := s.raiseEffort(); ok {
		return "raised thinking level to [" + level + "]", true
	}
	if s.enableThinking() {
		return "enabled extended thinking", true
	}
	ladder := s.Ladder()
	if len(ladder) > 0 {
		return "thinking is already at the deepest level this provider offers [" + ladder[len(ladder)-1] + "]", false
	}
	if s.SupportsThinking && s.Thinking != nil {
		return "extended thinking is already enabled on this model", false
	}
	return "", false
}

// escalateTierOrThinking prefers the configured larger model tier when the provider
// actually serves one, and otherwise deepens the thinking level of the single served
// model. It reports the outcome and returns true only when something changed.
func escalateTierOrThinking(lctx *LoopContext, reason string) bool {
	if lctx == nil || lctx.DisableEscalation {
		return false
	}
	changed := false
	if lctx.ModelsConfig != nil && lctx.ModelsConfig.ComplexLocalModel != "" &&
		lctx.ModelID != nil && *lctx.ModelID != lctx.ModelsConfig.ComplexLocalModel {
		lctx.uiPrintf("\033[33m⚡ %s. Escalating to [%s].\033[0m", reason, lctx.ModelsConfig.ComplexLocalModel)
		SwitchModel(lctx, lctx.ModelsConfig.ComplexLocalModel)
		if lctx.HTTPClient != nil {
			lctx.HTTPClient.Timeout = escalatedHTTPTimeout
		}
		changed = true
	}
	if !changed {
		return escalateThinking(lctx, reason)
	}
	return changed
}

// escalatedHTTPTimeout is the single request timeout applied when a turn is
// escalated to a larger model tier. It lives here because this is the only
// escalation path; loops must not assign it inline.
const escalatedHTTPTimeout = 1200 * time.Second

// escalateThinking deepens the current model's thinking when the provider has no
// larger model tier to switch to, reports the outcome, and returns true only when
// the level actually changed.
func escalateThinking(lctx *LoopContext, reason string) bool {
	if lctx == nil {
		return false
	}
	switch note, raised := lctx.Reasoning.Deepen(); {
	case raised:
		lctx.uiPrintf("\033[33m⚡ %s; %s (no larger model tier on this provider).\033[0m", reason, note)
		return true
	case note != "" && !lctx.Reasoning.deepestNoticeShown:
		lctx.Reasoning.deepestNoticeShown = true
		lctx.uiPrintf("\033[33m⚡ %s; %s.\033[0m", reason, note)
	}
	return false
}

// Apply fills the unset reasoning fields of a request with the session state.
func (s *ReasoningState) Apply(req types.ChatRequest) types.ChatRequest {
	if s == nil {
		return req
	}
	if req.ReasoningEffort == "" {
		if effort := s.CurrentEffort(); effort != "" {
			req.ReasoningEffort = effort
		}
	}
	if req.Thinking == nil && s.Thinking != nil {
		req.Thinking = s.Thinking
	}
	return req
}
