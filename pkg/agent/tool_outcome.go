package agent

// ToolStatus is the stable execution classification returned to agent loops.
type ToolStatus string

const (
	ToolStatusSuccess          ToolStatus = "success"
	ToolStatusFailure          ToolStatus = "failure"
	ToolStatusPermissionDenied ToolStatus = "permission_denied"
	ToolStatusCanceled         ToolStatus = "canceled"
)

// ToolOutcome carries both the user-facing preview and details suitable for loop policy.
type ToolOutcome struct {
	Status     ToolStatus        `json:"status"`
	Text       string            `json:"text"`
	Err        error             `json:"-"`
	Artifact   *ArtifactMetadata `json:"artifact,omitempty"`
	Truncated  bool              `json:"truncated,omitempty"`
	NeedsInput *QuestionRequest  `json:"needs_input,omitempty"`
	HookErr    error             `json:"-"`
	Blocked    *BlockedReport    `json:"blocked,omitempty"`
}
