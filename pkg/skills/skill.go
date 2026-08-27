package skills

type Skill struct {
	Name         string   `json:"name"`
	Description  string   `json:"description"`
	AllowedTools []string `json:"allowed_tools,omitempty"`
	ArgumentHint string   `json:"argument_hint,omitempty"`
	FilePath     string   `json:"file_path"`
	Content      string   `json:"content"`
	IsClaudeCode bool     `json:"is_claude_code"`
}
