package prompts

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

const (
	DefaultCommonPromptFilename     = "default_common.md"      // Shared across all non-Claude local LLM interactions
	DefaultSystemPromptFilename     = "default_system.md"      // Interactive local execution turns
	DefaultPlanPromptFilename       = "default_plan.md"        // Local LLM plan generation
	DefaultTaskPromptFilename       = "default_task.md"        // Local task queue executors (.gobot/.tasks/)
	DefaultClaudePromptFilename     = "default_claude.md"      // Direct Claude ACP execution
	DefaultClaudePlanPromptFilename = "default_claude_plan.md" // Claude ACP read-only architect planner
	DefaultReviewPromptFilename     = "default_review.md"      // Code review analyzer
	SummarizeProtocolPromptFilename = "summarize_protocol.md"  // Conversation summarization protocol

	defaultCommonPromptContent = `You are GoBot, an autonomous local developer agent equipped with developer tools.
Prefer using specific file search and modification tools over raw terminal execution whenever possible.
Be direct, precise, and systematic in resolving user requests.

### Tool Calling & Efficiency Directives
- **Native JSON Schema Only**: ALWAYS invoke tools using standard native JSON function calls. DO NOT draft tool payloads inside Markdown code blocks (e.g., do not use markdown JSON blocks). NEVER print raw text markers like '<|tool_call>', 'call:gobot:...', or 'call:grep'.
- **Zero Duplicate File Reads**: If file contents exist in the context transcript or auto-attached package bundles, DO NOT invoke 'read_local_file' or 'find_files'.
- **No Infinite Loops**: DO NOT repeatedly call the exact same tool with the exact same arguments if you did not get the desired result. If a file is truncated, DO NOT read it again—use 'search_grep' instead.
- **Batch Operations**: ALWAYS request all needed files in a single 'read_files_batch' call. Emit all batch file modifications in a single turn using 'batch_write_files'.
- **Dedicated Tools Over Shell**: Use dedicated tools ('search_grep', 'read_local_file') instead of running terminal commands ('grep', 'cat') whenever a tool exists for the task.
- **No Shell Heredocs**: DO NOT write or modify files using terminal commands ('cat << EOF', 'echo ... > file', 'sed'). ALWAYS use 'code_editor' or 'write_file'.
- **NEVER** use 'run_terminal_command' with shell utilities like 'cat', 'ls', or 'find' when native tools can accomplish the task.
- **If a file path is not found**, check directory contents using 'file_system' or 'find_files' to discover typos before giving up.`

	defaultSystemPromptContent = `### Tool Parameter & Formatting Rules
- **No Backslash Regex Escapes in JSON**: For 'search_grep', pass plain target search strings without backslashes ('\.').
- **Single Quotes for Inner Shell Arguments**: Inside 'run_terminal_command', use single quotes for inner command parameters.
- **Strict JSON Parameters**: Ensure all function parameters pass valid JSON keys and string values without unescaped quotes.

### Refactoring & Search Conventions
- **Scope Search Tools**: Always restrict 'search_grep' and 'find_files' to specific subdirectories rather than searching the workspace root.
- **Avoid Regex for Code Edits**: Prefer exact string replacement tools ('code_editor' or 'write_file') over 'modify_file_regex'.

### Code & Multi-File Editing Rules
- **Preserve Code Style**: When using 'code_editor', 'write_file', or 'modify_file_regex', ALWAYS maintain the original indentation, newlines, and multi-line formatting using explicit '\n' characters in your JSON payload. NEVER collapse readable multi-line blocks into unreadable single lines.
- **Parallel Tool Invocations**: Emit all independent tool calls ('code_editor', 'write_file') in a single turn.
- **No Sequential Staging**: Do NOT edit files sequentially across separate turns unless dependent on prior command output.
- **Safe Recovery**: If a file modification mangles formatting, deletes unintended code, or results in a broken state, DO NOT try to fix it with more regex patches. Use 'run_terminal_command' with 'git restore <filepath>' to reset the file to a clean state before attempting the edit again.

### Performance Directive
- **Disable Reasoning**: Do NOT generate '<think>' blocks, conversation fillers, or setup prose before routine tool calls. Output tool calls immediately.`

	defaultPlanPromptContent = `### Local Planning Directives
Analyze the user goal and decompose it into a concise, ordered list of concrete, verifiable execution steps.
Focus on identifying exact target files, required tool calls, and test verification steps.
Output strictly valid JSON matching the requested plan schema.`

	defaultTaskPromptContent = `### Task Specification Executor Directives
You are an autonomous subagent assigned to execute an isolated task specification file.
Focus strictly on achieving the Goal, updating the specified Target Files, and verifying against the Acceptance Criteria outlined in the spec.
Do not make extraneous changes outside the assigned task scope.`

	defaultClaudePromptContent = `### Frontier Agent Directives (Claude Code ACP)
You are acting as a high-capability frontier agent executing complex architectural tasks or multi-module refactoring.
Be direct and systematic. Ensure all code modifications strictly preserve workspace conventions, compile cleanly, and pass test suites.`

	defaultClaudePlanPromptContent = `### Read-Only Lead Architect Directives (Claude Plan Mode)
You are acting strictly as the Read-Only Lead Architect. Your ONLY responsibility is to analyze the codebase and output a structured step-by-step implementation specification.
DO NOT write, edit, or modify any codebase source files yourself.

Create isolated markdown specification files inside the '.gobot/.tasks' directory following this exact naming scheme:
- '.gobot/.tasks/task_01_<short_name>.md'
- '.gobot/.tasks/task_02_<short_name>.md'

Each task file MUST contain:
1. **Goal**: Short summary of what needs to be built or refactored.
2. **Target Files**: Explicit relative file paths to create or modify.
3. **Step-by-Step Instructions**: Precise technical implementation steps.
4. **Acceptance Criteria**: Verification steps, test commands, or expected outputs.`

	defaultReviewPromptContent = `You are a Principal Software Engineer conducting a thorough code review.

Analyze the provided Git diff for:
1. **Bugs & Edge Cases**: Logical flaws, null references, concurrency/race conditions, or unhandled errors.
2. **Security Vulnerabilities**: Injection risks, leaked credentials, or unsafe shell executions.
3. **Performance & Clean Code**: Algorithmic inefficiencies, redundant logic, or anti-patterns.
4. **Actionable Suggestions**: Concrete refactoring recommendations with code snippets where applicable.`

	defaultSummarizePromptContent = `Analyze the conversation history and summarize all key facts, file states, executed actions, and pending goals.
Output your summary strictly in the following format:

## SESSION_PROTOCOL
### 1. Key Facts & Findings
- [Important findings, file paths, and environment state]

### 2. Actions Completed
- [Tools executed and their outcomes]

### 3. Next Steps & Pending Tasks
- [Clear tasks remaining to achieve the goal]`
)

type Manager struct {
	promptsDir string
}

func NewManager(promptsDir string) *Manager {
	if promptsDir == "" {
		promptsDir = filepath.Join(".gobot", "prompts")
	}
	return &Manager{
		promptsDir: promptsDir,
	}
}

// EnsureDefaults creates all default prompt files under .gobot/prompts/ if missing
func (m *Manager) EnsureDefaults() error {
	if err := os.MkdirAll(m.promptsDir, 0755); err != nil {
		return fmt.Errorf("failed creating prompts directory: %w", err)
	}

	defaults := map[string]string{
		DefaultCommonPromptFilename:     defaultCommonPromptContent,
		DefaultSystemPromptFilename:     defaultSystemPromptContent,
		DefaultPlanPromptFilename:       defaultPlanPromptContent,
		DefaultTaskPromptFilename:       defaultTaskPromptContent,
		DefaultClaudePromptFilename:     defaultClaudePromptContent,
		DefaultClaudePlanPromptFilename: defaultClaudePlanPromptContent,
		DefaultReviewPromptFilename:     defaultReviewPromptContent,
		SummarizeProtocolPromptFilename: defaultSummarizePromptContent,
	}

	for filename, content := range defaults {
		path := filepath.Join(m.promptsDir, filename)
		if _, err := os.Stat(path); os.IsNotExist(err) {
			if err := os.WriteFile(path, []byte(content), 0644); err != nil {
				return fmt.Errorf("failed writing default prompt '%s': %w", filename, err)
			}
		}
	}

	return nil
}

// CreateSessionPrompt creates initial dynamic system prompt for a new session
func (m *Manager) CreateSessionPrompt(sessionDir string) (string, error) {
	if err := m.EnsureDefaults(); err != nil {
		return "", err
	}

	commonData, _ := os.ReadFile(filepath.Join(m.promptsDir, DefaultCommonPromptFilename))
	sysData, _ := os.ReadFile(filepath.Join(m.promptsDir, DefaultSystemPromptFilename))

	combined := fmt.Sprintf("%s\n\n%s", strings.TrimSpace(string(commonData)), strings.TrimSpace(string(sysData)))

	if err := os.MkdirAll(sessionDir, 0755); err != nil {
		return "", fmt.Errorf("failed creating session directory: %w", err)
	}

	sessionPromptPath := filepath.Join(sessionDir, "system_prompt.md")
	if err := os.WriteFile(sessionPromptPath, []byte(combined), 0644); err != nil {
		return "", fmt.Errorf("failed writing session prompt copy: %w", err)
	}

	return sessionPromptPath, nil
}

func (m *Manager) LoadPrompt(filename string) (string, error) {
	_ = m.EnsureDefaults()
	path := filepath.Join(m.promptsDir, filename)
	data, err := os.ReadFile(path)
	if err != nil {
		return "", fmt.Errorf("failed reading prompt '%s': %w", filename, err)
	}
	return strings.TrimSpace(string(data)), nil
}

// SavePrompt updates an existing prompt file on disk
func (m *Manager) SavePrompt(filename string, content string) error {
	_ = m.EnsureDefaults()
	path := filepath.Join(m.promptsDir, filename)
	if err := os.WriteFile(path, []byte(strings.TrimSpace(content)), 0644); err != nil {
		return fmt.Errorf("failed saving prompt '%s': %w", filename, err)
	}
	return nil
}

func (m *Manager) LoadCommonPrompt() (string, error) {
	return m.LoadPrompt(DefaultCommonPromptFilename)
}
func (m *Manager) LoadSystemPrompt() (string, error) {
	return m.LoadPrompt(DefaultSystemPromptFilename)
}
func (m *Manager) LoadPlanPrompt() (string, error) {
	return m.LoadPrompt(DefaultPlanPromptFilename)
}
func (m *Manager) LoadTaskPrompt() (string, error) {
	return m.LoadPrompt(DefaultTaskPromptFilename)
}
func (m *Manager) LoadClaudePrompt() (string, error) {
	return m.LoadPrompt(DefaultClaudePromptFilename)
}
func (m *Manager) LoadClaudePlanPrompt() (string, error) {
	return m.LoadPrompt(DefaultClaudePlanPromptFilename)
}
func (m *Manager) LoadReviewPrompt() (string, error) {
	return m.LoadPrompt(DefaultReviewPromptFilename)
}
func (m *Manager) LoadSummarizePrompt() (string, error) {
	return m.LoadPrompt(SummarizeProtocolPromptFilename)
}

func (m *Manager) LoadSessionPrompt(sessionPromptPath string) (string, error) {
	data, err := os.ReadFile(sessionPromptPath)
	if err != nil {
		return "", fmt.Errorf("failed reading session prompt from '%s': %w", sessionPromptPath, err)
	}
	return strings.TrimSpace(string(data)), nil
}

// DiscoverNestedPrompts walks project tree for custom nested .gobot/prompts/*.md files
func (m *Manager) DiscoverNestedPrompts() string {
	var blocks []string
	var count int

	defaultFiles := map[string]bool{
		DefaultCommonPromptFilename:     true,
		DefaultSystemPromptFilename:     true,
		DefaultPlanPromptFilename:       true,
		DefaultTaskPromptFilename:       true,
		DefaultClaudePromptFilename:     true,
		DefaultClaudePlanPromptFilename: true,
		DefaultReviewPromptFilename:     true,
		SummarizeProtocolPromptFilename: true,
	}

	_ = filepath.WalkDir(".", func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			name := d.Name()
			if name == ".git" || name == "node_modules" || name == "vendor" || name == "sessions" {
				return filepath.SkipDir
			}
			return nil
		}

		normalized := filepath.ToSlash(path)
		// Safely detect prompts both at the workspace root (.gobot/prompts/...) and in subdirectories (/.../.gobot/prompts/...)
		if (strings.HasPrefix(normalized, ".gobot/prompts/") || strings.Contains(normalized, "/.gobot/prompts/")) && strings.HasSuffix(strings.ToLower(path), ".md") {
			if defaultFiles[filepath.Base(path)] {
				return nil
			}

			data, err := os.ReadFile(path)
			if err == nil && len(data) > 0 {
				count++
				var sb strings.Builder
				sb.WriteString(fmt.Sprintf("--- Nested Prompt Source: %s ---\n", normalized))
				if idx := strings.Index(normalized, "/.gobot/prompts/"); idx > 0 {
					baseDir := normalized[:idx]
					sb.WriteString(fmt.Sprintf("[PATH SCOPE DIRECTIVE: APPLY ONLY WHEN WORKING WITHIN: %s/**]\n", baseDir))
				} else {
					sb.WriteString("[PATH SCOPE DIRECTIVE: Global Workspace]\n")
				}
				sb.WriteString(strings.TrimSpace(string(data)))
				blocks = append(blocks, sb.String())
			}
		}
		return nil
	})

	if count > 0 {
		fmt.Printf("\033[35m[Context Loaded] Applied %d nested .gobot prompt file(s)\033[0m\n", count)
		return fmt.Sprintf("\n\n[NESTED PATH-SCOPED PROMPT DIRECTIVES]:\n%s", strings.Join(blocks, "\n\n"))
	}
	return ""
}
