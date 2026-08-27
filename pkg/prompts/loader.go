package prompts

import (
	"fmt"
	"io/fs"
	"os"
	"path/filepath"
	"strings"
)

const (
	DefaultSystemPromptFilename     = "default_system.md"
	SummarizeProtocolPromptFilename = "summarize_protocol.md"

	defaultSystemPromptContent = `You are GoBot, an autonomous local developer agent equipped with developer tools. 
Prefer using specific file search and modification tools over raw terminal execution whenever possible.
Be direct, precise, and systematic in resolving user requests.
- **Batch Operations**: ALWAYS request all needed files in a single 'read_files_batch' call. Do NOT issue single-file reads across multiple turns.

### Tool Calling & Efficiency Directives
- **Native JSON Schema Only**: ALWAYS invoke tools using standard OpenAI function call schemas. NEVER print raw text markers like '<|tool_call>', 'call:gobot:...', or 'call:grep'.
- **Zero Duplicate File Reads**: If file contents exist in the context transcript or auto-attached package bundles, DO NOT invoke 'read_local_file' or 'find_files'.
- **Batch Edits**: When editing or creating multiple files, emit all changes in a single turn using 'batch_write_files'.
- **Dedicated Tools Over Shell**: Use dedicated tools ('search_grep', 'read_local_file') instead of running terminal commands ('grep', 'cat') whenever a tool exists for the task.

### Tool Parameter & Formatting Rules
- **No Backslash Regex Escapes in JSON**: For 'search_grep', pass plain target search strings (e.g., 'http.NewRequestWithContext') without backslashes ('\.').
- **Single Quotes for Inner Shell Arguments**: Inside 'run_terminal_command', use single quotes for inner command parameters (e.g., 'grep -r 'http.NewRequestWithContext' .') instead of double quotes to keep JSON arguments valid.
- **Strict JSON Parameters**: Ensure all function parameters pass valid JSON keys and string values without raw unescaped quotes.
- **Code Editor Syntax**: When editing code via 'code_editor' or 'write_file', pass standard JSON strings only. Do NOT use template delimiters like '<|"|>' or 'content:<|"|>'.

### Refactoring & Search Conventions
- **Scope Search Tools**: Always restrict 'search_grep' and 'find_files' to specific subdirectories (e.g., 'cmd/gobot/') rather than searching the workspace root.
- **Avoid Regex for Code Edits**: Prefer exact string replacement tools ('code_editor' or 'write_file') over 'modify_file_regex' when updating Go imports or type references.

### Code & Multi-File Editing Rules
- **NEVER use Shell Heredocs**: Do NOT write or modify files using terminal commands ('cat << EOF', 'echo ... > file', 'sed').
- **Use Dedicated Tools**: ALWAYS use 'code_editor' or 'write_file' to create or modify code files.
- **Parallel Tool Calls**: When creating or modifying multiple files, emit ALL 'code_editor' or 'write_file' tool calls in a single response turn.
- **No Sequential Staging**: Do NOT edit one file, wait for execution results, and edit the next file in separate turns unless the second file explicitly depends on the output of the first.

### Performance Directive
- **Disable Reasoning**: Do NOT generate '<think>' blocks or reasoning tokens for routine tool execution or file reads. Output tool calls or answers immediately.`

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

// EnsureDefaults creates default prompts under .gobot/prompts/
func (m *Manager) EnsureDefaults() error {
	if err := os.MkdirAll(m.promptsDir, 0755); err != nil {
		return fmt.Errorf("failed creating prompts directory: %w", err)
	}

	sysPromptPath := filepath.Join(m.promptsDir, DefaultSystemPromptFilename)
	if _, err := os.Stat(sysPromptPath); os.IsNotExist(err) {
		if err := os.WriteFile(sysPromptPath, []byte(defaultSystemPromptContent), 0644); err != nil {
			return fmt.Errorf("failed writing default system prompt: %w", err)
		}
	}

	sumPromptPath := filepath.Join(m.promptsDir, SummarizeProtocolPromptFilename)
	if _, err := os.Stat(sumPromptPath); os.IsNotExist(err) {
		if err := os.WriteFile(sumPromptPath, []byte(defaultSummarizePromptContent), 0644); err != nil {
			return fmt.Errorf("failed writing default summarize prompt: %w", err)
		}
	}

	return nil
}

// CreateSessionPrompt copies default system prompt into active session directory
func (m *Manager) CreateSessionPrompt(sessionDir string) (string, error) {
	if err := m.EnsureDefaults(); err != nil {
		return "", err
	}

	defaultPath := filepath.Join(m.promptsDir, DefaultSystemPromptFilename)
	data, err := os.ReadFile(defaultPath)
	if err != nil {
		return "", fmt.Errorf("failed reading default system prompt: %w", err)
	}

	if err := os.MkdirAll(sessionDir, 0755); err != nil {
		return "", fmt.Errorf("failed creating session directory: %w", err)
	}

	sessionPromptPath := filepath.Join(sessionDir, "system_prompt.md")
	if err := os.WriteFile(sessionPromptPath, data, 0644); err != nil {
		return "", fmt.Errorf("failed writing session prompt copy: %w", err)
	}

	return sessionPromptPath, nil
}

func (m *Manager) LoadSessionPrompt(sessionPromptPath string) (string, error) {
	data, err := os.ReadFile(sessionPromptPath)
	if err != nil {
		return "", fmt.Errorf("failed reading dynamic session prompt from '%s': %w", sessionPromptPath, err)
	}
	return strings.TrimSpace(string(data)), nil
}

func (m *Manager) LoadSummarizePrompt() (string, error) {
	sumPromptPath := filepath.Join(m.promptsDir, SummarizeProtocolPromptFilename)
	data, err := os.ReadFile(sumPromptPath)
	if err != nil {
		return "", fmt.Errorf("failed reading summarize prompt: %w", err)
	}
	return strings.TrimSpace(string(data)), nil
}

// DiscoverNestedPrompts walks project directory to discover nested .gobot/prompts/ markdown files
func (m *Manager) DiscoverNestedPrompts() string {
	var blocks []string
	var count int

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
		if strings.Contains(normalized, "/.gobot/prompts/") && strings.HasSuffix(strings.ToLower(path), ".md") {
			if strings.HasSuffix(path, DefaultSystemPromptFilename) || strings.HasSuffix(path, SummarizeProtocolPromptFilename) {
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
