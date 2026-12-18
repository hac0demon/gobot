package agent

import (
	"bufio"
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"time"

	"gobot/pkg/acp"
	"gobot/pkg/config"
	"gobot/pkg/types"

	"golang.org/x/sys/unix"
	"golang.org/x/term"
)

// drainHandoffStdin flushes pending terminal input before an explicit,
// user-initiated dialog so a leftover newline cannot auto-select a choice.
// The security guard's approval path deliberately never drains: typed-ahead
// input belongs to the AtSafePoint queue.
func drainHandoffStdin() {
	fd := int(os.Stdin.Fd())
	if !term.IsTerminal(fd) {
		return
	}

	flags, err := unix.FcntlInt(uintptr(fd), unix.F_GETFL, 0)
	if err != nil {
		return
	}
	_, _ = unix.FcntlInt(uintptr(fd), unix.F_SETFL, flags|unix.O_NONBLOCK)

	var buf [1024]byte
	for {
		_, err := os.Stdin.Read(buf[:])
		if err != nil {
			break
		}
	}

	_, _ = unix.FcntlInt(uintptr(fd), unix.F_SETFL, flags)
}

// BuildCleanHandoffContext constructs a sanitized summary of user goals and recent actions,
// stripping internal system warnings, reflection nudges, and auto-context bloat.
func BuildCleanHandoffContext(lctx *LoopContext, fallbackPrompt string) (string, string) {
	if lctx == nil || lctx.Messages == nil || len(*lctx.Messages) == 0 {
		return fallbackPrompt, ""
	}

	messages := *lctx.Messages

	// 1. Extract Primary User Goal
	goal := ExtractLastUserPrompt(messages)
	if goal == "" || strings.HasPrefix(goal, "[SYSTEM") {
		goal = fallbackPrompt
	}

	// 2. Build Clean Recent History (ignoring system warning nudges & context bloat)
	var historySB strings.Builder
	startIdx := len(messages) - 10
	if startIdx < 1 {
		startIdx = 1
	}

	for i := startIdx; i < len(messages); i++ {
		msg := messages[i]

		// Skip internal system messages, warnings, and loop nudges
		if msg.Role == "system" || strings.HasPrefix(msg.Content, "[SYSTEM WARNING]") || strings.HasPrefix(msg.Content, "⚠️") {
			continue
		}

		content := strings.TrimSpace(msg.Content)

		// Strip heavy auto-attached package/file context headers to keep handoff concise
		if idx := strings.Index(content, "\n\n[ATTACHED "); idx != -1 {
			content = content[:idx]
		}
		if idx := strings.Index(content, "\n\n[RELEVANT MEMORY"); idx != -1 {
			content = content[:idx]
		}

		if content == "" {
			continue
		}

		// Truncate long tool responses or assistant turns
		if len(content) > 400 {
			content = content[:400] + "... [truncated]"
		}

		historySB.WriteString(fmt.Sprintf("- **[%s]**: %s\n", strings.ToUpper(msg.Role), content))

		for _, tc := range msg.ToolCalls {
			args := tc.Function.Arguments
			if len(args) > 120 {
				args = args[:117] + "..."
			}
			historySB.WriteString(fmt.Sprintf("  └─ *Executed Tool*: `%s(%s)`\n", tc.Function.Name, args))
		}
	}

	return goal, historySB.String()
}

// GenerateHandoffDocument creates a structured markdown summary of the current session state
func GenerateHandoffDocument(ctx context.Context, lctx *LoopContext, targetPath string) (string, error) {
	if lctx == nil || lctx.Messages == nil || len(*lctx.Messages) == 0 {
		return "", fmt.Errorf("no conversation history available to generate handoff")
	}

	if targetPath == "" {
		_ = os.MkdirAll(filepath.Join(".gobot", "handoffs"), 0755)
		targetPath = filepath.Join(".gobot", "handoffs", fmt.Sprintf("handoff_%s.md", time.Now().Format("20060102_150405")))
	}

	goal, history := BuildCleanHandoffContext(lctx, "")

	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("# SESSION HANDOFF DOCUMENT\nCreated: %s\n\n", time.Now().Format(time.RFC3339)))
	sb.WriteString("## 1. Goal & Original Request\n")
	sb.WriteString(goal + "\n\n")

	sb.WriteString("## 2. Recent Conversation & Action Summary\n")
	if history != "" {
		sb.WriteString(history + "\n")
	} else {
		sb.WriteString("No prior action history available.\n\n")
	}

	sb.WriteString("## 3. Recommended Next Steps for Fresh Session\n")
	sb.WriteString("- Review the recent tool outputs above.\n")
	sb.WriteString("- Execute pending compilation or test commands.\n")

	if err := os.WriteFile(targetPath, []byte(sb.String()), 0644); err != nil {
		return "", fmt.Errorf("failed to save handoff document: %w", err)
	}

	return targetPath, nil
}

// PromptACPHandoffDialog presents the 4-option menu before triggering ACP delegation.
// Returns (shouldResume bool, err error). If shouldResume is true, the caller must 'continue' the loop.
func PromptACPHandoffDialog(ctx context.Context, lctx *LoopContext, prompt string, sandbox config.AgentSandboxConfig) (bool, error) {
	drainHandoffStdin()

	fmt.Println("\n\033[35m🤝 [DELEGATION REQUEST]: Task requires external agent handoff.\033[0m")
	fmt.Println("   1. Proceed with ACP handoff (Claude Code)")
	fmt.Println("   2. Create handoff document (.gobot/handoffs/)")
	fmt.Println("   3. Custom instruction (Type your own guidance)")
	fmt.Println("   4. Abort task")
	fmt.Print("\033[1;35mChoice [1-4] (default 1): \033[0m")

	reader := bufio.NewReader(os.Stdin)
	input, _ := reader.ReadString('\n')
	input = strings.TrimSpace(input)

	switch input {
	case "", "1":
		fmt.Println("\n\033[35m🤝 Proceeding with ACP Claude Code Delegation...\033[0m")

		goal, history := BuildCleanHandoffContext(lctx, prompt)
		acpPrompt := fmt.Sprintf("TASK SPECIFICATION:\n%s\n\nRECENT CONTEXT & ATTEMPTS:\n%s\n\nINSTRUCTION: Please take over and complete this task in the current project codebase.", goal, history)

		adapter := "claude-agent-acp"
		if lctx != nil && lctx.ModelsConfig != nil {
			resolved, resolveErr := lctx.ModelsConfig.ResolveAgentAdapter()
			if resolveErr != nil {
				return false, resolveErr
			}
			adapter = resolved
		}
		command := acp.SandboxCommand(sandbox, adapter)
		err := acp.DelegateTaskWithCommand(ctx, command, acpPrompt, nil, acp.ClientOptions{})
		// Return FALSE because we handed off to Claude, local GoBot loop should stop
		return false, err

	case "2":
		docPath, err := GenerateHandoffDocument(ctx, lctx, "")
		if err != nil {
			fmt.Printf("\033[31m❌ Failed generating handoff document: %v\033[0m\n", err)
			return false, err
		}
		fmt.Printf("\033[32m✔ Handoff document generated successfully at '%s'\033[0m\n", docPath)
		fmt.Println("\033[36m💡 Start a fresh GoBot session with '--resume' or start a new task using this file.\033[0m")
		// Return FALSE because session is ending for manual restart
		return false, nil

	case "3":
		fmt.Print("\033[1;36mEnter custom prompt/instruction: \033[0m")
		customInput, _ := reader.ReadString('\n')
		customInput = strings.TrimSpace(customInput)

		if customInput != "" {
			*lctx.Messages = append(*lctx.Messages, types.Message{
				Role:    "user",
				Content: fmt.Sprintf("[USER GUIDANCE AFTER STALLED TURN]: %s", customInput),
			})
			fmt.Println("\033[32m✔ Custom instruction added to history. Resuming local execution...\033[0m")

			// RETURN TRUE: This explicitly tells the calling loop to 'continue' instead of breaking!
			return true, nil
		}
		// If they left it blank, abort
		return false, nil

	case "4":
		fmt.Println("\033[33m🛑 Task delegation aborted by user.\033[0m")
		return false, nil

	default:
		fmt.Println("\033[31mInvalid selection. Aborting delegation.\033[0m")
		return false, nil
	}
}
