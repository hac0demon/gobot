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
	"gobot/pkg/types"
)

// GenerateHandoffDocument creates a structured markdown summary of the current session state
func GenerateHandoffDocument(ctx context.Context, lctx *LoopContext, targetPath string) (string, error) {
	if lctx == nil || lctx.Messages == nil || len(*lctx.Messages) == 0 {
		return "", fmt.Errorf("no conversation history available to generate handoff")
	}

	if targetPath == "" {
		_ = os.MkdirAll(filepath.Join(".gobot", "handoffs"), 0755)
		targetPath = filepath.Join(".gobot", "handoffs", fmt.Sprintf("handoff_%s.md", time.Now().Format("20060102_150405")))
	}

	var sb strings.Builder
	sb.WriteString(fmt.Sprintf("# SESSION HANDOFF DOCUMENT\nCreated: %s\n\n", time.Now().Format(time.RFC3339)))
	sb.WriteString("## 1. Goal & Original Request\n")
	sb.WriteString(ExtractLastUserPrompt(*lctx.Messages) + "\n\n")

	sb.WriteString("## 2. Recent Conversation & Action Summary\n")
	startIdx := len(*lctx.Messages) - 10
	if startIdx < 1 {
		startIdx = 1
	}

	for i := startIdx; i < len(*lctx.Messages); i++ {
		msg := (*lctx.Messages)[i]
		if msg.Role == "system" {
			continue
		}
		content := strings.TrimSpace(msg.Content)
		if len(content) > 300 {
			content = content[:300] + "... [truncated]"
		}
		sb.WriteString(fmt.Sprintf("- **[%s]**: %s\n", strings.ToUpper(msg.Role), content))
	}

	sb.WriteString("\n## 3. Recommended Next Steps for Fresh Session\n")
	sb.WriteString("- Review the recent tool outputs above.\n")
	sb.WriteString("- Execute pending compilation or test commands.\n")

	if err := os.WriteFile(targetPath, []byte(sb.String()), 0644); err != nil {
		return "", fmt.Errorf("failed to save handoff document: %w", err)
	}

	return targetPath, nil
}

// PromptACPHandoffDialog presents the 4-option menu before triggering ACP delegation
func PromptACPHandoffDialog(ctx context.Context, lctx *LoopContext, prompt string) (bool, error) {
	drainStdin()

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
		err := acp.DelegateTask(ctx, "claude-agent-acp", prompt)
		return true, err

	case "2":
		docPath, err := GenerateHandoffDocument(ctx, lctx, "")
		if err != nil {
			fmt.Printf("\033[31m❌ Failed generating handoff document: %v\033[0m\n", err)
			return false, err
		}
		fmt.Printf("\033[32m✔ Handoff document generated successfully at '%s'\033[0m\n", docPath)
		fmt.Println("\033[36m💡 Start a fresh GoBot session with '--resume' or start a new task using this file.\033[0m\n")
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
			fmt.Println("\033[32m✔ Custom instruction added to history. Resuming local execution...\033[0m\n")
		}
		return false, nil

	case "4":
		fmt.Println("\033[33m🛑 Task delegation aborted by user.\033[0m\n")
		return false, nil

	default:
		fmt.Println("\033[31mInvalid selection. Aborting delegation.\033[0m\n")
		return false, nil
	}
}