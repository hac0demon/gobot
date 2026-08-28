package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"gobot/pkg/types"
)

type SessionMetadata struct {
	ID           string
	Dir          string
	ModTime      time.Time
	FirstUserMsg string
	MsgCount     int
	Messages     []types.Message
}

// scanAvailableSessions reads .sessions/, loads history.json for each, and sorts newest first
func scanAvailableSessions(baseSessionsDir string) []SessionMetadata {
	var sessions []SessionMetadata

	entries, err := os.ReadDir(baseSessionsDir)
	if err != nil {
		return sessions
	}

	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}

		dirPath := filepath.Join(baseSessionsDir, entry.Name())
		historyPath := filepath.Join(dirPath, "history.json")

		data, err := os.ReadFile(historyPath)
		if err != nil {
			continue
		}

		var msgs []types.Message
		if err := json.Unmarshal(data, &msgs); err != nil || len(msgs) == 0 {
			continue
		}

		firstUserMsg := "[No user input recorded]"
		for _, m := range msgs {
			if m.Role == "user" {
				cleaned := strings.ReplaceAll(m.Content, "\n", " ")
				cleaned = strings.Join(strings.Fields(cleaned), " ")
				if len(cleaned) > 60 {
					firstUserMsg = cleaned[:57] + "..."
				} else if len(cleaned) > 0 {
					firstUserMsg = cleaned
				}
				break
			}
		}

		info, err := entry.Info()
		modTime := time.Now()
		if err == nil {
			modTime = info.ModTime()
		}

		sessions = append(sessions, SessionMetadata{
			ID:           entry.Name(),
			Dir:          dirPath,
			ModTime:      modTime,
			FirstUserMsg: firstUserMsg,
			MsgCount:     len(msgs),
			Messages:     msgs,
		})
	}

	sort.Slice(sessions, func(i, j int) bool {
		return sessions[i].ModTime.After(sessions[j].ModTime)
	})

	return sessions
}

// selectAndResumeSession presents an interactive CLI menu to pick a session
func selectAndResumeSession(stdinReader *bufio.Reader, baseSessionsDir string) (string, string, []types.Message) {
	sessions := scanAvailableSessions(baseSessionsDir)
	if len(sessions) == 0 {
		fmt.Println("\033[33m💡 No previous sessions found in .sessions/. Starting a new session.\033[0m\n")
		return "", "", nil
	}

	fmt.Println("\n==================================================")
	fmt.Println("📜 \033[1mResume Previous Session\033[0m")
	fmt.Println("--------------------------------------------------")
	for i, s := range sessions {
		timeStr := s.ModTime.Format("2006-01-02 15:04")
		fmt.Printf(" [%d] \033[36m%s\033[0m (%s) - \"%s\" (%d msgs)\n",
			i+1, s.ID, timeStr, s.FirstUserMsg, s.MsgCount)
	}
	fmt.Println(" [n] Start new session")
	fmt.Println("==================================================")

	for {
		fmt.Print("\033[1mSelect session [1-", len(sessions), " or n]: \033[0m")
		line, err := stdinReader.ReadString('\n')
		if err != nil {
			break
		}

		trimmed := strings.TrimSpace(line)
		if strings.ToLower(trimmed) == "n" || trimmed == "" {
			fmt.Println("\033[32m✔ Starting new session.\033[0m\n")
			return "", "", nil
		}

		idx := 0
		if _, err := fmt.Sscanf(trimmed, "%d", &idx); err == nil && idx >= 1 && idx <= len(sessions) {
			selected := sessions[idx-1]
			fmt.Printf("\033[32m✔ Resuming Session [%s]: \"%s\"\033[0m\n\n", selected.ID, selected.FirstUserMsg)
			renderSessionPreview(selected.Messages)
			return selected.ID, selected.Dir, selected.Messages
		}

		fmt.Println("\033[31mInvalid selection. Please enter a valid number or 'n'.\033[0m")
	}

	return "", "", nil
}

func renderSessionPreview(messages []types.Message) {
	if len(messages) == 0 {
		return
	}

	fmt.Println("\n\033[34m📜 --- Resumed Session Transcript Preview --- \033[0m")

	startIdx := len(messages) - 6
	if startIdx < 0 {
		startIdx = 0
	}

	for i := startIdx; i < len(messages); i++ {
		msg := messages[i]
		if msg.Role == "system" {
			continue
		}

		content := strings.TrimSpace(msg.Content)
		if len(content) > 180 {
			content = content[:180] + "..."
		}

		switch msg.Role {
		case "user":
			fmt.Printf("\033[36m⚡ User:\033[0m %s\n", content)
		case "assistant":
			if len(msg.ToolCalls) > 0 {
				fmt.Printf("\033[35m🤖 Assistant:\033[0m [Executed %d Tool Call(s)]\n", len(msg.ToolCalls))
			} else {
				fmt.Printf("\033[35m🤖 Assistant:\033[0m %s\n", content)
			}
		case "tool":
			fmt.Printf("\033[90m🛠️ Tool Output:\033[0m %s\n", content)
		}
	}
	fmt.Println("\033[34m-------------------------------------------\033[0m\n")
}
