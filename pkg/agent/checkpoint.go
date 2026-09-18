package agent

import (
	"fmt"
	"os/exec"
	"strings"
	"time"
)

var lastCheckpointStash string

// CreateWorkspaceCheckpoint saves a git stash snapshot before mutative edits
func CreateWorkspaceCheckpoint(reason string) {
	msg := fmt.Sprintf("gobot_checkpoint_%s_%s", reason, time.Now().Format("20060102_150405"))
	out, err := exec.Command("git", "stash", "create", msg).CombinedOutput()
	if err == nil {
		hash := strings.TrimSpace(string(out))
		if hash != "" {
			_ = exec.Command("git", "stash", "store", "-m", msg, hash).Run()
			lastCheckpointStash = hash
			fmt.Printf("\033[90m📸 [Checkpoint Created] %s (%s)\033[0m\n", reason, hash[:7])
		}
	}
}

// RestoreLastCheckpoint reverts the workspace state to the last checkpoint
func RestoreLastCheckpoint() error {
	if lastCheckpointStash == "" {
		out, err := exec.Command("git", "stash", "list").CombinedOutput()
		if err != nil || len(out) == 0 {
			return fmt.Errorf("no recent GoBot checkpoints found in git stash")
		}
		lines := strings.Split(string(out), "\n")
		for _, line := range lines {
			if strings.Contains(line, "gobot_checkpoint_") {
				parts := strings.Split(line, ":")
				if len(parts) > 0 {
					lastCheckpointStash = strings.TrimSpace(parts[0])
					break
				}
			}
		}
	}

	if lastCheckpointStash == "" {
		return fmt.Errorf("no GoBot checkpoint available to restore")
	}

	cmd := exec.Command("git", "stash", "pop", lastCheckpointStash)
	out, err := cmd.CombinedOutput()
	if err != nil {
		// Fallback to git checkout for dirty tree conflict resolution
		_ = exec.Command("git", "checkout", ".").Run()
		return fmt.Errorf("restore completed with warnings: %s", string(out))
	}

	lastCheckpointStash = ""
	return nil
}
