package agent

import (
	"crypto/sha256"
	"errors"
	"fmt"
	"os"
	"path/filepath"
)

// WorkspaceCheckpointStatus is a read-only view used by interactive undo controls.
type WorkspaceCheckpointStatus struct {
	Available bool     `json:"available"`
	Reason    string   `json:"reason,omitempty"`
	Targets   []string `json:"targets,omitempty"`
	Issue     string   `json:"issue,omitempty"`
}

// ClearWorkspaceCheckpoint discards the process-local checkpoint after switching
// to a different session so undo cannot target a previous session's edits.
func ClearWorkspaceCheckpoint() {
	clearWorkspaceCheckpoint()
}

// LastWorkspaceCheckpointStatus reports whether the latest captured mutation is
// still unchanged and can be restored. Restore rechecks the same state before writing.
func LastWorkspaceCheckpointStatus() WorkspaceCheckpointStatus {
	checkpointState.Lock()
	if checkpointState.last == nil {
		checkpointState.Unlock()
		return WorkspaceCheckpointStatus{Issue: "no file-edit checkpoint is available"}
	}
	checkpoint := *checkpointState.last
	checkpoint.Entries = append([]checkpointEntry(nil), checkpointState.last.Entries...)
	checkpointState.Unlock()
	status := WorkspaceCheckpointStatus{Available: true, Reason: checkpoint.Reason, Targets: make([]string, 0, len(checkpoint.Entries))}
	for _, entry := range checkpoint.Entries {
		status.Targets = append(status.Targets, entry.Path)
		path, _, err := checkpointPath(checkpoint.Root, filepath.Join(checkpoint.Root, entry.Path))
		if err != nil {
			status.Available, status.Issue = false, err.Error()
			return status
		}
		info, data, err := readCheckpointFile(path)
		if errors.Is(err, os.ErrNotExist) && !entry.AfterExist {
			continue
		}
		if err != nil || !entry.AfterExist {
			if err == nil {
				err = fmt.Errorf("%q changed after capture", entry.Path)
			}
			status.Available, status.Issue = false, err.Error()
			return status
		}
		sum := sha256.Sum256(data)
		if fmt.Sprintf("%x", sum[:]) != entry.AfterHash || uint32(info.Mode().Perm()) != entry.AfterMode {
			status.Available, status.Issue = false, fmt.Sprintf("%q changed after capture", entry.Path)
			return status
		}
	}
	return status
}
