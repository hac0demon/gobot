package agent

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"

	"gobot/pkg/tools"
)

const (
	checkpointMaxFiles = 32
	checkpointMaxFile  = 1 << 20
	checkpointMaxTotal = 4 << 20
)

type checkpointEntry struct {
	Path        string `json:"path"`
	Before      []byte `json:"before,omitempty"`
	BeforeMode  uint32 `json:"before_mode,omitempty"`
	BeforeExist bool   `json:"before_exists"`
	AfterHash   string `json:"after_hash"`
	AfterMode   uint32 `json:"after_mode,omitempty"`
	AfterExist  bool   `json:"after_exists"`
}

type WorkspaceCheckpoint struct {
	Root    string            `json:"root"`
	Reason  string            `json:"reason"`
	Entries []checkpointEntry `json:"entries"`
}

var checkpointState struct {
	sync.Mutex
	last *WorkspaceCheckpoint
}

// BeginWorkspaceCheckpoint snapshots only known local file-edit targets. Unknown
// mutating commands deliberately receive no automatic restore checkpoint.
func BeginWorkspaceCheckpoint(reason string, rawArgs []byte) (*WorkspaceCheckpoint, error) {
	root, err := filepath.Abs(".")
	if err != nil {
		return nil, err
	}
	root, err = filepath.EvalSymlinks(root)
	if err != nil {
		return nil, err
	}
	paths, supported, err := checkpointTargetPaths(reason, rawArgs, root)
	if err != nil {
		clearWorkspaceCheckpoint()
		return nil, err
	}
	if !supported {
		if isReadOnlyWorkspaceOperation(reason, rawArgs) {
			return nil, nil
		}
		// This is called only after an authorized dangerous tool. Do not leave an
		// older file-edit checkpoint looking like the last mutation.
		clearWorkspaceCheckpoint()
		return nil, err
	}
	clearWorkspaceCheckpoint()
	if len(paths) == 0 || len(paths) > checkpointMaxFiles {
		return nil, fmt.Errorf("checkpoint target count must be between 1 and %d", checkpointMaxFiles)
	}
	checkpoint := &WorkspaceCheckpoint{Root: root, Reason: reason}
	seen := make(map[string]bool, len(paths))
	total := 0
	for _, input := range paths {
		path, rel, err := checkpointPath(root, input)
		if err != nil {
			return nil, err
		}
		if seen[rel] {
			continue
		}
		seen[rel] = true
		entry := checkpointEntry{Path: rel}
		info, data, err := readCheckpointFile(path)
		if err == nil {
			if total+len(data) > checkpointMaxTotal {
				return nil, fmt.Errorf("checkpoint data exceeds the %d-byte limit", checkpointMaxTotal)
			}
			total += len(data)
			entry.Before, entry.BeforeMode, entry.BeforeExist = data, uint32(info.Mode().Perm()), true
		} else if !errors.Is(err, os.ErrNotExist) {
			return nil, err
		}
		checkpoint.Entries = append(checkpoint.Entries, entry)
	}
	return checkpoint, nil
}

func isReadOnlyCodeEditorCall(rawArgs []byte) bool {
	var args struct {
		Action string `json:"action"`
	}
	return json.Unmarshal(rawArgs, &args) == nil && strings.EqualFold(args.Action, "read")
}

func isReadOnlyWorkspaceOperation(tool string, rawArgs []byte) bool {
	if tool == "code_editor" {
		return isReadOnlyCodeEditorCall(rawArgs)
	}
	if tool != "run_terminal_command" && tool != "shell_exec" {
		return false
	}
	return IsSafeReadCommand(extractToolDetail(tool, rawArgs))
}

// CompleteWorkspaceCheckpoint records the resulting state for compare-before-restore.
func CompleteWorkspaceCheckpoint(checkpoint *WorkspaceCheckpoint) error {
	if checkpoint == nil {
		return nil
	}
	for i := range checkpoint.Entries {
		entry := &checkpoint.Entries[i]
		path, _, err := checkpointPath(checkpoint.Root, filepath.Join(checkpoint.Root, entry.Path))
		if err != nil {
			return err
		}
		info, data, err := readCheckpointFile(path)
		if errors.Is(err, os.ErrNotExist) {
			entry.AfterExist = false
			continue
		}
		if err != nil {
			return err
		}
		sum := sha256.Sum256(data)
		entry.AfterHash = fmt.Sprintf("%x", sum[:])
		entry.AfterMode = uint32(info.Mode().Perm())
		entry.AfterExist = true
	}
	changedEntries := make([]checkpointEntry, 0, len(checkpoint.Entries))
	for _, entry := range checkpoint.Entries {
		if entry.BeforeExist != entry.AfterExist || entry.BeforeExist && (entry.AfterHash != hashBytes(entry.Before) || entry.BeforeMode != entry.AfterMode) {
			changedEntries = append(changedEntries, entry)
		}
	}
	if len(changedEntries) > 0 {
		checkpoint.Entries = changedEntries
		checkpointState.Lock()
		checkpointState.last = checkpoint
		checkpointState.Unlock()
	}
	return nil
}

// RestoreLastCheckpoint restores only paths changed by the last known file edit,
// and only while every current file still matches the recorded post-edit state.
// Checkpoints live for the current process only. The hash check prevents replacing
// edits already present at restore time; it is not a filesystem lock, and restoring
// several files is not an atomic transaction.
func RestoreLastCheckpoint() error {
	checkpointState.Lock()
	defer checkpointState.Unlock()
	checkpoint := checkpointState.last
	if checkpoint == nil {
		return fmt.Errorf("no restorable GoBot file-edit checkpoint is available; shell mutations and other unknown paths are not captured")
	}
	currentRoot, err := filepath.Abs(".")
	if err != nil {
		return err
	}
	currentRoot, err = filepath.EvalSymlinks(currentRoot)
	if err != nil {
		return err
	}
	if currentRoot != checkpoint.Root {
		return fmt.Errorf("refusing restore: checkpoint belongs to workspace %q, current workspace is %q", checkpoint.Root, currentRoot)
	}
	paths := make([]string, len(checkpoint.Entries))
	for i, entry := range checkpoint.Entries {
		path, _, err := checkpointPath(checkpoint.Root, filepath.Join(checkpoint.Root, entry.Path))
		if err != nil {
			return err
		}
		paths[i] = path
		info, data, err := readCheckpointFile(path)
		if errors.Is(err, os.ErrNotExist) {
			if entry.AfterExist {
				return fmt.Errorf("refusing restore: %q changed after the checkpoint", entry.Path)
			}
			continue
		}
		if err != nil {
			return fmt.Errorf("refusing restore: %q is no longer a regular file", entry.Path)
		}
		if !entry.AfterExist {
			return fmt.Errorf("refusing restore: %q changed after the checkpoint", entry.Path)
		}
		sum := sha256.Sum256(data)
		if fmt.Sprintf("%x", sum[:]) != entry.AfterHash || uint32(info.Mode().Perm()) != entry.AfterMode {
			return fmt.Errorf("refusing restore: %q changed after the checkpoint", entry.Path)
		}
	}
	for i, entry := range checkpoint.Entries {
		if entry.BeforeExist {
			if err := atomicCheckpointWrite(paths[i], entry.Before, os.FileMode(entry.BeforeMode)); err != nil {
				return err
			}
		} else if err := os.Remove(paths[i]); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	checkpointState.last = nil
	return nil
}

func checkpointTargetPaths(tool string, rawArgs []byte, workspaceRoot string) ([]string, bool, error) {
	var args map[string]json.RawMessage
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return nil, false, err
	}
	readString := func(keys ...string) string {
		for _, key := range keys {
			var value string
			if json.Unmarshal(args[key], &value) == nil && strings.TrimSpace(value) != "" {
				return value
			}
		}
		return ""
	}
	switch tool {
	case "write_file":
		return []string{readString("path", "filepath")}, true, nil
	case "modify_file_regex":
		return []string{readString("filepath", "path")}, true, nil
	case "code_editor":
		var action string
		_ = json.Unmarshal(args["action"], &action)
		if strings.EqualFold(action, "read") {
			return nil, false, nil
		}
		return []string{readString("filepath", "path")}, true, nil
	case "batch_write_files":
		var files []struct {
			Filepath string `json:"filepath"`
			Path     string `json:"path"`
		}
		if err := json.Unmarshal(args["files"], &files); err != nil {
			return nil, true, err
		}
		paths := make([]string, 0, len(files))
		for _, file := range files {
			path := file.Filepath
			if path == "" {
				path = file.Path
			}
			paths = append(paths, path)
		}
		return paths, true, nil
	case "apply_patch":
		paths, err := tools.ExportPatchTargetPaths(json.RawMessage(rawArgs), workspaceRoot)
		return paths, true, err
	default:
		return nil, false, nil
	}
}

func checkpointPath(root, input string) (string, string, error) {
	if strings.TrimSpace(input) == "" {
		return "", "", fmt.Errorf("checkpoint target path is empty")
	}
	path := input
	if !filepath.IsAbs(path) {
		path = filepath.Join(root, path)
	}
	path, err := filepath.Abs(filepath.Clean(path))
	if err != nil {
		return "", "", err
	}
	rel, err := filepath.Rel(root, path)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", "", fmt.Errorf("checkpoint target %q is outside the workspace", input)
	}
	for parent := filepath.Dir(path); ; parent = filepath.Dir(parent) {
		resolvedParent, resolveErr := filepath.EvalSymlinks(parent)
		if resolveErr == nil {
			resolvedRel, relErr := filepath.Rel(root, resolvedParent)
			if relErr != nil || resolvedRel == ".." || strings.HasPrefix(resolvedRel, ".."+string(filepath.Separator)) {
				return "", "", fmt.Errorf("checkpoint target %q resolves outside the workspace", input)
			}
			break
		}
		if !errors.Is(resolveErr, os.ErrNotExist) {
			return "", "", resolveErr
		}
		next := filepath.Dir(parent)
		if next == parent {
			return "", "", resolveErr
		}
	}
	return path, rel, nil
}

func hashBytes(data []byte) string {
	sum := sha256.Sum256(data)
	return fmt.Sprintf("%x", sum[:])
}

func clearWorkspaceCheckpoint() {
	checkpointState.Lock()
	checkpointState.last = nil
	checkpointState.Unlock()
}

func readCheckpointFile(path string) (os.FileInfo, []byte, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return nil, nil, err
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return nil, nil, fmt.Errorf("checkpoint target %q is not a regular file", path)
	}
	if info.Size() > checkpointMaxFile {
		return nil, nil, fmt.Errorf("checkpoint target %q exceeds the %d-byte file limit", path, checkpointMaxFile)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer f.Close()
	openedInfo, err := f.Stat()
	if err != nil {
		return nil, nil, err
	}
	if !os.SameFile(info, openedInfo) {
		return nil, nil, fmt.Errorf("checkpoint target %q changed while being read", path)
	}
	data, err := io.ReadAll(io.LimitReader(f, checkpointMaxFile+1))
	if err != nil {
		return nil, nil, err
	}
	if len(data) > checkpointMaxFile {
		return nil, nil, fmt.Errorf("checkpoint target %q exceeds the %d-byte file limit", path, checkpointMaxFile)
	}
	return info, data, nil
}

func atomicCheckpointWrite(path string, data []byte, mode os.FileMode) error {
	dir := filepath.Dir(path)
	tmp, err := os.CreateTemp(dir, ".gobot-checkpoint-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if _, err := tmp.Write(data); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Chmod(mode); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpName, path)
}
