package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"

	"gobot/pkg/agent"
	"gobot/pkg/types"
)

const (
	forkMaxStateFileBytes = 16 << 20
	forkMaxArtifactBytes  = 32 << 20
	forkMaxArtifactTotal  = 128 << 20
)

var forkLabelRE = regexp.MustCompile(`^[A-Za-z0-9][A-Za-z0-9 _-]{0,47}$`)

// SessionFork describes an independent child session created from a complete
// snapshot of a parent's transcript and safe, durable session state.
type SessionFork struct {
	ID       string
	Dir      string
	Label    string
	ParentID string
}

type forkMetadata struct {
	Version   int       `json:"version"`
	ID        string    `json:"id"`
	ParentID  string    `json:"parent_id"`
	Label     string    `json:"label,omitempty"`
	CreatedAt time.Time `json:"created_at"`
}

// forkSession creates a new session directory atomically. Its transcript is a
// deep copy; immutable tool artifacts keep their IDs so transcript references
// continue to resolve in the child. Runtime handles and transient input history
// are deliberately not copied.
func forkSession(ctx context.Context, sessionsRoot, parentSessionDir, label string, messages []types.Message) (SessionFork, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return SessionFork{}, err
	}
	if strings.TrimSpace(sessionsRoot) == "" || strings.TrimSpace(parentSessionDir) == "" {
		return SessionFork{}, errors.New("session root and parent session directory are required")
	}
	if len(messages) == 0 {
		return SessionFork{}, errors.New("cannot fork an empty session history")
	}
	if err := validateForkHistory(messages); err != nil {
		return SessionFork{}, err
	}
	cleanLabel, slug, err := normalizeForkLabel(label)
	if err != nil {
		return SessionFork{}, err
	}
	parentAbs, err := filepath.Abs(parentSessionDir)
	if err != nil {
		return SessionFork{}, fmt.Errorf("resolve parent session directory: %w", err)
	}
	parentInfo, err := os.Lstat(parentAbs)
	if err != nil {
		return SessionFork{}, fmt.Errorf("inspect parent session directory: %w", err)
	}
	if !parentInfo.IsDir() || parentInfo.Mode()&os.ModeSymlink != 0 {
		return SessionFork{}, errors.New("parent session path must be a regular directory, not a symlink")
	}
	parentAbs, err = filepath.EvalSymlinks(parentAbs)
	if err != nil {
		return SessionFork{}, fmt.Errorf("resolve parent session directory: %w", err)
	}

	if err := os.MkdirAll(sessionsRoot, 0700); err != nil {
		return SessionFork{}, fmt.Errorf("create sessions directory: %w", err)
	}
	rootAbs, err := filepath.Abs(sessionsRoot)
	if err != nil {
		return SessionFork{}, fmt.Errorf("resolve sessions directory: %w", err)
	}
	rootInfo, err := os.Lstat(rootAbs)
	if err != nil || !rootInfo.IsDir() || rootInfo.Mode()&os.ModeSymlink != 0 {
		if err == nil {
			err = errors.New("sessions path is not a regular directory")
		}
		return SessionFork{}, fmt.Errorf("inspect sessions directory: %w", err)
	}
	rootAbs, err = filepath.EvalSymlinks(rootAbs)
	if err != nil {
		return SessionFork{}, fmt.Errorf("resolve sessions directory: %w", err)
	}
	if !pathWithin(rootAbs, parentAbs) || rootAbs == parentAbs {
		return SessionFork{}, errors.New("parent session directory must be inside the sessions directory")
	}
	parentID := filepath.Base(filepath.Clean(parentAbs))
	for attempt := 0; attempt < 8; attempt++ {
		if err := ctx.Err(); err != nil {
			return SessionFork{}, err
		}
		var nonce [12]byte
		if _, err := rand.Read(nonce[:]); err != nil {
			return SessionFork{}, fmt.Errorf("generate session ID: %w", err)
		}
		suffix := hex.EncodeToString(nonce[:])
		id := "fork-" + slug + "-" + suffix
		if cleanLabel == "" {
			id = "fork-" + suffix
		}
		finalDir := filepath.Join(rootAbs, id)
		if _, err := os.Lstat(finalDir); err == nil {
			continue
		} else if !errors.Is(err, os.ErrNotExist) {
			return SessionFork{}, fmt.Errorf("check new session path: %w", err)
		}
		tmpDir, err := os.MkdirTemp(rootAbs, ".session-fork-*")
		if err != nil {
			return SessionFork{}, fmt.Errorf("create temporary fork directory: %w", err)
		}
		committed := false
		defer func() {
			if !committed {
				_ = os.RemoveAll(tmpDir)
			}
		}()
		if err := writeForkFiles(ctx, parentAbs, tmpDir, id, parentID, cleanLabel, messages); err != nil {
			return SessionFork{}, err
		}
		if err := ctx.Err(); err != nil {
			return SessionFork{}, err
		}
		if err := os.Rename(tmpDir, finalDir); err != nil {
			if errors.Is(err, os.ErrExist) {
				continue
			}
			return SessionFork{}, fmt.Errorf("publish forked session: %w", err)
		}
		committed = true
		return SessionFork{ID: id, Dir: finalDir, Label: cleanLabel, ParentID: parentID}, nil
	}
	return SessionFork{}, errors.New("could not allocate a unique session ID")
}

func normalizeForkLabel(label string) (clean, slug string, err error) {
	clean = strings.TrimSpace(label)
	if clean == "" {
		return "", "", nil
	}
	if !forkLabelRE.MatchString(clean) || strings.Contains(clean, "..") {
		return "", "", errors.New("fork label must start with a letter or digit and contain only letters, digits, spaces, underscores, or hyphens (up to 48 characters)")
	}
	slug = strings.ToLower(strings.ReplaceAll(strings.ReplaceAll(clean, " ", "-"), "_", "-"))
	for strings.Contains(slug, "--") {
		slug = strings.ReplaceAll(slug, "--", "-")
	}
	return clean, strings.Trim(slug, "-"), nil
}

func validateForkHistory(messages []types.Message) error {
	type pendingCall struct{ name string }
	allCalls := make(map[string]bool)
	outstanding := make(map[string]pendingCall)
	for i, message := range messages {
		if len(message.ToolCalls) > 0 && message.Role != "assistant" {
			return fmt.Errorf("cannot fork history: message %d has tool calls but role %q is not assistant", i, message.Role)
		}
		if message.Role == "tool" {
			if strings.TrimSpace(message.ToolCallID) == "" {
				return fmt.Errorf("cannot fork history: tool message %d has no tool_call_id", i)
			}
			call, ok := outstanding[message.ToolCallID]
			if !ok {
				return fmt.Errorf("cannot fork history: tool result %q is unmatched or out of order", message.ToolCallID)
			}
			if message.Name != "" && call.name != "" && message.Name != call.name {
				return fmt.Errorf("cannot fork history: tool result %q names %q but its call names %q", message.ToolCallID, message.Name, call.name)
			}
			delete(outstanding, message.ToolCallID)
			continue
		}
		if len(outstanding) > 0 {
			return fmt.Errorf("cannot fork history: message %d interrupts an unresolved assistant tool-call group", i)
		}
		if message.Role == "assistant" && len(message.ToolCalls) > 0 {
			for _, call := range message.ToolCalls {
				if strings.TrimSpace(call.ID) == "" {
					return fmt.Errorf("cannot fork history: assistant message %d has a tool call without an ID", i)
				}
				if allCalls[call.ID] {
					return fmt.Errorf("cannot fork history: tool call ID %q is duplicated", call.ID)
				}
				allCalls[call.ID] = true
				outstanding[call.ID] = pendingCall{name: call.Function.Name}
			}
		}
	}
	if len(outstanding) > 0 {
		for id := range outstanding {
			return fmt.Errorf("cannot fork history: tool call %q has no result", id)
		}
	}
	return nil
}

func writeForkFiles(ctx context.Context, parentDir, targetDir, id, parentID, label string, messages []types.Message) error {
	// JSON round-tripping provides a deep copy of nested tool calls and their
	// argument strings while retaining the canonical message field boundaries.
	encodedHistory, err := json.Marshal(messages)
	if err != nil {
		return fmt.Errorf("encode session history: %w", err)
	}
	var copied []types.Message
	if err := json.Unmarshal(encodedHistory, &copied); err != nil {
		return fmt.Errorf("copy session history: %w", err)
	}
	encodedHistory, err = json.MarshalIndent(copied, "", "  ")
	if err != nil {
		return fmt.Errorf("format session history: %w", err)
	}
	if len(encodedHistory) > forkMaxStateFileBytes {
		return fmt.Errorf("session history exceeds the %d byte fork limit", forkMaxStateFileBytes)
	}
	if err := writePrivateFile(filepath.Join(targetDir, "history.json"), encodedHistory); err != nil {
		return fmt.Errorf("write fork history: %w", err)
	}
	metadata, err := json.MarshalIndent(forkMetadata{Version: 1, ID: id, ParentID: parentID, Label: label, CreatedAt: time.Now().UTC()}, "", "  ")
	if err != nil {
		return fmt.Errorf("encode fork metadata: %w", err)
	}
	if err := writePrivateFile(filepath.Join(targetDir, "fork.json"), metadata); err != nil {
		return fmt.Errorf("write fork metadata: %w", err)
	}
	for _, name := range []string{"system_prompt.md", "context_pins.json", "tool_profile.json"} {
		if err := copyBoundedRegularFile(ctx, filepath.Join(parentDir, name), filepath.Join(targetDir, name), forkMaxStateFileBytes, true); err != nil {
			return fmt.Errorf("copy session %s: %w", name, err)
		}
	}
	if err := copyForkTaskState(ctx, parentDir, targetDir, id); err != nil {
		return err
	}
	if err := copyForkArtifacts(ctx, filepath.Join(parentDir, "artifacts"), filepath.Join(targetDir, "artifacts")); err != nil {
		return err
	}
	return nil
}

func copyForkTaskState(ctx context.Context, parentDir, targetDir, newID string) error {
	source := filepath.Join(parentDir, "task_state.json")
	data, err := readBoundedRegularFile(ctx, source, 1<<20, true)
	if err != nil || data == nil {
		if errors.Is(err, os.ErrNotExist) || err == nil {
			return nil
		}
		return fmt.Errorf("copy session task state: %w", err)
	}
	var state agent.TaskState
	if err := json.Unmarshal(data, &state); err != nil {
		return fmt.Errorf("decode session task state: %w", err)
	}
	state.SessionID = newID
	if state.Status == agent.TaskRunning {
		state.Status = agent.TaskPending
		state.Reason = "This task was running in the parent session. It was reset to pending in the fork; the parent's task was not resumed."
		state.Question = nil
	}
	for i := range state.Steps {
		if state.Steps[i].Status == agent.TaskRunning {
			state.Steps[i].Status = agent.TaskPending
			state.Steps[i].Reason = "This step was running in the parent session and was reset to pending in the fork."
		}
	}
	state.UpdatedAt = time.Now().UTC()
	updated, err := json.MarshalIndent(state, "", "  ")
	if err != nil {
		return fmt.Errorf("encode fork task state: %w", err)
	}
	if err := writePrivateFile(filepath.Join(targetDir, "task_state.json"), updated); err != nil {
		return fmt.Errorf("write fork task state: %w", err)
	}
	return nil
}

func copyForkArtifacts(ctx context.Context, sourceDir, targetDir string) error {
	info, err := os.Lstat(sourceDir)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("inspect session artifacts: %w", err)
	}
	if !info.IsDir() || info.Mode()&os.ModeSymlink != 0 {
		return errors.New("session artifacts path must be a regular directory")
	}
	entries, err := os.ReadDir(sourceDir)
	if err != nil {
		return fmt.Errorf("list session artifacts: %w", err)
	}
	if err := os.Mkdir(targetDir, 0700); err != nil {
		return fmt.Errorf("create fork artifacts directory: %w", err)
	}
	var total int64
	for _, entry := range entries {
		if err := ctx.Err(); err != nil {
			return err
		}
		if entry.IsDir() || filepath.Ext(entry.Name()) != ".txt" || strings.Contains(entry.Name(), string(os.PathSeparator)) {
			return fmt.Errorf("unsupported entry in artifact directory: %q", entry.Name())
		}
		data, err := readBoundedRegularFile(ctx, filepath.Join(sourceDir, entry.Name()), forkMaxArtifactBytes, false)
		if err != nil {
			return fmt.Errorf("read artifact %q: %w", entry.Name(), err)
		}
		total += int64(len(data))
		if total > forkMaxArtifactTotal {
			return fmt.Errorf("session artifacts exceed the %d byte fork limit", forkMaxArtifactTotal)
		}
		if err := writePrivateFile(filepath.Join(targetDir, entry.Name()), data); err != nil {
			return fmt.Errorf("copy artifact %q: %w", entry.Name(), err)
		}
	}
	return nil
}

func copyBoundedRegularFile(ctx context.Context, source, target string, max int64, optional bool) error {
	data, err := readBoundedRegularFile(ctx, source, max, optional)
	if err != nil || data == nil {
		return err
	}
	return writePrivateFile(target, data)
}

func readBoundedRegularFile(ctx context.Context, path string, max int64, optional bool) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	info, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) && optional {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Mode()&os.ModeSymlink != 0 {
		return nil, fmt.Errorf("%s is not a regular file", filepath.Base(path))
	}
	if info.Size() > max {
		return nil, fmt.Errorf("%s exceeds the %d byte fork limit", filepath.Base(path), max)
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	openedInfo, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !os.SameFile(info, openedInfo) || !openedInfo.Mode().IsRegular() {
		return nil, fmt.Errorf("%s changed while opening", filepath.Base(path))
	}
	data, err := io.ReadAll(io.LimitReader(f, max+1))
	if err != nil {
		return nil, err
	}
	if int64(len(data)) > max {
		return nil, fmt.Errorf("%s exceeds the %d byte fork limit", filepath.Base(path), max)
	}
	return data, nil
}

func writePrivateFile(path string, data []byte) error {
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	if _, err := f.Write(data); err != nil {
		_ = f.Close()
		return err
	}
	if err := f.Sync(); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}
