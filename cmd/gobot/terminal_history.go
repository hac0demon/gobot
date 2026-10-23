package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"syscall"
)

const (
	terminalHistoryFilename      = "input_history.json"
	terminalHistoryMaxItems      = 500
	terminalHistoryMaxFileBytes  = 512 * 1024
	terminalHistoryMaxEntryBytes = 64 * 1024
)

type terminalHistoryFile struct {
	Version int      `json:"version"`
	Entries []string `json:"entries"`
}

// terminalHistory keeps user-submitted prompt text only. Assistant responses
// and tool results are part of model/session history and never enter this file.
type terminalHistory struct {
	mu       sync.Mutex
	path     string
	disabled bool
	entries  []string
}

var activeTerminalHistory = newTerminalHistory("", true)

func newTerminalHistory(path string, disabled bool) *terminalHistory {
	return &terminalHistory{path: path, disabled: disabled}
}

// configureTerminalHistory loads the history associated with the project root.
// GOBOT_HISTORY=0 disables disk persistence and starts an in-memory-only history.
func configureTerminalHistory(projectRoot string) error {
	if strings.TrimSpace(projectRoot) == "" {
		return errors.New("terminal history requires a project root")
	}
	path := filepath.Join(projectRoot, ".gobot", terminalHistoryFilename)
	disabled := os.Getenv("GOBOT_HISTORY") == "0"
	history := newTerminalHistory(path, disabled)
	if !disabled {
		if err := history.load(); err != nil {
			// Retain the configured in-memory history so the UI can keep running.
			// A failed/corrupt file is never replaced by a later save.
			activeTerminalHistory = history
			return err
		}
	}
	activeTerminalHistory = history
	return nil
}

// terminalHistoryEntries returns a snapshot suitable for input navigation.
func terminalHistoryEntries() []string {
	return activeTerminalHistory.entriesSnapshot()
}

// rememberTerminalInput stores one successfully submitted prompt. An entry
// larger than terminalHistoryMaxEntryBytes is omitted from history without
// altering the actual submitted command.
func rememberTerminalInput(text string) error {
	return activeTerminalHistory.remember(text)
}

func (h *terminalHistory) entriesSnapshot() []string {
	h.mu.Lock()
	defer h.mu.Unlock()
	return append([]string(nil), h.entries...)
}

func (h *terminalHistory) load() error {
	h.mu.Lock()
	defer h.mu.Unlock()
	return h.withFileLock(func() error {
		entries, err := h.readEntries()
		if err != nil {
			return err
		}
		h.entries = entries
		return nil
	})
}

func (h *terminalHistory) remember(text string) error {
	if strings.TrimSpace(text) == "" || len(text) > terminalHistoryMaxEntryBytes {
		return nil
	}

	h.mu.Lock()
	defer h.mu.Unlock()
	if h.disabled {
		h.entries = appendHistoryEntry(h.entries, text)
		return nil
	}

	err := h.withFileLock(func() error {
		entries, err := h.readEntries()
		if err != nil {
			return err
		}
		entries = appendHistoryEntry(entries, text)
		retained, err := h.writeEntries(entries)
		if err != nil {
			return err
		}
		h.entries = retained
		return nil
	})
	if err != nil {
		// Keep the current process useful after a transient I/O error. In
		// particular, read/parse errors never fall through to overwrite the file.
		h.entries = appendHistoryEntry(h.entries, text)
	}
	return err
}

func appendHistoryEntry(entries []string, text string) []string {
	if len(entries) > 0 && entries[len(entries)-1] == text {
		return entries
	}
	entries = append(entries, text)
	if len(entries) > terminalHistoryMaxItems {
		entries = append([]string(nil), entries[len(entries)-terminalHistoryMaxItems:]...)
	}
	return entries
}

func (h *terminalHistory) readEntries() ([]string, error) {
	fileHandle, err := os.Open(h.path)
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read terminal history: %w", err)
	}
	defer fileHandle.Close()
	info, err := fileHandle.Stat()
	if err != nil {
		return nil, fmt.Errorf("stat terminal history: %w", err)
	}
	if info.Size() > terminalHistoryMaxFileBytes {
		return nil, fmt.Errorf("terminal history exceeds %d bytes", terminalHistoryMaxFileBytes)
	}
	data, err := io.ReadAll(io.LimitReader(fileHandle, terminalHistoryMaxFileBytes+1))
	if err != nil {
		return nil, fmt.Errorf("read terminal history: %w", err)
	}
	if len(data) > terminalHistoryMaxFileBytes {
		return nil, fmt.Errorf("terminal history exceeds %d bytes", terminalHistoryMaxFileBytes)
	}
	var file terminalHistoryFile
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(&file); err != nil {
		return nil, fmt.Errorf("parse terminal history: %w", err)
	}
	var trailing any
	if err := decoder.Decode(&trailing); err != io.EOF {
		if err == nil {
			return nil, errors.New("parse terminal history: unexpected trailing value")
		}
		return nil, fmt.Errorf("parse terminal history: %w", err)
	}
	if file.Version != 1 {
		return nil, fmt.Errorf("unsupported terminal history version %d", file.Version)
	}
	if len(file.Entries) > terminalHistoryMaxItems {
		return nil, fmt.Errorf("terminal history contains more than %d entries", terminalHistoryMaxItems)
	}
	for _, entry := range file.Entries {
		if len(entry) > terminalHistoryMaxEntryBytes {
			return nil, errors.New("terminal history contains an oversized entry")
		}
	}
	return file.Entries, nil
}

func (h *terminalHistory) writeEntries(entries []string) ([]string, error) {
	entries = append([]string(nil), entries...)
	for len(entries) > 0 {
		data, err := json.Marshal(terminalHistoryFile{Version: 1, Entries: entries})
		if err != nil {
			return nil, fmt.Errorf("encode terminal history: %w", err)
		}
		if len(data) <= terminalHistoryMaxFileBytes {
			if err := h.atomicWrite(data); err != nil {
				return nil, err
			}
			return entries, nil
		}
		// Drop oldest items until the encoded JSON fits the byte budget.
		entries = entries[1:]
	}
	data, err := json.Marshal(terminalHistoryFile{Version: 1, Entries: []string{}})
	if err != nil {
		return nil, fmt.Errorf("encode empty terminal history: %w", err)
	}
	if err := h.atomicWrite(data); err != nil {
		return nil, err
	}
	return []string{}, nil
}

func (h *terminalHistory) atomicWrite(data []byte) error {
	dir := filepath.Dir(h.path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("create terminal history directory: %w", err)
	}
	temp, err := os.CreateTemp(dir, ".input_history-*.tmp")
	if err != nil {
		return fmt.Errorf("create terminal history temp file: %w", err)
	}
	tempName := temp.Name()
	defer os.Remove(tempName)
	if err := temp.Chmod(0o600); err != nil {
		temp.Close()
		return fmt.Errorf("set terminal history permissions: %w", err)
	}
	if _, err := temp.Write(data); err != nil {
		temp.Close()
		return fmt.Errorf("write terminal history: %w", err)
	}
	if err := temp.Sync(); err != nil {
		temp.Close()
		return fmt.Errorf("sync terminal history: %w", err)
	}
	if err := temp.Close(); err != nil {
		return fmt.Errorf("close terminal history: %w", err)
	}
	if err := os.Rename(tempName, h.path); err != nil {
		return fmt.Errorf("replace terminal history: %w", err)
	}
	if dirFile, err := os.Open(dir); err == nil {
		_ = dirFile.Sync()
		_ = dirFile.Close()
	}
	return nil
}

func (h *terminalHistory) withFileLock(fn func() error) error {
	dir := filepath.Dir(h.path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("create terminal history directory: %w", err)
	}
	lock, err := os.OpenFile(h.path+".lock", os.O_CREATE|os.O_RDWR, 0o600)
	if err != nil {
		return fmt.Errorf("open terminal history lock: %w", err)
	}
	defer lock.Close()
	if err := syscall.Flock(int(lock.Fd()), syscall.LOCK_EX); err != nil {
		return fmt.Errorf("lock terminal history: %w", err)
	}
	defer syscall.Flock(int(lock.Fd()), syscall.LOCK_UN)
	return fn()
}
