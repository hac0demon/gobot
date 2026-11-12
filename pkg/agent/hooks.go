package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"time"
)

const (
	maxHookTimeout     = 5 * time.Minute
	maxHookLogBytes    = 512 * 1024
	maxHookOutputBytes = 8 * 1024
	maxHookConfigBytes = 64 * 1024
)

// HookConfig is an explicit project-local opt-in. Commands are argv arrays and never use a shell.
type HookConfig struct {
	Hooks []HookDefinition `json:"hooks"`
}

type HookDefinition struct {
	Event          string   `json:"event"`
	Command        []string `json:"command"`
	CWD            string   `json:"cwd,omitempty"`
	TimeoutSeconds int      `json:"timeout_seconds,omitempty"`
}

type HookRunRecord struct {
	Event     string    `json:"event"`
	Command   []string  `json:"command"`
	CWD       string    `json:"cwd"`
	StartedAt time.Time `json:"started_at"`
	Duration  string    `json:"duration"`
	ExitCode  int       `json:"exit_code"`
	TimedOut  bool      `json:"timed_out,omitempty"`
	Output    string    `json:"output,omitempty"`
	Error     string    `json:"error,omitempty"`
}

// HookRunner loads only .gobot/hooks.json and records bounded execution details in the session.
type HookRunner struct {
	ProjectDir string
	SessionDir string
	Security   *SecurityGuard
	config     HookConfig
	loaded     bool
}

func NewHookRunner(projectDir, sessionDir string, security *SecurityGuard) *HookRunner {
	return &HookRunner{ProjectDir: projectDir, SessionDir: sessionDir, Security: security}
}

func (h *HookRunner) load() error {
	if h == nil || h.loaded {
		return nil
	}
	path := filepath.Join(h.ProjectDir, ".gobot", "hooks.json")
	pathInfo, err := os.Lstat(path)
	if errors.Is(err, os.ErrNotExist) {
		h.loaded = true
		return nil
	}
	if err != nil {
		return fmt.Errorf("stat hooks config %s: %w", path, err)
	}
	if !pathInfo.Mode().IsRegular() {
		return fmt.Errorf("hooks config %s is not a regular file", path)
	}
	if pathInfo.Size() > maxHookConfigBytes {
		return fmt.Errorf("hooks config %s exceeds %d bytes", path, maxHookConfigBytes)
	}
	f, err := os.Open(path)
	if err != nil {
		return fmt.Errorf("read hooks config %s: %w", path, err)
	}
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return fmt.Errorf("stat hooks config %s: %w", path, err)
	}
	if !os.SameFile(pathInfo, info) {
		return fmt.Errorf("hooks config %s changed while opening", path)
	}
	if info.Size() > maxHookConfigBytes {
		return fmt.Errorf("hooks config %s exceeds %d bytes", path, maxHookConfigBytes)
	}
	b, err := io.ReadAll(io.LimitReader(f, maxHookConfigBytes+1))
	if err != nil {
		return fmt.Errorf("read hooks config %s: %w", path, err)
	}
	if len(b) > maxHookConfigBytes {
		return fmt.Errorf("hooks config %s exceeds %d bytes", path, maxHookConfigBytes)
	}
	hooks, err := parseHookConfigBytes(b)
	if err != nil {
		return fmt.Errorf("parse hooks config %s: %w", path, err)
	}
	for i, hook := range hooks {
		if !isSupportedHookEvent(hook.Event) {
			return fmt.Errorf("hook %d has unsupported event %q", i, hook.Event)
		}
		if len(hook.Command) == 0 || strings.TrimSpace(hook.Command[0]) == "" {
			return fmt.Errorf("hook %d command must include an executable", i)
		}
		for _, arg := range hook.Command {
			if len(arg) > 4096 {
				return fmt.Errorf("hook %d has an argument exceeding 4096 bytes", i)
			}
		}
		if len(hook.CWD) > 4096 {
			return fmt.Errorf("hook %d cwd exceeds 4096 bytes", i)
		}
		if hook.TimeoutSeconds < 0 || time.Duration(hook.TimeoutSeconds)*time.Second > maxHookTimeout {
			return fmt.Errorf("hook %d timeout must be between 0 and %d seconds", i, int(maxHookTimeout.Seconds()))
		}
	}
	h.config.Hooks = hooks
	h.loaded = true
	return nil
}

// Run executes matching hooks sequentially. A failed hook is returned as a blocking error.
func (h *HookRunner) Run(ctx context.Context, event string) error {
	if h == nil {
		return nil
	}
	if err := h.load(); err != nil {
		return err
	}
	for _, hook := range h.config.Hooks {
		if hook.Event != event {
			continue
		}
		if err := h.runOne(ctx, hook); err != nil {
			return err
		}
	}
	return nil
}

// execHook runs one hook with optional stdin and returns captured stdout,
// stderr, the run record, and a runErr. runErr is nil for a process that ran
// and exited on any exit code; it is non-nil only for an authorization,
// cancellation, timeout, start, or logging failure. Callers decide how to treat
// a non-zero exit code.
func (h *HookRunner) execHook(ctx context.Context, hook HookDefinition, stdin []byte) (stdout string, stderr string, record HookRunRecord, runErr error) {
	cwd := h.ProjectDir
	if hook.CWD != "" {
		if filepath.IsAbs(hook.CWD) {
			cwd = filepath.Clean(hook.CWD)
		} else {
			cwd = filepath.Join(h.ProjectDir, filepath.Clean(hook.CWD))
		}
	}
	if info, err := os.Stat(cwd); err != nil || !info.IsDir() {
		if err == nil {
			err = errors.New("path is not a directory")
		}
		return "", "", record, fmt.Errorf("hook %q has invalid cwd %q: %w", hook.Command[0], cwd, err)
	}
	quoted := make([]string, len(hook.Command))
	for i, arg := range hook.Command {
		quoted[i] = strconv.Quote(arg)
	}
	command := strings.Join(quoted, " ")
	if err := ctx.Err(); err != nil {
		return "", "", record, fmt.Errorf("%s hook canceled before authorization: %w", hook.Event, err)
	}
	if h.Security == nil {
		return "", "", record, errors.New("hook execution could not be authorized: security guard is unavailable")
	}
	if allowed, reason := h.Security.AuthorizeExecutionContext(ctx, "hook:"+hook.Event, true, command); !allowed {
		return "", "", record, fmt.Errorf("hook execution was blocked by security policy: %s", reason)
	}
	timeout := maxHookTimeout
	if hook.TimeoutSeconds > 0 {
		timeout = time.Duration(hook.TimeoutSeconds) * time.Second
	}
	hookCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	started := time.Now().UTC()
	cmd := exec.CommandContext(hookCtx, hook.Command[0], hook.Command[1:]...)
	configureHookProcessGroup(cmd)
	cmd.WaitDelay = 2 * time.Second
	cmd.Cancel = func() error { return terminateHookProcessGroup(cmd) }
	cmd.Dir = cwd
	var outBuf, errBuf boundedBuffer
	cmd.Stdout, cmd.Stderr = &outBuf, &errBuf
	if stdin != nil {
		cmd.Stdin = bytes.NewReader(stdin)
	}
	err := cmd.Start()
	if err == nil {
		defer func() { _ = terminateHookProcessGroup(cmd) }()
		err = cmd.Wait()
	}
	record = HookRunRecord{Event: hook.Event, Command: append([]string(nil), hook.Command...), CWD: cwd, StartedAt: started, Duration: time.Since(started).String(), ExitCode: -1}
	if cmd.ProcessState != nil {
		record.ExitCode = cmd.ProcessState.ExitCode()
	}
	if errors.Is(hookCtx.Err(), context.DeadlineExceeded) {
		record.TimedOut = true
	}
	var exitErr *exec.ExitError
	if err != nil {
		record.Error = err.Error()
		if errors.Is(hookCtx.Err(), context.DeadlineExceeded) || errors.Is(hookCtx.Err(), context.Canceled) {
			runErr = hookCtx.Err()
		} else if !errors.As(err, &exitErr) {
			runErr = err
		}
	}
	stdout = outBuf.String()
	stderr = errBuf.String()
	record.Output = stdout
	if strings.TrimSpace(stderr) != "" {
		record.Output = strings.TrimSpace(stdout + "\n" + stderr)
	}
	if logErr := h.appendRecord(record); logErr != nil {
		if runErr == nil {
			runErr = fmt.Errorf("record hook run: %w", logErr)
		} else {
			runErr = errors.Join(runErr, fmt.Errorf("record hook run: %w", logErr))
		}
	}
	return stdout, stderr, record, runErr
}

func (h *HookRunner) runOne(ctx context.Context, hook HookDefinition) error {
	_, _, record, runErr := h.execHook(ctx, hook, nil)
	if runErr != nil {
		return fmt.Errorf("%s hook %q failed (exit %d, cwd %q): %w", hook.Event, hook.Command[0], record.ExitCode, record.CWD, runErr)
	}
	if record.ExitCode != 0 {
		return fmt.Errorf("%s hook %q failed (exit %d, cwd %q)", hook.Event, hook.Command[0], record.ExitCode, record.CWD)
	}
	return nil
}

func (h *HookRunner) appendRecord(record HookRunRecord) error {
	if h.SessionDir == "" {
		return nil
	}
	if err := os.MkdirAll(h.SessionDir, 0700); err != nil {
		return err
	}
	path := filepath.Join(h.SessionDir, "hook_runs.jsonl")
	line, err := json.Marshal(record)
	if err != nil {
		return err
	}
	line = append(line, '\n')
	if len(line) > maxHookLogBytes {
		line = append(line[:maxHookLogBytes-2], '\n')
	}
	var prior []byte
	if pathInfo, statErr := os.Lstat(path); statErr == nil {
		if !pathInfo.Mode().IsRegular() {
			return fmt.Errorf("hook run log %s is not a regular file", path)
		}
		file, openErr := os.Open(path)
		if openErr != nil {
			return fmt.Errorf("open hook run log %s: %w", path, openErr)
		}
		info, fileStatErr := file.Stat()
		if fileStatErr == nil && !os.SameFile(pathInfo, info) {
			fileStatErr = errors.New("file changed while opening")
		}
		if fileStatErr == nil {
			if info.Size() > maxHookLogBytes {
				_, fileStatErr = file.Seek(info.Size()-maxHookLogBytes, 0)
			}
		}
		if fileStatErr == nil {
			prior, fileStatErr = io.ReadAll(io.LimitReader(file, maxHookLogBytes))
		}
		closeErr := file.Close()
		if fileStatErr != nil {
			return fmt.Errorf("read hook run log %s: %w", path, fileStatErr)
		}
		if closeErr != nil {
			return fmt.Errorf("close hook run log %s: %w", path, closeErr)
		}
	} else if !errors.Is(statErr, os.ErrNotExist) {
		return fmt.Errorf("stat hook run log %s: %w", path, statErr)
	}
	combined := append(prior, line...)
	if len(combined) > maxHookLogBytes {
		combined = append([]byte(nil), combined[len(combined)-maxHookLogBytes:]...)
		if n := bytes.IndexByte(combined, '\n'); n >= 0 {
			combined = combined[n+1:]
		}
	}
	tmp, err := os.CreateTemp(h.SessionDir, ".hook-runs-*.tmp")
	if err != nil {
		return err
	}
	defer os.Remove(tmp.Name())
	if err := tmp.Chmod(0600); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(combined); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

type boundedBuffer struct{ buf []byte }

func (b *boundedBuffer) Write(p []byte) (int, error) {
	n := len(p)
	room := maxHookOutputBytes - len(b.buf)
	if room > 0 {
		if room > len(p) {
			room = len(p)
		}
		b.buf = append(b.buf, p[:room]...)
	}
	return n, nil
}
func (b *boundedBuffer) String() string {
	if len(b.buf) == maxHookOutputBytes {
		return string(b.buf) + "\n[hook output truncated]"
	}
	return string(b.buf)
}
