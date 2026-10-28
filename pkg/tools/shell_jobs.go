package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	shellJobLogLimit     = int64(16 << 20)
	shellJobReadLimit    = 64 << 10
	shellJobInputLimit   = 64 << 10
	shellJobWriteTimeout = 5 * time.Second
)

type shellJob struct {
	id             string
	command        string
	cwd            string
	logPath        string
	stdin          *os.File
	stdinGate      chan struct{}
	stdinClosed    bool
	process        *os.Process
	startedAt      time.Time
	finishedAt     time.Time
	exitCode       *int
	status         string
	done           chan struct{}
	captureErr     string
	logBytes       int64
	totalBytes     int64
	truncated      bool
	sandboxCleanup func()
	mu             sync.Mutex
}

// ShellJobTools manages subprocesses scoped to one session. Logs are capped
// files in sessionDir and are read using byte offsets.
type ShellJobTools struct {
	sessionDir    string
	workspaceRoot string
	jobsDir       string
	mu            sync.Mutex
	jobs          map[string]*shellJob
	closed        bool
	sandbox       *ShellSandbox
}

func NewShellJobTools(sessionDir string, workspaceRoots ...string) (*ShellJobTools, error) {
	if strings.TrimSpace(sessionDir) == "" {
		return nil, errors.New("session directory is required")
	}
	root, err := filepath.Abs(sessionDir)
	if err != nil {
		return nil, err
	}
	jobsDir := filepath.Join(root, "jobs")
	if err := os.MkdirAll(jobsDir, 0700); err != nil {
		return nil, fmt.Errorf("create shell job directory: %w", err)
	}
	workspaceRoot := root
	if len(workspaceRoots) > 0 && strings.TrimSpace(workspaceRoots[0]) != "" {
		workspaceRoot, err = filepath.Abs(workspaceRoots[0])
		if err != nil {
			return nil, err
		}
		workspaceRoot, err = filepath.EvalSymlinks(workspaceRoot)
		if err != nil {
			return nil, err
		}
	}
	return &ShellJobTools{sessionDir: root, workspaceRoot: workspaceRoot, jobsDir: jobsDir, jobs: make(map[string]*shellJob)}, nil
}

// SetSandbox enables sandboxing for newly started shell jobs. Configure it
// before starting jobs; the manager lock also makes concurrent setup safe.
func (t *ShellJobTools) SetSandbox(sandbox *ShellSandbox) {
	t.mu.Lock()
	t.sandbox = sandbox
	t.mu.Unlock()
}

func (t *ShellJobTools) Definitions() []ToolDefinition {
	defs := []ToolDefinition{
		jobDefinition("shell_job_start", "Start a shell command in the session workspace. Background jobs survive request cancellation and stop when the session manager closes.", `{"type":"object","properties":{"command":{"type":"string"},"cwd":{"type":"string"},"timeout_seconds":{"type":"integer","minimum":0},"background":{"type":"boolean"}},"required":["command","cwd"]}`),
		jobDefinition("shell_job_poll", "Check job status and exit code.", `{"type":"object","properties":{"job_id":{"type":"string"}},"required":["job_id"]}`),
		jobDefinition("shell_job_read", "Read a bounded byte range of a job log.", `{"type":"object","properties":{"job_id":{"type":"string"},"offset_bytes":{"type":"integer","minimum":0},"limit_bytes":{"type":"integer","minimum":1}},"required":["job_id"]}`),
		jobDefinition("shell_job_write", "Write up to 64 KiB to a running job's standard input. Writes have a five second timeout and can be canceled.", `{"type":"object","properties":{"job_id":{"type":"string"},"input":{"type":"string","maxLength":65536},"close_stdin":{"type":"boolean"}},"required":["job_id"]}`),
		jobDefinition("shell_job_stop", "Stop a job and its process group.", `{"type":"object","properties":{"job_id":{"type":"string"}},"required":["job_id"]}`),
		jobDefinition("shell_job_list", "List jobs in this session.", `{"type":"object","properties":{}}`),
	}
	return defs
}

func jobDefinition(name, description, schema string) ToolDefinition {
	return ToolDefinition{Type: "function", Function: FunctionDef{Name: name, Description: description, Parameters: json.RawMessage(schema)}}
}

func (t *ShellJobTools) IsDangerous(name string) bool {
	switch name {
	case "shell_job_start", "shell_job_write", "shell_job_stop":
		return true
	default:
		return false
	}
}

func (t *ShellJobTools) ExecuteTool(ctx context.Context, name string, raw json.RawMessage) (string, error) {
	switch name {
	case "shell_job_start":
		return t.start(ctx, raw)
	case "shell_job_poll":
		return t.poll(raw)
	case "shell_job_read":
		return t.read(raw)
	case "shell_job_write":
		return t.write(ctx, raw)
	case "shell_job_stop":
		return t.stop(raw)
	case "shell_job_list":
		return t.list()
	default:
		return "", fmt.Errorf("unknown shell job tool %q", name)
	}
}

func (t *ShellJobTools) start(ctx context.Context, raw json.RawMessage) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("request canceled before job start: %w", err)
	}
	var args struct {
		Command        string `json:"command"`
		CWD            string `json:"cwd"`
		TimeoutSeconds int    `json:"timeout_seconds"`
		Background     bool   `json:"background"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", fmt.Errorf("invalid arguments: %w", err)
	}
	if strings.TrimSpace(args.Command) == "" {
		return "", errors.New("command is required")
	}
	if args.TimeoutSeconds < 0 || args.TimeoutSeconds > 24*60*60 {
		return "", errors.New("timeout_seconds must be between 0 and 86400")
	}
	cwd, err := t.resolveCWD(args.CWD)
	if err != nil {
		return "", err
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("request canceled before job start: %w", err)
	}
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return "", errors.New("shell job manager is closed")
	}
	id := fmt.Sprintf("job-%d", time.Now().UnixNano())
	logPath := filepath.Join(t.jobsDir, id+".log")
	logFile, err := os.OpenFile(logPath, os.O_CREATE|os.O_EXCL|os.O_WRONLY, 0600)
	if err != nil {
		t.mu.Unlock()
		return "", err
	}
	var cmd *exec.Cmd
	var cleanupSandbox func()
	sandbox := t.sandbox
	if sandbox != nil {
		cmd, err = sandbox.CommandInWorkspace(nil, cwd, "/bin/sh", "-lc", args.Command)
		if err != nil {
			_ = logFile.Close()
			t.mu.Unlock()
			return "", err
		}
		cleanupSandbox = func() { sandbox.CleanupCommand(cmd) }
	} else {
		cmd = exec.Command("/bin/sh", "-lc", args.Command)
		cmd.Dir = cwd
	}
	started := false
	defer func() {
		if !started && cleanupSandbox != nil {
			cleanupSandbox()
		}
	}()
	stdinReader, stdinWriter, err := os.Pipe()
	if err != nil {
		_ = logFile.Close()
		t.mu.Unlock()
		return "", err
	}
	cmd.Stdin = stdinReader
	stdout, stdoutWriter, err := os.Pipe()
	if err != nil {
		_ = logFile.Close()
		_ = stdinReader.Close()
		_ = stdinWriter.Close()
		t.mu.Unlock()
		return "", err
	}
	cmd.Stdout = stdoutWriter
	cmd.Stderr = stdoutWriter
	configureProcessGroup(cmd)
	if err := ctx.Err(); err != nil {
		_ = logFile.Close()
		_ = stdinReader.Close()
		_ = stdinWriter.Close()
		_ = stdout.Close()
		_ = stdoutWriter.Close()
		t.mu.Unlock()
		return "", fmt.Errorf("request canceled before job start: %w", err)
	}
	if err := cmd.Start(); err != nil {
		_ = logFile.Close()
		_ = stdinReader.Close()
		_ = stdinWriter.Close()
		_ = stdout.Close()
		_ = stdoutWriter.Close()
		t.mu.Unlock()
		return "", fmt.Errorf("start command: %w", err)
	}
	_ = stdinReader.Close()
	_ = stdoutWriter.Close()
	job := &shellJob{id: id, command: args.Command, cwd: cwd, logPath: logPath, stdin: stdinWriter, stdinGate: make(chan struct{}, 1), process: cmd.Process, startedAt: time.Now(), status: "running", done: make(chan struct{}), sandboxCleanup: cleanupSandbox}
	t.jobs[id] = job
	t.mu.Unlock()
	started = true
	captureDone := make(chan error, 1)
	go func() { captureDone <- t.capture(job, logFile, stdout) }()
	go t.wait(job, cmd, captureDone)
	if args.TimeoutSeconds > 0 {
		go func() {
			timer := time.NewTimer(time.Duration(args.TimeoutSeconds) * time.Second)
			defer timer.Stop()
			select {
			case <-timer.C:
				select {
				case <-job.done:
				default:
					_ = stopProcessGroup(job.process)
				}
			case <-job.done:
			}
		}()
	}
	if !args.Background {
		go func() {
			select {
			case <-ctx.Done():
				select {
				case <-job.done:
				default:
					_ = stopProcessGroup(job.process)
				}
			case <-job.done:
			}
		}()
	}
	return t.jobJSON(job), nil
}

func (t *ShellJobTools) resolveCWD(input string) (string, error) {
	if strings.TrimSpace(input) == "" {
		return "", errors.New("cwd is required")
	}
	p := input
	if !filepath.IsAbs(p) {
		p = filepath.Join(t.workspaceRoot, p)
	}
	p, err := filepath.Abs(filepath.Clean(p))
	if err != nil {
		return "", err
	}
	root, err := filepath.EvalSymlinks(t.workspaceRoot)
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(p)
	if err != nil {
		return "", fmt.Errorf("invalid cwd: %w", err)
	}
	rel, err := filepath.Rel(root, resolved)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", errors.New("cwd must be inside the workspace")
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return "", errors.New("cwd must be a directory")
	}
	return resolved, nil
}

func (t *ShellJobTools) capture(job *shellJob, logFile, stream *os.File) error {
	defer logFile.Close()
	defer stream.Close()
	buf := make([]byte, 32*1024)
	var captureErr error
	for {
		n, e := stream.Read(buf)
		if n > 0 {
			job.mu.Lock()
			job.totalBytes += int64(n)
			remaining := shellJobLogLimit - job.logBytes
			if remaining > 0 {
				writeN := n
				if int64(writeN) > remaining {
					writeN = int(remaining)
				}
				written, writeErr := logFile.Write(buf[:writeN])
				job.logBytes += int64(written)
				if writeErr != nil {
					captureErr = errors.Join(captureErr, writeErr)
				}
				if written < writeN && writeErr == nil {
					captureErr = errors.Join(captureErr, io.ErrShortWrite)
				}
			}
			if job.totalBytes > job.logBytes {
				job.truncated = true
			}
			job.mu.Unlock()
		}
		if e != nil {
			if !errors.Is(e, io.EOF) {
				captureErr = errors.Join(captureErr, e)
			}
			job.mu.Lock()
			if captureErr != nil {
				job.captureErr = captureErr.Error()
			}
			job.mu.Unlock()
			return captureErr
		}
	}
}

func (t *ShellJobTools) wait(job *shellJob, cmd *exec.Cmd, captureDone <-chan error) {
	err := cmd.Wait()
	// The parent shell may exit while descendants remain in its process group,
	// including descendants that redirected output and would otherwise outlive
	// the log reader. Reap the group immediately after observing parent exit.
	groupErr := stopProcessGroup(job.process)
	if job.sandboxCleanup != nil {
		job.sandboxCleanup()
	}
	captureErr := <-captureDone
	_ = job.stdin.Close()
	job.mu.Lock()
	job.stdinClosed = true
	job.finishedAt = time.Now()
	if err == nil && captureErr == nil && groupErr == nil {
		code := 0
		job.exitCode = &code
		job.status = "exited"
	} else {
		var exitErr *exec.ExitError
		if errors.As(err, &exitErr) {
			code := exitErr.ExitCode()
			job.exitCode = &code
			job.status = "exited"
		} else {
			job.status = "failed"
		}
	}
	if captureErr != nil {
		job.captureErr = captureErr.Error()
		job.status = "failed"
	}
	if groupErr != nil {
		job.captureErr = errors.Join(captureErr, groupErr).Error()
		job.status = "failed"
	}
	job.mu.Unlock()
	close(job.done)
}

func (t *ShellJobTools) lookup(id string) (*shellJob, error) {
	if strings.TrimSpace(id) == "" || strings.ContainsAny(id, "/\\") || id == "." || id == ".." {
		return nil, errors.New("invalid job id")
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	j := t.jobs[id]
	if j == nil {
		return nil, fmt.Errorf("unknown job id %q", id)
	}
	return j, nil
}

func (t *ShellJobTools) poll(raw json.RawMessage) (string, error) {
	var a struct {
		ID string `json:"job_id"`
	}
	if err := json.Unmarshal(raw, &a); err != nil {
		return "", err
	}
	j, e := t.lookup(a.ID)
	if e != nil {
		return "", e
	}
	return t.jobJSON(j), nil
}

func (t *ShellJobTools) jobJSON(j *shellJob) string {
	j.mu.Lock()
	defer j.mu.Unlock()
	var code any
	if j.exitCode != nil {
		code = *j.exitCode
	}
	b, _ := json.Marshal(map[string]any{"job_id": j.id, "status": j.status, "exit_code": code, "cwd": j.cwd, "started_at": j.startedAt, "finished_at": j.finishedAt, "log_bytes": j.logBytes, "total_bytes": j.totalBytes, "log_truncated": j.truncated, "capture_error": j.captureErr})
	return string(b)
}

func (t *ShellJobTools) read(raw json.RawMessage) (string, error) {
	var a struct {
		ID     string `json:"job_id"`
		Offset int64  `json:"offset_bytes"`
		Limit  int    `json:"limit_bytes"`
	}
	if e := json.Unmarshal(raw, &a); e != nil {
		return "", e
	}
	if a.Offset < 0 {
		return "", errors.New("offset_bytes must not be negative")
	}
	if a.Limit <= 0 || a.Limit > shellJobReadLimit {
		a.Limit = shellJobReadLimit
	}
	j, e := t.lookup(a.ID)
	if e != nil {
		return "", e
	}
	j.mu.Lock()
	available := j.logBytes
	totalBytes, truncated := j.totalBytes, j.truncated
	j.mu.Unlock()
	if a.Offset > available {
		return "", fmt.Errorf("offset_bytes exceeds available log bytes")
	}
	f, e := os.Open(j.logPath)
	if e != nil {
		return "", e
	}
	defer f.Close()
	readLimit := a.Limit + 4
	remaining := available - a.Offset
	if remaining < int64(readLimit) {
		readLimit = int(remaining)
	}
	buf := make([]byte, readLimit)
	n, e := f.ReadAt(buf, a.Offset)
	if e != nil && e != io.EOF {
		return "", e
	}
	data := buf[:n]
	pageOffset := a.Offset
	if pageOffset > 0 {
		before := len(data)
		data = dropUTF8ContinuationPrefix(data)
		pageOffset += int64(before - len(data))
	}
	page, consumed := boundedArtifactPage(data, a.Limit)
	meta := map[string]any{"job_id": j.id, "offset_bytes": pageOffset, "next_offset_bytes": pageOffset + int64(consumed), "log_bytes": available, "total_bytes": totalBytes, "log_truncated": truncated, "data": page}
	b, _ := json.Marshal(meta)
	return string(b), nil
}

func (t *ShellJobTools) write(ctx context.Context, raw json.RawMessage) (string, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("stdin write canceled before starting: %w", err)
	}
	var a struct {
		ID    string `json:"job_id"`
		Input string `json:"input"`
		Close bool   `json:"close_stdin"`
	}
	if e := json.Unmarshal(raw, &a); e != nil {
		return "", e
	}
	if len(a.Input) > shellJobInputLimit {
		return "", fmt.Errorf("stdin input exceeds %d bytes", shellJobInputLimit)
	}
	j, e := t.lookup(a.ID)
	if e != nil {
		return "", e
	}
	select {
	case j.stdinGate <- struct{}{}:
		defer func() { <-j.stdinGate }()
	case <-ctx.Done():
		return "", fmt.Errorf("stdin write canceled while waiting for another write: %w", ctx.Err())
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("stdin write canceled before starting: %w", err)
	}
	j.mu.Lock()
	if j.status != "running" {
		j.mu.Unlock()
		return "", errors.New("job is not running")
	}
	if j.stdinClosed {
		j.mu.Unlock()
		return "", errors.New("job stdin is closed")
	}
	stdin := j.stdin
	j.mu.Unlock()

	deadline := time.Now().Add(shellJobWriteTimeout)
	if ctxDeadline, ok := ctx.Deadline(); ok && ctxDeadline.Before(deadline) {
		deadline = ctxDeadline
	}
	if err := stdin.SetWriteDeadline(deadline); err != nil {
		return "", fmt.Errorf("set stdin write deadline: %w", err)
	}
	watchStop := make(chan struct{})
	watchDone := make(chan struct{})
	go func() {
		defer close(watchDone)
		select {
		case <-ctx.Done():
			_ = stdin.SetWriteDeadline(time.Now())
		case <-watchStop:
		}
	}()
	written, writeErr := 0, error(nil)
	if a.Input != "" {
		written, writeErr = stdin.Write([]byte(a.Input))
	}
	close(watchStop)
	<-watchDone
	resetErr := stdin.SetWriteDeadline(time.Time{})
	closeStdin := a.Close || writeErr != nil && written > 0
	var closeErr error
	if closeStdin {
		closeErr = stdin.Close()
	}
	j.mu.Lock()
	if closeStdin {
		j.stdinClosed = true
	}
	status := j.status
	stdinClosed := j.stdinClosed
	j.mu.Unlock()
	writeErr = errors.Join(writeErr, resetErr, closeErr)
	if writeErr != nil && ctx.Err() != nil {
		writeErr = errors.Join(writeErr, ctx.Err())
	} else if ctxDeadline, ok := ctx.Deadline(); writeErr != nil && ok && !time.Now().Before(ctxDeadline) {
		writeErr = errors.Join(writeErr, context.DeadlineExceeded)
	}
	result := map[string]any{"job_id": j.id, "status": status, "input_bytes": len(a.Input), "written_bytes": written, "stdin_closed": stdinClosed}
	if writeErr != nil {
		result["write_error"] = writeErr.Error()
	}
	b, _ := json.Marshal(result)
	return string(b), writeErr
}

func (t *ShellJobTools) jobJSONUnlocked(j *shellJob) string {
	var code any
	if j.exitCode != nil {
		code = *j.exitCode
	}
	b, _ := json.Marshal(map[string]any{"job_id": j.id, "status": j.status, "exit_code": code})
	return string(b)
}

func (t *ShellJobTools) stop(raw json.RawMessage) (string, error) {
	var a struct {
		ID string `json:"job_id"`
	}
	if e := json.Unmarshal(raw, &a); e != nil {
		return "", e
	}
	j, e := t.lookup(a.ID)
	if e != nil {
		return "", e
	}
	j.mu.Lock()
	running := j.status == "running"
	p := j.process
	j.mu.Unlock()
	if running {
		if e := stopProcessGroup(p); e != nil && !errors.Is(e, os.ErrProcessDone) {
			return "", e
		}
	}
	return t.jobJSON(j), nil
}

func (t *ShellJobTools) list() (string, error) {
	t.mu.Lock()
	ids := make([]string, 0, len(t.jobs))
	for id := range t.jobs {
		ids = append(ids, id)
	}
	sort.Strings(ids)
	jobs := make([]json.RawMessage, 0, len(ids))
	for _, id := range ids {
		jobs = append(jobs, json.RawMessage(t.jobJSON(t.jobs[id])))
	}
	t.mu.Unlock()
	b, e := json.Marshal(jobs)
	return string(b), e
}

// Close stops every process group and waits for each process to reap.
func (t *ShellJobTools) Close() error {
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return nil
	}
	t.closed = true
	jobs := make([]*shellJob, 0, len(t.jobs))
	for _, j := range t.jobs {
		jobs = append(jobs, j)
	}
	t.mu.Unlock()
	var stopErr error
	for _, j := range jobs {
		j.mu.Lock()
		running := j.status == "running"
		p := j.process
		j.mu.Unlock()
		if running {
			if err := stopProcessGroup(p); err != nil {
				stopErr = errors.Join(stopErr, err)
			}
		}
	}
	deadline := time.Now().Add(5 * time.Second)
	for _, j := range jobs {
		remaining := time.Until(deadline)
		if remaining <= 0 {
			stopErr = errors.Join(stopErr, fmt.Errorf("timed out waiting for job %s to exit", j.id))
			continue
		}
		timer := time.NewTimer(remaining)
		select {
		case <-j.done:
			if !timer.Stop() {
				select {
				case <-timer.C:
				default:
				}
			}
		case <-timer.C:
			stopErr = errors.Join(stopErr, fmt.Errorf("timed out waiting for job %s to exit", j.id))
		}
	}
	return stopErr
}
