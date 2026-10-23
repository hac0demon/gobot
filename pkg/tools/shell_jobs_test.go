package tools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"
)

func newTestShellJobs(t *testing.T) (*ShellJobTools, string) {
	t.Helper()
	root := t.TempDir()
	session := filepath.Join(root, ".gobot", "sessions", "test")
	if err := os.MkdirAll(session, 0700); err != nil {
		t.Fatal(err)
	}
	m, err := NewShellJobTools(session, root)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = m.Close() })
	return m, root
}

func callJob(t *testing.T, m *ShellJobTools, name string, args any) map[string]any {
	t.Helper()
	raw, err := json.Marshal(args)
	if err != nil {
		t.Fatal(err)
	}
	out, err := m.ExecuteTool(context.Background(), name, raw)
	if err != nil {
		t.Fatal(err)
	}
	var result map[string]any
	if err := json.Unmarshal([]byte(out), &result); err != nil {
		t.Fatalf("decode %s result %q: %v", name, out, err)
	}
	return result
}

func waitJob(t *testing.T, m *ShellJobTools, id string) map[string]any {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		result := callJob(t, m, "shell_job_poll", map[string]string{"job_id": id})
		if result["status"] != "running" {
			return result
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("job %s did not finish", id)
	return nil
}

func TestShellJobStartCWDAndNonzeroExit(t *testing.T) {
	m, root := newTestShellJobs(t)
	start := callJob(t, m, "shell_job_start", map[string]any{"command": "pwd; printf '\\nhello'; exit 7", "cwd": ".", "background": true})
	id := start["job_id"].(string)
	finished := waitJob(t, m, id)
	if finished["status"] != "exited" || finished["exit_code"].(float64) != 7 {
		t.Fatalf("unexpected status: %#v", finished)
	}
	read := callJob(t, m, "shell_job_read", map[string]any{"job_id": id, "offset_bytes": 0, "limit_bytes": 1024})
	data := read["data"].(string)
	if !strings.Contains(data, root) || !strings.Contains(data, "hello") {
		t.Fatalf("missing command output %q", data)
	}
	if _, err := m.ExecuteTool(context.Background(), "shell_job_start", json.RawMessage(fmt.Sprintf(`{"command":"pwd","cwd":%q}`, t.TempDir()))); err == nil {
		t.Fatal("cwd outside workspace should be rejected")
	}
}

func TestShellJobStdinAndReadPaging(t *testing.T) {
	m, root := newTestShellJobs(t)
	started := callJob(t, m, "shell_job_start", map[string]any{"command": "read x; printf 'got:%s' \"$x\"", "cwd": root, "background": true})
	id := started["job_id"].(string)
	callJob(t, m, "shell_job_write", map[string]any{"job_id": id, "input": "answer\n", "close_stdin": true})
	waitJob(t, m, id)
	first := callJob(t, m, "shell_job_read", map[string]any{"job_id": id, "offset_bytes": 0, "limit_bytes": 3})
	if first["data"] != "got" || first["next_offset_bytes"].(float64) != 3 {
		t.Fatalf("bad first page: %#v", first)
	}
	second := callJob(t, m, "shell_job_read", map[string]any{"job_id": id, "offset_bytes": 3, "limit_bytes": 20})
	if second["data"] != ":answer" {
		t.Fatalf("bad second page: %#v", second)
	}
}

func TestShellJobReadPagesPreserveUTF8AndByteOffsets(t *testing.T) {
	m, root := newTestShellJobs(t)
	started := callJob(t, m, "shell_job_start", map[string]any{"command": "printf 'aé🙂z'", "cwd": root, "background": true})
	id := started["job_id"].(string)
	waitJob(t, m, id)
	offset := int64(0)
	var got strings.Builder
	var offsets []int64
	for offset < 8 {
		page := callJob(t, m, "shell_job_read", map[string]any{"job_id": id, "offset_bytes": offset, "limit_bytes": 1})
		data := page["data"].(string)
		if !utf8.ValidString(data) {
			t.Fatalf("invalid UTF-8 page: %q", data)
		}
		pageOffset := int64(page["offset_bytes"].(float64))
		if pageOffset < offset {
			t.Fatalf("offset moved backwards: input=%d returned=%d", offset, pageOffset)
		}
		offsets = append(offsets, pageOffset)
		got.WriteString(data)
		next := int64(page["next_offset_bytes"].(float64))
		if next <= offset {
			t.Fatalf("page made no progress: %#v", page)
		}
		offset = next
	}
	if got.String() != "aé🙂z" {
		t.Fatalf("paged output lost bytes: %q", got.String())
	}
	if len(offsets) != 4 || offsets[0] != 0 || offsets[1] != 1 || offsets[2] != 3 || offsets[3] != 7 {
		t.Fatalf("unexpected byte offsets: %v", offsets)
	}
	insideRune := callJob(t, m, "shell_job_read", map[string]any{"job_id": id, "offset_bytes": 2, "limit_bytes": 1})
	if insideRune["offset_bytes"].(float64) != 3 || insideRune["data"] != "🙂" {
		t.Fatalf("continuation offset was not advanced safely: %#v", insideRune)
	}
}

func TestShellJobWriteCancellationSerializationAndClose(t *testing.T) {
	t.Run("canceled before write has no side effect", func(t *testing.T) {
		m, root := newTestShellJobs(t)
		started := callJob(t, m, "shell_job_start", map[string]any{"command": "read value; printf 'got:%s' \"$value\"", "cwd": root, "background": true})
		id := started["job_id"].(string)
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err := m.ExecuteTool(ctx, "shell_job_write", mustJSON(t, map[string]any{"job_id": id, "input": "wrong\n"})); err == nil {
			t.Fatal("accepted canceled write")
		}
		callJob(t, m, "shell_job_write", map[string]any{"job_id": id, "input": "right\n", "close_stdin": true})
		waitJob(t, m, id)
		page := callJob(t, m, "shell_job_read", map[string]any{"job_id": id, "offset_bytes": 0, "limit_bytes": 128})
		if page["data"] != "got:right" {
			t.Fatalf("canceled write had an effect: %#v", page)
		}
	})
	t.Run("concurrent writers are serialized", func(t *testing.T) {
		m, root := newTestShellJobs(t)
		started := callJob(t, m, "shell_job_start", map[string]any{"command": "cat", "cwd": root, "background": true})
		id := started["job_id"].(string)
		inputs := []string{strings.Repeat("A", 32*1024), strings.Repeat("B", 32*1024)}
		var wg sync.WaitGroup
		errs := make(chan error, len(inputs))
		for _, input := range inputs {
			wg.Add(1)
			go func(input string) {
				defer wg.Done()
				_, err := m.ExecuteTool(context.Background(), "shell_job_write", mustJSON(t, map[string]any{"job_id": id, "input": input}))
				errs <- err
			}(input)
		}
		wg.Wait()
		close(errs)
		for err := range errs {
			if err != nil {
				t.Fatal(err)
			}
		}
		callJob(t, m, "shell_job_write", map[string]any{"job_id": id, "close_stdin": true})
		waitJob(t, m, id)
		page := callJob(t, m, "shell_job_read", map[string]any{"job_id": id, "offset_bytes": 0, "limit_bytes": shellJobReadLimit})
		data := page["data"].(string)
		wantA, wantB := strings.Repeat("A", 32*1024), strings.Repeat("B", 32*1024)
		if data != wantA+wantB && data != wantB+wantA {
			t.Fatal("concurrent stdin writes interleaved")
		}
	})
	t.Run("blocked write is cancelable and close stays responsive", func(t *testing.T) {
		m, root := newTestShellJobs(t)
		started := callJob(t, m, "shell_job_start", map[string]any{"command": "sleep 30", "cwd": root, "background": true})
		id := started["job_id"].(string)
		payload := strings.Repeat("x", shellJobInputLimit)
		job, err := m.lookup(id)
		if err != nil {
			t.Fatal(err)
		}
		// Fill without assuming a platform's pipe capacity. Leave stdin open so
		// the tool's cancellation and concurrent Close paths can be exercised.
		if err := job.stdin.SetWriteDeadline(time.Now().Add(100 * time.Millisecond)); err != nil {
			t.Fatal(err)
		}
		for {
			if _, err := job.stdin.Write([]byte(strings.Repeat("x", 1024))); err != nil {
				break
			}
		}
		if err := job.stdin.SetWriteDeadline(time.Time{}); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
		defer cancel()
		blocked, err := m.ExecuteTool(ctx, "shell_job_write", mustJSON(t, map[string]any{"job_id": id, "input": payload}))
		if err == nil || !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("canceled write must fail the tool call: %v", err)
		}
		var blockedResult map[string]any
		_ = json.Unmarshal([]byte(blocked), &blockedResult)
		if blockedResult["write_error"] == nil || blockedResult["written_bytes"].(float64) != 0 {
			t.Fatalf("blocked write result: %s", blocked)
		}
		writeDone := make(chan struct{})
		go func() {
			defer close(writeDone)
			_, _ = m.ExecuteTool(context.Background(), "shell_job_write", mustJSON(t, map[string]any{"job_id": id, "input": payload}))
		}()
		time.Sleep(25 * time.Millisecond)
		closeDone := make(chan error, 1)
		go func() { closeDone <- m.Close() }()
		select {
		case err := <-closeDone:
			if err != nil {
				t.Fatal(err)
			}
		case <-time.After(2 * time.Second):
			t.Fatal("manager close blocked behind stdin write")
		}
		select {
		case <-writeDone:
		case <-time.After(2 * time.Second):
			t.Fatal("stdin write did not unblock after close")
		}
	})
}

func TestShellJobLargeOutputIsCappedAndReadBounded(t *testing.T) {
	m, root := newTestShellJobs(t)
	started := callJob(t, m, "shell_job_start", map[string]any{"command": "head -c 17000000 /dev/zero | tr '\\000' x", "cwd": root, "background": true})
	id := started["job_id"].(string)
	waitJob(t, m, id)
	meta := callJob(t, m, "shell_job_poll", map[string]string{"job_id": id})
	if meta["log_bytes"].(float64) != float64(shellJobLogLimit) || meta["total_bytes"].(float64) < meta["log_bytes"].(float64) || meta["log_truncated"] != true {
		t.Fatalf("bad log bounds: %#v", meta)
	}
	page := callJob(t, m, "shell_job_read", map[string]any{"job_id": id, "offset_bytes": 0, "limit_bytes": shellJobReadLimit + 100})
	if len(page["data"].(string)) != shellJobReadLimit {
		t.Fatalf("read was not capped: %d", len(page["data"].(string)))
	}
	logBytes, err := os.ReadFile(filepath.Join(m.jobsDir, id+".log"))
	if err != nil {
		t.Fatal(err)
	}
	if len(logBytes) != int(shellJobLogLimit) || strings.Trim(string(logBytes), "x") != "" {
		t.Fatalf("captured bytes are not exact: size=%d", len(logBytes))
	}
}

func TestShellJobTimeoutCancellationStopAndClose(t *testing.T) {
	t.Run("timeout", func(t *testing.T) {
		m, root := newTestShellJobs(t)
		s := callJob(t, m, "shell_job_start", map[string]any{"command": "sleep 20", "cwd": root, "timeout_seconds": 1, "background": true})
		j := waitJob(t, m, s["job_id"].(string))
		if j["status"] == "running" {
			t.Fatal(j)
		}
	})
	t.Run("foreground cancellation", func(t *testing.T) {
		m, root := newTestShellJobs(t)
		ctx, cancel := context.WithCancel(context.Background())
		raw := mustJSON(t, map[string]any{"command": "sleep 20", "cwd": root, "background": false})
		out, err := m.ExecuteTool(ctx, "shell_job_start", raw)
		if err != nil {
			t.Fatal(err)
		}
		cancel()
		var result map[string]any
		if err = json.Unmarshal([]byte(out), &result); err != nil {
			t.Fatal(err)
		}
		time.Sleep(700 * time.Millisecond)
		jobs, _ := m.list()
		if !strings.Contains(jobs, "exited") && !strings.Contains(jobs, "failed") {
			t.Fatalf("cancel did not stop process: %s", jobs)
		}
	})
	t.Run("explicit stop group", func(t *testing.T) {
		m, root := newTestShellJobs(t)
		s := callJob(t, m, "shell_job_start", map[string]any{"command": "sleep 20 & wait", "cwd": root, "background": true})
		id := s["job_id"].(string)
		if _, err := m.ExecuteTool(context.Background(), "shell_job_stop", mustJSON(t, map[string]string{"job_id": id})); err != nil {
			t.Fatal(err)
		}
		waitJob(t, m, id)
	})
	t.Run("invalid id", func(t *testing.T) {
		m, _ := newTestShellJobs(t)
		for _, id := range []string{"../x", "x/y", "missing"} {
			if _, err := m.ExecuteTool(context.Background(), "shell_job_poll", mustJSON(t, map[string]string{"job_id": id})); err == nil {
				t.Fatalf("accepted id %q", id)
			}
		}
	})
	t.Run("pre-canceled start has no side effect", func(t *testing.T) {
		m, root := newTestShellJobs(t)
		marker := filepath.Join(root, "marker")
		ctx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err := m.ExecuteTool(ctx, "shell_job_start", mustJSON(t, map[string]any{"command": "touch " + marker, "cwd": root, "background": true})); err == nil {
			t.Fatal("started a job with an already-canceled context")
		}
		if _, err := os.Stat(marker); !os.IsNotExist(err) {
			t.Fatalf("canceled start created marker: %v", err)
		}
	})
	t.Run("completed foreground cancellation has no stale signal", func(t *testing.T) {
		m, root := newTestShellJobs(t)
		ctx, cancel := context.WithCancel(context.Background())
		started, err := m.ExecuteTool(ctx, "shell_job_start", mustJSON(t, map[string]any{"command": "printf done", "cwd": root, "background": false}))
		if err != nil {
			t.Fatal(err)
		}
		var result map[string]any
		_ = json.Unmarshal([]byte(started), &result)
		waitJob(t, m, result["job_id"].(string))
		cancel()
		other := callJob(t, m, "shell_job_start", map[string]any{"command": "sleep 1", "cwd": root, "background": true})
		status := callJob(t, m, "shell_job_poll", map[string]string{"job_id": other["job_id"].(string)})
		if status["status"] != "running" {
			t.Fatalf("stale cancellation affected another job: %#v", status)
		}
	})
	t.Run("detached descendant is killed when shell exits", func(t *testing.T) {
		m, root := newTestShellJobs(t)
		started := callJob(t, m, "shell_job_start", map[string]any{"command": "(sleep 30 >/dev/null 2>&1) & echo $!; exit 0", "cwd": root, "background": true})
		id := started["job_id"].(string)
		deadline := time.Now().Add(time.Second)
		var childPID int
		for time.Now().Before(deadline) {
			page := callJob(t, m, "shell_job_read", map[string]any{"job_id": id, "offset_bytes": 0, "limit_bytes": 128})
			fields := strings.Fields(page["data"].(string))
			if len(fields) > 0 {
				childPID, _ = strconv.Atoi(fields[0])
				if childPID > 0 {
					break
				}
			}
			time.Sleep(5 * time.Millisecond)
		}
		if childPID == 0 {
			t.Fatal("command did not report child pid")
		}
		waitJob(t, m, id)
		if processIsRunning(childPID) {
			t.Fatalf("descendant pid %d survived shell exit", childPID)
		}
	})
}

func processIsRunning(pid int) bool {
	out, err := exec.Command("ps", "-o", "stat=", "-p", strconv.Itoa(pid)).Output()
	if err != nil {
		return false
	}
	state := strings.TrimSpace(string(out))
	return state != "" && !strings.HasPrefix(state, "Z")
}

func TestShellJobConcurrentStartPollAndRead(t *testing.T) {
	m, root := newTestShellJobs(t)
	const count = 8
	ids := make([]string, count)
	var wg sync.WaitGroup
	for i := 0; i < count; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			started := callJob(t, m, "shell_job_start", map[string]any{"command": fmt.Sprintf("printf job-%d", i), "cwd": root, "background": true})
			ids[i] = started["job_id"].(string)
		}(i)
	}
	wg.Wait()
	var readers sync.WaitGroup
	for _, id := range ids {
		readers.Add(1)
		go func(id string) {
			defer readers.Done()
			_ = callJob(t, m, "shell_job_poll", map[string]string{"job_id": id})
			_ = callJob(t, m, "shell_job_read", map[string]any{"job_id": id, "offset_bytes": 0, "limit_bytes": 128})
			_, _ = m.list()
		}(id)
	}
	readers.Wait()
	for _, id := range ids {
		waitJob(t, m, id)
	}
}

func mustJSON(t *testing.T, v any) json.RawMessage {
	t.Helper()
	b, e := json.Marshal(v)
	if e != nil {
		t.Fatal(e)
	}
	return b
}
