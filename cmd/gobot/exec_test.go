package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"gobot/pkg/agent"
	"gobot/pkg/config"
	"gobot/pkg/events"
	"gobot/pkg/types"
)

func TestHeadlessExecSubprocessHelper(t *testing.T) {
	if os.Getenv("GOBOT_HEADLESS_TEST_HELPER") != "1" {
		return
	}
	format := os.Getenv("GOBOT_HEADLESS_TEST_FORMAT")
	code := runHeadlessExec([]string{"--prompt", "write a short answer", "--output", format, "--timeout", "10"})
	os.Exit(code)
}

func TestHeadlessExecSubprocessBadFlagHelper(t *testing.T) {
	if os.Getenv("GOBOT_HEADLESS_BAD_FLAG_HELPER") != "1" {
		return
	}
	os.Exit(runHeadlessExec([]string{"--output", "json", "--bogus-flag"}))
}

func TestHeadlessExecSurfacesFlagParseFailure(t *testing.T) {
	home := t.TempDir()
	workspace := t.TempDir()
	command := exec.Command(os.Args[0], "-test.run=^TestHeadlessExecSubprocessBadFlagHelper$")
	command.Dir = workspace
	command.Env = append(os.Environ(), "GOBOT_HEADLESS_BAD_FLAG_HELPER=1", "HOME="+home)
	var stdout, stderr bytes.Buffer
	command.Stdout, command.Stderr = &stdout, &stderr
	runErr := command.Run()
	var exitErr *exec.ExitError
	if !errors.As(runErr, &exitErr) {
		t.Fatalf("expected non-zero exit for a bad flag, got err=%v\nstdout:\n%s\nstderr:\n%s", runErr, stdout.String(), stderr.String())
	}
	if exitErr.ExitCode() != 1 {
		t.Fatalf("bad flag exit code=%d, want 1", exitErr.ExitCode())
	}
	if !strings.Contains(stderr.String(), "bogus-flag") {
		t.Fatalf("flag parser did not report the bad flag on stderr: %q", stderr.String())
	}
	var result headlessResult
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &result); err != nil {
		t.Fatalf("decode JSON parse-failure result: %v (%s)", err, stdout.String())
	}
	if result.Status != agent.TaskFailed || !strings.Contains(result.Error, "invalid exec flags") {
		t.Fatalf("parse-failure JSON result not machine-readable: %+v", result)
	}
}

func TestHeadlessExecSubprocessOutputFormatsAreMachineClean(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"mock-model","context_length":32768}]}`))
		case "/api/v1/models":
			_, _ = w.Write([]byte(`{"models":[]}`))
		case "/v1/chat/completions":
			var request struct {
				Stream bool `json:"stream"`
			}
			_ = json.NewDecoder(r.Body).Decode(&request)
			if !request.Stream {
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","content":"mock answer"},"finish_reason":"stop"}],"usage":{"prompt_tokens":50,"completion_tokens":2}}`))
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"mock answer\"},\"finish_reason\":null}]}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n")
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	for _, format := range []string{"stream-json", "json", "text"} {
		t.Run(format, func(t *testing.T) {
			home := t.TempDir()
			workspace := t.TempDir()
			configDir := filepath.Join(home, ".gobot")
			if err := os.MkdirAll(configDir, 0700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(configDir, "models.json"), []byte(`{"default_local_model":"mock-model"}`), 0600); err != nil {
				t.Fatal(err)
			}
			command := exec.Command(os.Args[0], "-test.run=^TestHeadlessExecSubprocessHelper$")
			command.Dir = workspace
			command.Env = append(os.Environ(),
				"GOBOT_HEADLESS_TEST_HELPER=1",
				"GOBOT_HEADLESS_TEST_FORMAT="+format,
				"HOME="+home,
				"LM_STUDIO_URL="+server.URL+"/v1",
			)
			var stdout, stderr bytes.Buffer
			command.Stdout, command.Stderr = &stdout, &stderr
			if err := command.Run(); err != nil {
				t.Fatalf("headless subprocess failed: %v\nstderr:\n%s\nstdout:\n%s", err, stderr.String(), stdout.String())
			}
			sessionDirs, err := os.ReadDir(filepath.Join(workspace, ".gobot", "sessions"))
			if err != nil || len(sessionDirs) == 0 || !sessionDirs[0].IsDir() {
				t.Fatalf("headless subprocess did not create a session directory in its workspace: entries=%v err=%v", sessionDirs, err)
			}
			sessionFiles, err := os.ReadDir(filepath.Join(workspace, ".gobot", "sessions", sessionDirs[0].Name()))
			if err != nil || len(sessionFiles) == 0 {
				t.Fatalf("headless subprocess did not write session artifacts in its workspace: entries=%v err=%v", sessionFiles, err)
			}
			switch format {
			case "stream-json":
				if strings.Contains(stdout.String(), "\x1b") {
					t.Fatalf("stream-json stdout contained ANSI escapes: %q", stdout.String())
				}
				lines := strings.Split(strings.TrimSpace(stdout.String()), "\n")
				if len(lines) < 3 {
					t.Fatalf("expected event lines, got %q", stdout.String())
				}
				for _, line := range lines {
					var event map[string]any
					if err := json.Unmarshal([]byte(line), &event); err != nil {
						t.Fatalf("non-JSON stdout line %q: %v", line, err)
					}
				}
			case "json":
				if strings.Contains(stdout.String(), "\x1b") {
					t.Fatalf("json stdout contained ANSI escapes: %q", stdout.String())
				}
				var result headlessResult
				if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &result); err != nil {
					t.Fatalf("decode JSON stdout: %v (%s)", err, stdout.String())
				}
				if result.SessionID == "" || result.Status != "success" || !strings.Contains(result.Message, "mock answer") {
					t.Fatalf("JSON result missing session/status/answer: %+v", result)
				}
			case "text":
				if !strings.Contains(stdout.String(), "mock answer") {
					t.Fatalf("text output lost answer: %q", stdout.String())
				}
			}
		})
	}
}

func TestHeadlessJSONNeedsInputOutcomeIsMachineReadable(t *testing.T) {
	var output bytes.Buffer
	question := &agent.QuestionRequest{Prompt: "Which target?", Options: []string{"one", "two"}}
	emitHeadlessError(&events.Emitter{Format: "json", Writer: &output}, &output, "json", &agent.LoopOutcomeError{
		State: agent.TaskNeedsInput, Question: question,
	})
	var result headlessResult
	if err := json.Unmarshal(output.Bytes(), &result); err != nil {
		t.Fatalf("decode JSON result: %v (%s)", err, output.String())
	}
	if result.Status != agent.TaskNeedsInput || result.Question == nil || result.Question.Prompt != question.Prompt || len(result.Question.Options) != 2 {
		t.Fatalf("JSON result omitted structured question: %+v", result)
	}
}

func TestHeadlessExecSubprocessDenialExitsTwo(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{"data":[{"id":"mock-model","context_length":32768}]}`))
		case "/api/v1/models":
			_, _ = w.Write([]byte(`{"models":[]}`))
		case "/v1/chat/completions":
			// Every completion streams a dangerous terminal command. The JSON
			// output format streams (OnDelta is set), so emit SSE. In the
			// non-interactive headless run the security guard denies it before
			// execution, so the command never runs and the run fails closed.
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"t1\",\"type\":\"function\",\"function\":{\"name\":\"run_terminal_command\",\"arguments\":\"{\\\"command\\\":\\\"rm -rf ./target\\\"}\"}}]},\"finish_reason\":null}]}\n\n")
			_, _ = fmt.Fprint(w, "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}]}\n\n")
			_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		default:
			http.NotFound(w, r)
		}
	}))
	defer server.Close()

	home := t.TempDir()
	workspace := t.TempDir()
	configDir := filepath.Join(home, ".gobot")
	if err := os.MkdirAll(configDir, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(configDir, "models.json"), []byte(`{"default_local_model":"mock-model"}`), 0600); err != nil {
		t.Fatal(err)
	}
	command := exec.Command(os.Args[0], "-test.run=^TestHeadlessExecSubprocessHelper$")
	command.Dir = workspace
	command.Env = append(os.Environ(),
		"GOBOT_HEADLESS_TEST_HELPER=1",
		"GOBOT_HEADLESS_TEST_FORMAT=json",
		"HOME="+home,
		"LM_STUDIO_URL="+server.URL+"/v1",
	)
	var stdout, stderr bytes.Buffer
	command.Stdout, command.Stderr = &stdout, &stderr
	runErr := command.Run()
	var exitErr *exec.ExitError
	if !errors.As(runErr, &exitErr) {
		t.Fatalf("expected a non-zero exit for a denied dangerous operation, got err=%v\nstdout:\n%s\nstderr:\n%s", runErr, stdout.String(), stderr.String())
	}
	if exitErr.ExitCode() != 2 {
		t.Fatalf("denial exit code=%d, want 2\nstdout:\n%s\nstderr:\n%s", exitErr.ExitCode(), stdout.String(), stderr.String())
	}
	var result headlessResult
	if err := json.Unmarshal(bytes.TrimSpace(stdout.Bytes()), &result); err != nil {
		t.Fatalf("decode JSON denial result: %v (%s)", err, stdout.String())
	}
	if result.Status != agent.TaskBlocked {
		t.Fatalf("denial JSON status=%s, want blocked", result.Status)
	}
	sessionDirs, err := os.ReadDir(filepath.Join(workspace, ".gobot", "sessions"))
	if err != nil || len(sessionDirs) == 0 || !sessionDirs[0].IsDir() {
		t.Fatalf("headless denial run did not create a session directory: entries=%v err=%v", sessionDirs, err)
	}
	stateData, err := os.ReadFile(filepath.Join(workspace, ".gobot", "sessions", sessionDirs[0].Name(), "task_state.json"))
	if err != nil {
		t.Fatalf("read durable task state after denial: %v", err)
	}
	var state agent.TaskState
	if err := json.Unmarshal(stateData, &state); err != nil {
		t.Fatalf("decode durable task state: %v (%s)", err, stateData)
	}
	if state.Status != agent.TaskBlocked {
		t.Fatalf("durable task status=%s, want blocked", state.Status)
	}
}

func TestHeadlessStreamEmitterUsesCapturedWriter(t *testing.T) {
	var output bytes.Buffer
	emitter := &events.Emitter{Format: "stream-json", SessionID: "test-session", Writer: &output}
	emitter.Emit(events.EventLLMChunk, map[string]string{"content": "visible"})
	var event events.Event
	if err := json.Unmarshal(bytes.TrimSpace(output.Bytes()), &event); err != nil {
		t.Fatalf("decode stream event: %v (%s)", err, output.String())
	}
	if event.Type != events.EventLLMChunk || event.SessionID != "test-session" {
		t.Fatalf("unexpected stream event: %+v", event)
	}
}

type headlessTestClient struct{}

func (headlessTestClient) CallLLM(context.Context, types.ChatRequest) (*types.ChatResponse, error) {
	return nil, nil
}

func TestHeadlessSessionUsesSharedPromptContextAndNonInteractiveSecurity(t *testing.T) {
	root := t.TempDir()
	previous, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	if err := os.Chdir(root); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chdir(previous) })
	if err := os.WriteFile("AGENTS.md", []byte("project instructions"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(".gobot/prompts", 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(".gobot/prompts/default_common.md", []byte("custom common prompt"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(".gobot/skills/headless-check", 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(".gobot/skills/headless-check/SKILL.md", []byte("Headless skill instructions."), 0600); err != nil {
		t.Fatal(err)
	}

	loopCtx, shellJobs, err := newHeadlessLoopContext("exec-test", "/headless-check payload argument", "Qwen3.8", 8192, &config.ModelsConfig{}, &http.Client{}, headlessTestClient{}, &events.Emitter{Format: "text", SessionID: "exec-test"}, "manual")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = shellJobs.Close() })
	if loopCtx.CtxManager == nil || loopCtx.PromptManager == nil || loopCtx.Security == nil || !loopCtx.Security.IsNonInteractive() {
		t.Fatalf("headless runtime dependencies missing: %+v", loopCtx)
	}
	if loopCtx.SessionID != "exec-test" || !strings.Contains(loopCtx.SessionDir, "exec-test") {
		t.Fatalf("headless session identity missing: %+v", loopCtx)
	}
	if len(*loopCtx.Messages) != 2 || !strings.Contains((*loopCtx.Messages)[0].Content, "custom common prompt") || !strings.Contains((*loopCtx.Messages)[0].Content, "project instructions") {
		t.Fatalf("headless prompt composition differs from interactive setup: %+v", *loopCtx.Messages)
	}
	userMessage := (*loopCtx.Messages)[1]
	if userMessage.Role != "user" || !strings.Contains(userMessage.Content, "[SKILL INVOCATION: /headless-check]") || !strings.Contains(userMessage.Content, "Arguments: payload argument") || !strings.Contains(userMessage.Content, "Headless skill instructions.") {
		t.Fatalf("headless skill invocation was not expanded as a user message: %+v", userMessage)
	}
}

func TestHeadlessSessionIDsAreUniqueWithinOneSecond(t *testing.T) {
	first, second := newHeadlessSessionID(), newHeadlessSessionID()
	if first == second {
		t.Fatalf("headless session ID reused: %q", first)
	}
}

func TestHeadlessExitCodeMapsOutcomes(t *testing.T) {
	if code := headlessExitCode(nil); code != 0 {
		t.Fatalf("nil error exit code=%d, want 0", code)
	}
	if code := headlessExitCode(errors.New("runtime failure")); code != 1 {
		t.Fatalf("plain failure exit code=%d, want 1", code)
	}
	for _, state := range []agent.TaskStatus{agent.TaskNeedsInput, agent.TaskBlocked, agent.TaskCanceled, agent.TaskFailed} {
		if code := headlessExitCode(&agent.LoopOutcomeError{State: state}); code != 1 {
			t.Fatalf("%s outcome exit code=%d, want nonzero 1", state, code)
		}
	}
	denial := &agent.LoopOutcomeError{State: agent.TaskBlocked, Err: fmt.Errorf("%w: no approval callback", agent.ErrApprovalDenied)}
	if code := headlessExitCode(denial); code != 2 {
		t.Fatalf("approval denial exit code=%d, want 2", code)
	}
}

func TestResolveHeadlessTaskPromptSources(t *testing.T) {
	// Mirror the real exec flag set so positional remainder, --prompt and --file
	// resolve exactly as runHeadlessExec resolves them.
	newFlags := func(args []string) (*flag.FlagSet, *string, *string) {
		fs := flag.NewFlagSet("exec", flag.ContinueOnError)
		fs.SetOutput(io.Discard)
		prompt := fs.String("prompt", "", "")
		file := fs.String("file", "", "")
		if err := fs.Parse(args); err != nil {
			t.Fatalf("parse %v: %v", args, err)
		}
		return fs, prompt, file
	}
	// Positional text becomes the prompt so `gobot exec "fix the bug"` works.
	fs, prompt, file := newFlags([]string{"fix", "the", "bug"})
	if p, err := resolveHeadlessTaskPrompt(fs, *file, *prompt); err != nil || p != "fix the bug" {
		t.Fatalf("positional prompt=%q err=%v, want 'fix the bug'", p, err)
	}
	// An explicit --prompt wins over trailing positional text.
	fs, prompt, file = newFlags([]string{"--prompt", "explicit", "positional"})
	if p, err := resolveHeadlessTaskPrompt(fs, *file, *prompt); err != nil || p != "explicit" {
		t.Fatalf("--prompt precedence=%q err=%v, want 'explicit'", p, err)
	}
	// --file is read from disk.
	dir := t.TempDir()
	taskFile := filepath.Join(dir, "task.md")
	if err := os.WriteFile(taskFile, []byte("from file"), 0600); err != nil {
		t.Fatal(err)
	}
	fs, prompt, file = newFlags([]string{"--file", taskFile})
	if p, err := resolveHeadlessTaskPrompt(fs, *file, *prompt); err != nil || p != "from file" {
		t.Fatalf("--file prompt=%q err=%v, want 'from file'", p, err)
	}
	// No source at all yields the guidance error, not a flag-parse failure.
	fs, prompt, file = newFlags([]string{})
	if _, err := resolveHeadlessTaskPrompt(fs, *file, *prompt); err == nil || !strings.Contains(err.Error(), "--prompt or --file") {
		t.Fatalf("expected guidance error for no input source, got %v", err)
	}
}
