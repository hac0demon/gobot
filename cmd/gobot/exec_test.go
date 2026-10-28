package main

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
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
