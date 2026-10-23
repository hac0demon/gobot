package main

import (
	"context"
	"net/http"
	"os"
	"strings"
	"testing"

	"gobot/pkg/config"
	"gobot/pkg/events"
	"gobot/pkg/types"
)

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

	loopCtx, err := newHeadlessLoopContext("exec-test", "task goal", "Qwen3.8", 8192, &config.ModelsConfig{}, &http.Client{}, headlessTestClient{}, &events.Emitter{Format: "text", SessionID: "exec-test"}, "manual")
	if err != nil {
		t.Fatal(err)
	}
	if loopCtx.CtxManager == nil || loopCtx.PromptManager == nil || loopCtx.Security == nil || !loopCtx.Security.IsNonInteractive() {
		t.Fatalf("headless runtime dependencies missing: %+v", loopCtx)
	}
	if loopCtx.SessionID != "exec-test" || !strings.Contains(loopCtx.SessionDir, "exec-test") {
		t.Fatalf("headless session identity missing: %+v", loopCtx)
	}
	if len(*loopCtx.Messages) != 2 || !strings.Contains((*loopCtx.Messages)[0].Content, "custom common prompt") || !strings.Contains((*loopCtx.Messages)[0].Content, "project instructions") {
		t.Fatalf("headless prompt composition differs from interactive setup: %+v", *loopCtx.Messages)
	}
}

func TestHeadlessSessionIDsAreUniqueWithinOneSecond(t *testing.T) {
	first, second := newHeadlessSessionID(), newHeadlessSessionID()
	if first == second {
		t.Fatalf("headless session ID reused: %q", first)
	}
}
