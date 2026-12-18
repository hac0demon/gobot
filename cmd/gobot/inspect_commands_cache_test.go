package main

import (
	"bytes"
	"fmt"
	"io"
	"strings"
	"testing"

	"gobot/pkg/agent"
	"gobot/pkg/types"
)

func TestInspectCommandsCacheReportsStablePrefixAndReuse(t *testing.T) {
	metrics := &agent.SessionMetrics{}
	metrics.ObserveLLMCall(agent.LLMCallObservation{
		Model: "deepseek-v4.1-flash", PrefixFingerprint: "abc123def456",
		PrefixSystemBytes: 12, PrefixToolBytes: 34,
		Usage:       &types.Usage{PromptTokens: 120},
		PromptCache: &types.PromptCache{CachedTokens: 90, CacheHit: true},
	})
	commands := &inspectCommands{metrics: metrics}
	var output bytes.Buffer
	if handled, err := commands.handleInput("/cache", &output); !handled || err != nil {
		t.Fatalf("cache: handled=%v err=%v", handled, err)
	}
	text := output.String()
	for _, want := range []string{"\"prefix_fingerprint\": \"abc123def456\"", "\"prefix_change_count\": 0", "prefix stable", "\"prompt_cache_hit_count\": 1"} {
		if !strings.Contains(text, want) {
			t.Fatalf("cache output missing %q: %s", want, text)
		}
	}
	metrics.ObserveLLMCall(agent.LLMCallObservation{Model: "deepseek-v4.1-flash", PrefixFingerprint: "changed000"})
	output.Reset()
	if handled, err := commands.handleInput("/cache", &output); !handled || err != nil {
		t.Fatalf("cache after change: handled=%v err=%v", handled, err)
	}
	if !strings.Contains(output.String(), "\"prefix_change_count\": 1") || !strings.Contains(output.String(), "prefix changed") {
		t.Fatalf("cache output must attribute the prefix change: %s", output.String())
	}
}

func TestInspectCommandsOrchestratorAlias(t *testing.T) {
	fusion := &fusionCommand{
		enabled: func() bool { return true },
		status:  func(out io.Writer) error { _, err := fmt.Fprintln(out, "orchestrator status"); return err },
	}
	commands := &inspectCommands{fusion: fusion}
	var output bytes.Buffer
	if handled, err := commands.handleInput("/orchestrator status", &output); !handled || err != nil {
		t.Fatalf("orchestrator alias: handled=%v err=%v", handled, err)
	}
	if !strings.Contains(output.String(), "orchestrator status") {
		t.Fatalf("orchestrator alias output: %s", output.String())
	}
}
