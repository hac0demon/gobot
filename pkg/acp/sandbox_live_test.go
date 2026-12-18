package acp

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"gobot/pkg/config"
)

// TestLiveJailedACPDelegation is an opt-in end-to-end check: Gobot wraps a real
// ACP adapter in ai-jail, then runs one delegated turn through the ACP client.
// It skips unless GOBOT_TEST_ACP_DELEGATE=1, so ordinary tests need no adapter.
func moduleRoot(start string) string {
	dir := start
	for {
		if _, err := os.Stat(dir + "/go.mod"); err == nil {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

func TestLiveJailedACPDelegation(t *testing.T) {
	if os.Getenv("GOBOT_TEST_ACP_DELEGATE") != "1" {
		t.Skip("set GOBOT_TEST_ACP_DELEGATE=1 to verify ai-jail ACP delegation")
	}
	// ai-jail policy is saved per project; delegate from the module root so the
	// configured harness state and filtered API hosts apply.
	originalDir, err := os.Getwd()
	if err != nil {
		t.Fatal(err)
	}
	root := moduleRoot(originalDir)
	if root == "" {
		t.Fatalf("could not locate the module root above %s", originalDir)
	}
	if err := os.Chdir(root); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.Chdir(originalDir) }()

	models := &config.ModelsConfig{AgentSandbox: config.DefaultAgentSandboxConfig()}
	if home := strings.TrimSpace(os.Getenv("GOBOT_TEST_ACP_CODEX_HOME")); home != "" {
		// Point the delegated harness at Gobot's local Responses route so the check
		// does not depend on an external account. Unrestricted network reaches the
		// loopback model server; filtered egress cannot.
		models.AgentSandbox.Args = []string{
			"--exec", "--network",
			"--env", "CODEX_HOME=" + home,
			"--env", "OPENAI_API_KEY=local",
			"--",
		}
	}
	adapter, err := models.ResolveAgentAdapter()
	if err != nil {
		t.Fatalf("resolve delegated adapter: %v", err)
	}
	command := SandboxCommand(models.AgentSandbox, adapter)
	t.Logf("delegated command: %s %s", command.Path, strings.Join(command.Args, " "))

	var output strings.Builder
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Second)
	defer cancel()
	err = DelegateTaskWithCommand(ctx, command,
		"Do not read, create, modify, or delete any file. Reply with exactly: pong",
		nil, ClientOptions{OnUpdate: func(update SessionUpdate) {
			if update.Text != "" {
				output.WriteString(update.Text)
			}
		}})
	if err != nil {
		t.Fatalf("jailed ACP delegation failed: %v", err)
	}
	answer := strings.TrimSpace(output.String())
	if !strings.Contains(strings.ToLower(answer), "pong") {
		t.Fatalf("delegated agent did not return pong: %q", answer)
	}
	t.Logf("delegated answer: %q", answer)
}
