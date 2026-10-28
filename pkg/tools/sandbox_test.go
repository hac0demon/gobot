package tools

import (
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
)

func TestNewShellSandboxDisabled(t *testing.T) {
	sandbox, err := NewShellSandbox(ShellSandboxConfig{})
	if err != nil || sandbox != nil {
		t.Fatalf("NewShellSandbox(disabled) = (%v, %v), want (nil, nil)", sandbox, err)
	}
}

func TestNewShellSandboxRejectsFilesystemRoot(t *testing.T) {
	_, err := NewShellSandbox(ShellSandboxConfig{Enabled: true, WorkspaceRoot: string(filepath.Separator)})
	if err == nil || !strings.Contains(err.Error(), "filesystem root") {
		t.Fatalf("expected filesystem root rejection, got %v", err)
	}
}

func TestSandboxEnvironmentUsesPrivateScratchAndDropsUnlistedVariables(t *testing.T) {
	scratch := filepath.Join(t.TempDir(), "private")
	env := sandboxEnvironment([]string{
		"PATH=/bin", "HOME=/Users/test", "OPENAI_API_KEY=secret", "GOBOT_TEST_SECRET=secret",
		"TMPDIR=/tmp/old", "GOCACHE=/tmp/cache", "LC_MESSAGES=en_US.UTF-8",
	}, scratch)
	joined := strings.Join(env, "\n")
	for _, want := range []string{
		"PATH=/bin", "HOME=/Users/test", "TMPDIR=" + scratch,
		"GOCACHE=" + filepath.Join(scratch, "gocache"),
		"GOPATH=" + filepath.Join(scratch, "gopath"),
		"GOMODCACHE=" + filepath.Join(scratch, "gopath", "pkg", "mod"),
	} {
		if !strings.Contains(joined, want) {
			t.Errorf("sandbox environment missing %q: %q", want, env)
		}
	}
	if strings.Contains(joined, "OPENAI_API_KEY") || strings.Contains(joined, "GOBOT_TEST_SECRET") || strings.Contains(joined, "TMPDIR=/tmp/old") {
		t.Fatalf("sandbox environment kept unlisted or replaced variables: %q", env)
	}
}

func TestSandboxProfileDefaultNetworkAndMetadataDenials(t *testing.T) {
	root := t.TempDir()
	scratch := filepath.Join(root, "scratch")
	if err := os.Mkdir(scratch, 0700); err != nil {
		t.Fatal(err)
	}
	sandbox := &ShellSandbox{workspaceRoot: root}
	profile, err := sandbox.profile(scratch)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"(allow file-write* (subpath " + strconvQuote(root) + "))",
		"(allow file-read* (subpath " + strconvQuote(scratch) + "))",
		"(deny file-read* file-write* (subpath " + strconvQuote(filepath.Join(root, ".git")) + "))",
		"(deny file-read* file-write* (subpath " + strconvQuote(filepath.Join(root, ".gobot")) + "))",
		"(allow network*)",
	} {
		if !strings.Contains(profile, want) {
			t.Errorf("profile missing %q:\n%s", want, profile)
		}
	}
	if strings.Contains(profile, "deny network") {
		t.Fatalf("network is denied by default:\n%s", profile)
	}

	sandbox.networkDisabled = true
	profile, err = sandbox.profile(scratch)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(profile, "(deny network*)") || strings.Contains(profile, "(allow network*)") {
		t.Fatalf("network-disabled profile has wrong network rules:\n%s", profile)
	}
}

func TestShellSandboxCleanupRefusesReplacedScratch(t *testing.T) {
	root := t.TempDir()
	sandbox := &ShellSandbox{workspaceRoot: root, scratch: make(map[*exec.Cmd]sandboxScratch)}
	scratch := filepath.Join(root, "scratch")
	if err := os.Mkdir(scratch, 0700); err != nil {
		t.Fatal(err)
	}
	info, err := os.Lstat(scratch)
	if err != nil {
		t.Fatal(err)
	}
	cmd := &exec.Cmd{}
	sandbox.scratch[cmd] = sandboxScratch{path: scratch, info: info}
	if err := os.Remove(scratch); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(scratch, []byte("replacement"), 0600); err != nil {
		t.Fatal(err)
	}
	sandbox.CleanupCommand(cmd)
	data, err := os.ReadFile(scratch)
	if err != nil || string(data) != "replacement" {
		t.Fatalf("cleanup damaged replacement path: data=%q err=%v", data, err)
	}
}

func strconvQuote(value string) string { return strconv.Quote(value) }
