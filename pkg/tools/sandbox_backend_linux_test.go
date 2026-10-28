//go:build linux

package tools

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

func TestLinuxSandboxCommandArgsContainNamespaceAndReadOnlyRuntime(t *testing.T) {
	root := t.TempDir()
	scratch := filepath.Join(root, ".gobot-sandbox-tmp-test")
	if err := os.Mkdir(scratch, 0700); err != nil {
		t.Fatal(err)
	}
	backend := &linuxShellSandboxBackend{workspaceRoot: root}
	args, err := backend.commandArgs(root, scratch, "/bin/sh", "-c", "true")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{"--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts", "--proc", "--dev", "--tmpfs", "/tmp", "--bind", root, "--chdir", "--", "/bin/sh", "-c", "true"} {
		if !slices.Contains(args, want) {
			t.Errorf("bubblewrap args missing %q: %v", want, args)
		}
	}
	if slices.Contains(args, "--unshare-net") {
		t.Fatal("network namespace should remain enabled by default")
	}
	for _, hostHome := range []string{"/home", "/root"} {
		for _, arg := range args {
			if arg == hostHome || strings.HasPrefix(arg, hostHome+string(filepath.Separator)) {
				t.Errorf("sandbox unexpectedly exposes host home path %q", arg)
			}
		}
	}
	if !hasReadOnlyBind(args, "/usr") {
		t.Fatal("runtime root /usr must be mounted read-only")
	}
}

func TestLinuxSandboxTmpfsDoesNotHideWorkspaceUnderTmp(t *testing.T) {
	root, err := os.MkdirTemp("/tmp", "gobot-sandbox-workspace-")
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(root)
	scratch := filepath.Join(root, ".gobot-sandbox-tmp-test")
	if err := os.Mkdir(scratch, 0700); err != nil {
		t.Fatal(err)
	}
	backend := &linuxShellSandboxBackend{workspaceRoot: root}
	args, err := backend.commandArgs(root, scratch, "/bin/true")
	if err != nil {
		t.Fatal(err)
	}
	tmpfsIndex := pairIndex(args, "--tmpfs", "/tmp")
	workspaceBindIndex := tripleIndex(args, "--bind", root, root)
	if tmpfsIndex < 0 || workspaceBindIndex < 0 || tmpfsIndex > workspaceBindIndex {
		t.Fatalf("private /tmp must be prepared before mounting workspace %s: %v", root, args)
	}
	if pairIndex(args, "--bind", scratch) >= 0 {
		t.Fatalf("scratch must remain at its workspace path and not replace /tmp: %v", args)
	}
}

func TestLinuxSandboxNetworkDisabledUsesNetworkNamespace(t *testing.T) {
	root := t.TempDir()
	scratch := filepath.Join(root, ".gobot-sandbox-tmp-test")
	if err := os.Mkdir(scratch, 0700); err != nil {
		t.Fatal(err)
	}
	backend := &linuxShellSandboxBackend{workspaceRoot: root, networkDisabled: true}
	args, err := backend.commandArgs(root, scratch, "/bin/true")
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Contains(args, "--unshare-net") {
		t.Fatalf("network-disabled sandbox must unshare network: %v", args)
	}
}

func TestLinuxSandboxMasksWorkspaceMetadata(t *testing.T) {
	root := t.TempDir()
	if err := os.Mkdir(filepath.Join(root, ".git"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(root, ".gobot"), []byte("private"), 0600); err != nil {
		t.Fatal(err)
	}
	scratch := filepath.Join(root, ".gobot-sandbox-tmp-test")
	if err := os.Mkdir(scratch, 0700); err != nil {
		t.Fatal(err)
	}
	backend := &linuxShellSandboxBackend{workspaceRoot: root}
	args, err := backend.commandArgs(root, scratch, "/bin/true")
	if err != nil {
		t.Fatal(err)
	}
	if !hasReadOnlyBind(args, filepath.Join(root, ".git")) {
		t.Fatalf(".git directory should be hidden behind a read-only empty directory: %v", args)
	}
	if !hasReadOnlyBind(args, filepath.Join(root, ".gobot")) {
		t.Fatalf(".gobot file should be hidden behind a read-only empty file: %v", args)
	}
	if got, err := os.ReadFile(filepath.Join(root, ".gobot")); err != nil || string(got) != "private" {
		t.Fatalf("constructing the sandbox modified metadata: %q, %v", got, err)
	}

	backend.allowGitMetadata = true
	backend.allowGobotMetadata = true
	args, err = backend.commandArgs(root, scratch, "/bin/true")
	if err != nil {
		t.Fatal(err)
	}
	if hasReadOnlyBind(args, filepath.Join(root, ".git")) || hasReadOnlyBind(args, filepath.Join(root, ".gobot")) {
		t.Fatalf("explicit metadata allow options should retain workspace metadata: %v", args)
	}
}

func TestLinuxSandboxDoesNotCreateMissingMetadataMountpoints(t *testing.T) {
	root := t.TempDir()
	scratch := filepath.Join(root, ".gobot-sandbox-tmp-test")
	if err := os.Mkdir(scratch, 0700); err != nil {
		t.Fatal(err)
	}
	backend := &linuxShellSandboxBackend{workspaceRoot: root}
	args, err := backend.commandArgs(root, scratch, "/bin/true")
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{".git", ".gobot"} {
		path := filepath.Join(root, name)
		if _, err := os.Lstat(path); !os.IsNotExist(err) {
			t.Fatalf("sandbox setup created host metadata placeholder %s: %v", name, err)
		}
		if hasReadOnlyBind(args, path) {
			t.Fatalf("missing metadata path %s should not require a host mountpoint", name)
		}
	}
}

func TestLinuxSandboxRejectsWorkingDirectoryOutsideWorkspace(t *testing.T) {
	root := t.TempDir()
	scratch := filepath.Join(root, "tmp")
	if err := os.Mkdir(scratch, 0700); err != nil {
		t.Fatal(err)
	}
	backend := &linuxShellSandboxBackend{workspaceRoot: root}
	if _, err := backend.Command(context.Background(), filepath.Dir(root), scratch, "/bin/true"); err == nil {
		t.Fatal("expected outside working directory to be rejected")
	}
}

func TestLinuxSandboxRejectsUntrustedBubblewrapAndDoesNotFallback(t *testing.T) {
	fake := filepath.Join(t.TempDir(), "bwrap")
	if err := os.WriteFile(fake, []byte("#!/bin/sh\nexit 0\n"), 0777); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(fake, 0777); err != nil {
		t.Fatal(err)
	}
	if _, err := findTrustedBubblewrapIn([]string{fake}); err == nil {
		t.Fatal("expected writable, untrusted bubblewrap candidate to be rejected")
	}
	if _, err := findTrustedBubblewrapIn(nil); err == nil {
		t.Fatal("expected missing bubblewrap to fail closed")
	}
}

func TestLinuxSandboxNamespaceProbeFailsClosed(t *testing.T) {
	fake := filepath.Join(t.TempDir(), "bwrap")
	if err := os.WriteFile(fake, []byte("#!/bin/sh\necho namespace setup denied >&2\nexit 1\n"), 0700); err != nil {
		t.Fatal(err)
	}
	backend := &linuxShellSandboxBackend{bubblewrap: fake}
	err := backend.probeNamespaces()
	if err == nil || !strings.Contains(err.Error(), "namespace setup denied") {
		t.Fatalf("expected namespace probe failure to be returned without fallback, got %v", err)
	}
	if errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("unexpected timeout during failed namespace probe: %v", err)
	}
}

func hasReadOnlyBind(args []string, destination string) bool {
	for i := 0; i+3 < len(args); i++ {
		if args[i] == "--ro-bind" && args[i+2] == destination {
			return true
		}
	}
	return false
}

func pairIndex(args []string, first, second string) int {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == first && args[i+1] == second {
			return i
		}
	}
	return -1
}

func tripleIndex(args []string, first, second, third string) int {
	for i := 0; i+2 < len(args); i++ {
		if args[i] == first && args[i+1] == second && args[i+2] == third {
			return i
		}
	}
	return -1
}
