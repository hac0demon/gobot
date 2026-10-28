//go:build darwin

package tools

import (
	"context"
	"errors"
	"fmt"
	"net"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestMacOSShellSandboxEnforcesFilesystemAndNetworkPolicy(t *testing.T) {
	parent := t.TempDir()
	workspace := filepath.Join(parent, "workspace")
	if err := os.Mkdir(workspace, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(workspace, ".gobot"), 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(filepath.Join(workspace, ".git"), 0700); err != nil {
		t.Fatal(err)
	}
	secret := filepath.Join(parent, "outside-secret")
	if err := os.WriteFile(secret, []byte("outside"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(workspace, ".gobot", "secret"), []byte("gobot"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(workspace, ".git", "secret"), []byte("git"), 0600); err != nil {
		t.Fatal(err)
	}
	sandbox, err := NewShellSandbox(ShellSandboxConfig{Enabled: true, WorkspaceRoot: workspace, NetworkDisabled: true})
	if err != nil {
		t.Fatal(err)
	}
	run := func(command string) error {
		t.Helper()
		cmd, err := sandbox.Command(context.Background(), "/bin/sh", "-c", command)
		if err != nil {
			return err
		}
		defer sandbox.CleanupCommand(cmd)
		output, err := cmd.CombinedOutput()
		if err != nil {
			return fmt.Errorf("%w: %s", err, output)
		}
		return nil
	}

	if err := run("printf inside > allowed.txt"); err != nil {
		t.Fatalf("workspace write should be allowed: %v", err)
	}
	if data, err := os.ReadFile(filepath.Join(workspace, "allowed.txt")); err != nil || string(data) != "inside" {
		t.Fatalf("workspace write missing: data=%q err=%v", data, err)
	}
	if err := run(fmt.Sprintf("printf blocked > %q", filepath.Join(parent, "outside-write"))); err == nil {
		t.Fatal("write outside workspace unexpectedly succeeded")
	}
	if err := run(fmt.Sprintf("/bin/cat %q", secret)); err == nil {
		t.Fatal("read outside workspace unexpectedly succeeded")
	}
	if err := run(fmt.Sprintf("/bin/cat %q", filepath.Join(workspace, ".gobot", "secret"))); err == nil {
		t.Fatal("read of excluded .gobot metadata unexpectedly succeeded")
	}
	if err := run(fmt.Sprintf("/bin/cat %q", filepath.Join(workspace, ".git", "secret"))); err == nil {
		t.Fatal("read of excluded .git metadata unexpectedly succeeded")
	}

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	port := listener.Addr().(*net.TCPAddr).Port
	if err := run(fmt.Sprintf("/usr/bin/nc -z 127.0.0.1 %d", port)); err == nil {
		t.Fatal("outbound loopback connection unexpectedly succeeded with network disabled")
	}
	if _, err := os.Stat(filepath.Join(parent, "outside-write")); !os.IsNotExist(err) {
		t.Fatalf("outside write target unexpectedly exists: %v", err)
	}
}

func TestMacOSShellSandboxAllowsNetworkByDefault(t *testing.T) {
	workspace := t.TempDir()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	port := listener.Addr().(*net.TCPAddr).Port
	sandbox, err := NewShellSandbox(ShellSandboxConfig{Enabled: true, WorkspaceRoot: workspace})
	if err != nil {
		t.Fatal(err)
	}
	cmd, err := sandbox.Command(context.Background(), "/usr/bin/nc", "-z", "127.0.0.1", fmt.Sprint(port))
	if err != nil {
		t.Fatal(err)
	}
	defer sandbox.CleanupCommand(cmd)
	output, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("network should be allowed by default: %v: %s", err, output)
	}
}

func TestMacOSShellSandboxCannotSignalUnrelatedProcess(t *testing.T) {
	target := exec.Command("/bin/sleep", "30")
	if err := target.Start(); err != nil {
		t.Fatal(err)
	}
	defer func() {
		_ = target.Process.Kill()
		_ = target.Wait()
	}()
	sandbox, err := NewShellSandbox(ShellSandboxConfig{Enabled: true, WorkspaceRoot: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	cmd, err := sandbox.Command(context.Background(), "/bin/kill", "-TERM", strconv.Itoa(target.Process.Pid))
	if err != nil {
		t.Fatal(err)
	}
	defer sandbox.CleanupCommand(cmd)
	if err := cmd.Run(); err == nil {
		t.Fatal("sandboxed command unexpectedly signaled an unrelated process")
	}
	if err := target.Process.Signal(syscall.Signal(0)); err != nil {
		t.Fatalf("target process did not survive denied signal: %v", err)
	}
}

func TestMacOSShellSandboxCancellationKillsProcessGroup(t *testing.T) {
	workspace := t.TempDir()
	sandbox, err := NewShellSandbox(ShellSandboxConfig{Enabled: true, WorkspaceRoot: workspace})
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	pidFile := filepath.Join(workspace, "child.pid")
	cmd, err := sandbox.Command(ctx, "/bin/sh", "-c", fmt.Sprintf("/bin/sleep 30 & echo $! > %q; wait", pidFile))
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Start(); err != nil {
		sandbox.CleanupCommand(cmd)
		t.Fatal(err)
	}
	deadline := time.Now().Add(3 * time.Second)
	var childPID int
	for time.Now().Before(deadline) {
		if data, err := os.ReadFile(pidFile); err == nil {
			childPID, _ = strconv.Atoi(strings.TrimSpace(string(data)))
			if childPID > 0 {
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	if childPID <= 0 {
		cancel()
		_ = cmd.Wait()
		sandbox.CleanupCommand(cmd)
		t.Fatal("shell did not create child pid file")
	}
	cancel()
	_ = cmd.Wait()
	sandbox.CleanupCommand(cmd)
	for deadline = time.Now().Add(time.Second); time.Now().Before(deadline); {
		if err := syscall.Kill(childPID, 0); errors.Is(err, syscall.ESRCH) {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("child process %d survived foreground command cancellation", childPID)
}

func TestMacOSSandboxExecutableIgnoresPath(t *testing.T) {
	originalPath := os.Getenv("PATH")
	t.Setenv("PATH", t.TempDir())
	sandbox, err := NewShellSandbox(ShellSandboxConfig{Enabled: true, WorkspaceRoot: t.TempDir()})
	if err != nil {
		t.Fatalf("sandbox setup failed after PATH change from %q: %v", originalPath, err)
	}
	backend, ok := sandbox.backend.(*darwinShellSandboxBackend)
	if !ok || backend.path != "/usr/bin/sandbox-exec" {
		t.Fatalf("sandbox backend = %#v, want pinned /usr/bin/sandbox-exec", sandbox.backend)
	}
}

func TestMacOSShellSandboxGoBuildUsesPrivateScratch(t *testing.T) {
	workspace := t.TempDir()
	source := `package main
import "fmt"
func main() { fmt.Println("sandbox-build-ok") }
`
	if err := os.WriteFile(filepath.Join(workspace, "main.go"), []byte(source), 0600); err != nil {
		t.Fatal(err)
	}
	goBinary, err := exec.LookPath("go")
	if err != nil {
		t.Skipf("Go toolchain unavailable: %v", err)
	}
	sandbox, err := NewShellSandbox(ShellSandboxConfig{Enabled: true, WorkspaceRoot: workspace})
	if err != nil {
		t.Fatal(err)
	}
	cmd, err := sandbox.Command(context.Background(), goBinary, "build", "-o", "built", "main.go")
	if err != nil {
		t.Fatal(err)
	}
	output, err := cmd.CombinedOutput()
	sandbox.CleanupCommand(cmd)
	if err != nil {
		t.Fatalf("standard-library Go build failed under sandbox: %v\n%s", err, output)
	}
	if _, err := os.Stat(filepath.Join(workspace, "built")); err != nil {
		t.Fatalf("Go build did not create workspace output: %v", err)
	}
}
