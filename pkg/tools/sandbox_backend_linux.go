//go:build linux

package tools

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
)

const linuxSandboxProbeTimeout = 5 * time.Second

type linuxShellSandboxBackend struct {
	workspaceRoot      string
	bubblewrap         string
	networkDisabled    bool
	allowGitMetadata   bool
	allowGobotMetadata bool
}

func newPlatformShellSandboxBackend(config ShellSandboxConfig, canonicalRoot string) (shellSandboxBackend, error) {
	bubblewrap, err := findTrustedBubblewrap()
	if err != nil {
		return nil, err
	}
	backend := &linuxShellSandboxBackend{
		workspaceRoot: canonicalRoot, bubblewrap: bubblewrap,
		networkDisabled:  config.NetworkDisabled,
		allowGitMetadata: config.AllowGitMetadata, allowGobotMetadata: config.AllowGobotMetadata,
	}
	if err := backend.probeNamespaces(); err != nil {
		return nil, err
	}
	return backend, nil
}

// findTrustedBubblewrap deliberately ignores PATH. A shell sandbox must not
// silently run a caller-controlled wrapper in place of the system bwrap.
func findTrustedBubblewrap() (string, error) {
	return findTrustedBubblewrapIn([]string{"/usr/bin/bwrap", "/bin/bwrap"})
}

func findTrustedBubblewrapIn(candidates []string) (string, error) {
	for _, candidate := range candidates {
		info, err := os.Stat(candidate)
		if err != nil {
			continue
		}
		if !info.Mode().IsRegular() || info.Mode().Perm()&0111 == 0 {
			continue
		}
		stat, ok := info.Sys().(*syscall.Stat_t)
		if !ok || stat.Uid != 0 || info.Mode().Perm()&0022 != 0 {
			continue
		}
		return candidate, nil
	}
	return "", errors.New("Linux shell sandbox requires a root-owned, non-writable bubblewrap executable at /usr/bin/bwrap or /bin/bwrap")
}

func (b *linuxShellSandboxBackend) probeNamespaces() error {
	ctx, cancel := context.WithTimeout(context.Background(), linuxSandboxProbeTimeout)
	defer cancel()
	args := []string{"--die-with-parent", "--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts"}
	if b.networkDisabled {
		args = append(args, "--unshare-net")
	}
	args = append(args, "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp")
	for _, root := range []string{"/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc"} {
		if _, err := os.Stat(root); err == nil {
			args = append(args, "--ro-bind", root, root)
		}
	}
	args = append(args, "--", "/bin/true")
	output, err := exec.CommandContext(ctx, b.bubblewrap, args...).CombinedOutput()
	if err != nil {
		if ctx.Err() != nil {
			return fmt.Errorf("Linux shell sandbox namespace probe timed out: %w", ctx.Err())
		}
		message := strings.TrimSpace(string(output))
		if message != "" {
			return fmt.Errorf("Linux shell sandbox requires working unprivileged namespaces and bubblewrap: %w: %s", err, message)
		}
		return fmt.Errorf("Linux shell sandbox requires working unprivileged namespaces and bubblewrap: %w", err)
	}
	return nil
}

func (b *linuxShellSandboxBackend) Command(ctx context.Context, cwd, scratchDir, executable string, args ...string) (*exec.Cmd, error) {
	argv, err := b.commandArgs(cwd, scratchDir, executable, args...)
	if err != nil {
		return nil, err
	}
	if ctx != nil {
		return exec.CommandContext(ctx, b.bubblewrap, argv...), nil
	}
	return exec.Command(b.bubblewrap, argv...), nil
}

func (b *linuxShellSandboxBackend) commandArgs(cwd, scratchDir, executable string, commandArgs ...string) ([]string, error) {
	if !pathWithin(b.workspaceRoot, cwd) {
		return nil, errors.New("sandbox working directory must remain inside the workspace")
	}
	if scratchDir == "" {
		return nil, errors.New("shell sandbox scratch directory is required")
	}
	if executable == "" {
		return nil, errors.New("shell sandbox command is required")
	}

	// Bind source directories used to mask excluded metadata. They are inside
	// the per-command scratch tree and disappear during normal sandbox cleanup.
	emptyDir := filepath.Join(scratchDir, "sandbox-empty-dir")
	if err := os.MkdirAll(emptyDir, 0700); err != nil {
		return nil, fmt.Errorf("prepare private metadata mask: %w", err)
	}
	emptyFile := filepath.Join(scratchDir, "sandbox-empty-file")
	file, err := os.OpenFile(emptyFile, os.O_CREATE|os.O_RDONLY, 0600)
	if err != nil {
		return nil, fmt.Errorf("prepare private metadata mask: %w", err)
	}
	if err := file.Close(); err != nil {
		return nil, fmt.Errorf("prepare private metadata mask: %w", err)
	}

	argv := []string{
		"--die-with-parent",
		"--unshare-user", "--unshare-pid", "--unshare-ipc", "--unshare-uts",
	}
	if b.networkDisabled {
		argv = append(argv, "--unshare-net")
	}
	argv = append(argv, "--proc", "/proc", "--dev", "/dev")

	// Keep host runtime and command lookup files available read-only. In
	// particular, never bind /home, /root, or the user's configured HOME.
	for _, root := range []string{"/usr", "/bin", "/sbin", "/lib", "/lib64", "/etc", "/opt"} {
		if _, err := os.Stat(root); err == nil {
			argv = append(argv, "--ro-bind", root, root)
		}
	}
	// Give processes an isolated conventional temp directory. The per-command
	// scratch and caches remain mounted at their workspace path through the
	// workspace bind below.
	argv = append(argv, "--tmpfs", "/tmp")

	// The workspace is the only host tree mounted writable. Create only its
	// virtual ancestors; this does not expose sibling files in a user's home.
	argv = appendVirtualParents(argv, b.workspaceRoot)
	argv = append(argv, "--bind", b.workspaceRoot, b.workspaceRoot)
	argv = append(argv, "--chdir", cwd)

	for _, item := range []struct {
		name    string
		allowed bool
	}{{".git", b.allowGitMetadata}, {".gobot", b.allowGobotMetadata}} {
		if item.allowed {
			continue
		}
		hostPath := filepath.Join(b.workspaceRoot, item.name)
		info, err := os.Lstat(hostPath)
		if errors.Is(err, os.ErrNotExist) {
			// There is no host metadata to expose. Masking a nonexistent path
			// below a writable workspace bind would create a mountpoint in the
			// host tree, so a subprocess may create this name as a workspace file.
			continue
		}
		if err != nil {
			return nil, fmt.Errorf("inspect workspace metadata path %s: %w", item.name, err)
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return nil, fmt.Errorf("shell sandbox cannot exclude symlinked workspace metadata path %s", item.name)
		}
		source := emptyFile
		if info.IsDir() {
			source = emptyDir
		}
		argv = append(argv, "--ro-bind", source, hostPath)
	}

	argv = append(argv, "--", executable)
	argv = append(argv, commandArgs...)
	return argv, nil
}

func appendVirtualParents(args []string, path string) []string {
	path = filepath.Clean(path)
	if path == "/" {
		return args
	}
	parts := strings.Split(strings.TrimPrefix(path, string(filepath.Separator)), string(filepath.Separator))
	current := ""
	for _, part := range parts[:len(parts)-1] {
		current = filepath.Join(current, part)
		args = appendVirtualDir(args, string(filepath.Separator)+current)
	}
	return args
}

func appendVirtualDir(args []string, path string) []string {
	for i := 0; i+1 < len(args); i++ {
		if (args[i] == "--dir" || args[i] == "--tmpfs" || args[i] == "--proc" || args[i] == "--dev") && args[i+1] == path {
			return args
		}
		if (args[i] == "--bind" || args[i] == "--ro-bind") && i+2 < len(args) && args[i+2] == path {
			return args
		}
	}
	return append(args, "--dir", path)
}

func pathWithin(root, candidate string) bool {
	rel, err := filepath.Rel(root, candidate)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}
