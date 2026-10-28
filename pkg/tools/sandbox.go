package tools

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
)

// ShellSandboxConfig controls the opt-in platform sandbox used by shell tools.
// The sandbox allows network access by default; set NetworkDisabled to deny it.
type ShellSandboxConfig struct {
	Enabled            bool
	WorkspaceRoot      string
	NetworkDisabled    bool
	AllowGitMetadata   bool
	AllowGobotMetadata bool
}

// ShellSandbox wraps commands in the current platform's process sandbox. A nil
// *ShellSandbox means the caller did not opt in and preserves normal behavior.
type ShellSandbox struct {
	workspaceRoot      string
	backend            shellSandboxBackend
	networkDisabled    bool
	allowGitMetadata   bool
	allowGobotMetadata bool
	mu                 sync.Mutex
	scratch            map[*exec.Cmd]sandboxScratch
}

type shellSandboxBackend interface {
	Command(ctx context.Context, cwd, scratchDir, executable string, args ...string) (*exec.Cmd, error)
}

type sandboxScratch struct {
	path string
	info os.FileInfo
}

// NewShellSandbox creates the requested sandbox. Disabled configuration
// returns (nil, nil); enabled configuration fails closed on unsupported or
// unavailable platforms and on invalid workspace roots.
func NewShellSandbox(config ShellSandboxConfig) (*ShellSandbox, error) {
	if !config.Enabled {
		return nil, nil
	}
	if strings.TrimSpace(config.WorkspaceRoot) == "" {
		return nil, errors.New("shell sandbox workspace root is required")
	}
	root, err := filepath.Abs(config.WorkspaceRoot)
	if err != nil {
		return nil, fmt.Errorf("resolve shell sandbox workspace: %w", err)
	}
	root, err = filepath.EvalSymlinks(root)
	if err != nil {
		return nil, fmt.Errorf("resolve shell sandbox workspace symlinks: %w", err)
	}
	if filepath.Dir(root) == root {
		return nil, errors.New("shell sandbox workspace cannot be the filesystem root")
	}
	info, err := os.Stat(root)
	if err != nil {
		return nil, fmt.Errorf("stat shell sandbox workspace: %w", err)
	}
	if !info.IsDir() {
		return nil, errors.New("shell sandbox workspace root must be a directory")
	}
	if !config.AllowGitMetadata || !config.AllowGobotMetadata {
		for name, allowed := range map[string]bool{".git": config.AllowGitMetadata, ".gobot": config.AllowGobotMetadata} {
			if allowed {
				continue
			}
			path := filepath.Join(root, name)
			entry, statErr := os.Lstat(path)
			if statErr == nil && entry.Mode()&os.ModeSymlink != 0 {
				return nil, fmt.Errorf("shell sandbox cannot exclude symlinked workspace metadata path %s", name)
			}
			if statErr != nil && !errors.Is(statErr, os.ErrNotExist) {
				return nil, fmt.Errorf("inspect workspace metadata path %s: %w", name, statErr)
			}
		}
	}
	backend, err := newPlatformShellSandboxBackend(config, root)
	if err != nil {
		return nil, err
	}
	return &ShellSandbox{
		workspaceRoot: root, backend: backend,
		networkDisabled:  config.NetworkDisabled,
		allowGitMetadata: config.AllowGitMetadata, allowGobotMetadata: config.AllowGobotMetadata,
		scratch: make(map[*exec.Cmd]sandboxScratch),
	}, nil
}

// WorkspaceRoot returns the canonical workspace path authorized by this sandbox.
func (s *ShellSandbox) WorkspaceRoot() string {
	if s == nil {
		return ""
	}
	return s.workspaceRoot
}

// Command creates a command whose working directory is the sandbox workspace.
func (s *ShellSandbox) Command(ctx context.Context, executable string, args ...string) (*exec.Cmd, error) {
	return s.CommandInWorkspace(ctx, s.workspaceRoot, executable, args...)
}

// CommandInWorkspace creates a sandboxed command in cwd after resolving and
// checking that cwd remains inside the canonical workspace.
func (s *ShellSandbox) CommandInWorkspace(ctx context.Context, cwd, executable string, args ...string) (*exec.Cmd, error) {
	if s == nil {
		return nil, errors.New("shell sandbox is not configured")
	}
	resolved, err := s.resolveWorkspacePath(cwd)
	if err != nil {
		return nil, err
	}
	scratchDir, err := os.MkdirTemp(s.workspaceRoot, ".gobot-sandbox-tmp-")
	if err != nil {
		return nil, fmt.Errorf("create private shell sandbox scratch directory: %w", err)
	}
	scratchInfo, err := os.Lstat(scratchDir)
	if err != nil {
		_ = os.RemoveAll(scratchDir)
		return nil, fmt.Errorf("inspect private shell sandbox scratch directory: %w", err)
	}
	for _, child := range []string{"gocache", "gopath", "gopath/pkg/mod"} {
		if err := os.MkdirAll(filepath.Join(scratchDir, child), 0700); err != nil {
			_ = os.RemoveAll(scratchDir)
			return nil, fmt.Errorf("prepare shell sandbox scratch directory: %w", err)
		}
	}
	cmd, err := s.backend.Command(ctx, resolved, scratchDir, executable, args...)
	if err != nil {
		_ = os.RemoveAll(scratchDir)
		return nil, err
	}
	configureProcessGroup(cmd)
	if ctx != nil {
		cmd.Cancel = func() error { return stopProcessGroup(cmd.Process) }
	}
	cmd.Env = sandboxEnvironment(os.Environ(), scratchDir)
	s.mu.Lock()
	s.scratch[cmd] = sandboxScratch{path: scratchDir, info: scratchInfo}
	s.mu.Unlock()
	return cmd, nil
}

// CleanupCommand removes the private temporary and Go cache directory created
// for cmd. Call it after Run/Wait, including when Start fails.
func (s *ShellSandbox) CleanupCommand(cmd *exec.Cmd) {
	if s == nil || cmd == nil {
		return
	}
	s.mu.Lock()
	scratch := s.scratch[cmd]
	delete(s.scratch, cmd)
	s.mu.Unlock()
	if scratch.path == "" || scratch.info == nil {
		return
	}
	currentInfo, err := os.Lstat(scratch.path)
	if err != nil || !os.SameFile(scratch.info, currentInfo) || !currentInfo.IsDir() {
		return
	}
	_ = os.RemoveAll(scratch.path)
}

func (s *ShellSandbox) resolveWorkspacePath(path string) (string, error) {
	if strings.TrimSpace(path) == "" {
		path = s.workspaceRoot
	}
	if !filepath.IsAbs(path) {
		path = filepath.Join(s.workspaceRoot, path)
	}
	abs, err := filepath.Abs(filepath.Clean(path))
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", fmt.Errorf("resolve sandbox working directory: %w", err)
	}
	rel, err := filepath.Rel(s.workspaceRoot, resolved)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return "", errors.New("sandbox working directory must remain inside the workspace")
	}
	info, err := os.Stat(resolved)
	if err != nil {
		return "", err
	}
	if !info.IsDir() {
		return "", errors.New("sandbox working directory must be a directory")
	}
	return resolved, nil
}

func (s *ShellSandbox) profile(scratchDir string) (string, error) {
	var rules []string
	rules = append(rules,
		"(version 1)",
		"(deny default)",
		"(allow process-exec)",
		"(allow process-fork)",
		"(allow file-map-executable)",
		"(allow sysctl-read)",
		"(allow file-read-metadata)",
		"(allow file-read* (literal \"/\"))",
	)
	readRoots := []string{
		s.workspaceRoot,
		"/System", "/usr/bin", "/usr/sbin", "/usr/lib", "/bin", "/sbin",
		"/Library/Developer/CommandLineTools", "/Library/Apple/usr/libexec/oah",
		"/Library/Apple/usr/share/rosetta", "/opt/homebrew", "/usr/local",
		"/private/etc", "/dev", "/private/var/db/dyld", scratchDir,
	}
	for _, root := range readRoots {
		if _, err := os.Stat(root); err == nil {
			rules = append(rules, fmt.Sprintf("(allow file-read* (subpath %s))", sbplString(root)))
		}
	}
	rules = append(rules, fmt.Sprintf("(allow file-write* (subpath %s))", sbplString(s.workspaceRoot)))
	if !s.allowGitMetadata {
		rules = append(rules, sbplDenyPath(s.workspaceRoot, ".git"))
	}
	if !s.allowGobotMetadata {
		rules = append(rules, sbplDenyPath(s.workspaceRoot, ".gobot"))
	}
	if s.networkDisabled {
		rules = append(rules, "(deny network*)")
	} else {
		rules = append(rules, "(allow network*)")
	}
	return strings.Join(rules, "\n"), nil
}

func sbplDenyPath(root, name string) string {
	return fmt.Sprintf("(deny file-read* file-write* (subpath %s))", sbplString(filepath.Join(root, name)))
}

// sbplString quotes a filesystem path for the sandbox profile language.
func sbplString(path string) string {
	return strconv.Quote(path)
}

func sandboxEnvironment(source []string, scratchDir string) []string {
	allowed := map[string]bool{
		"PATH": true, "HOME": true, "USER": true, "LOGNAME": true, "SHELL": true,
		"TERM": true, "LANG": true, "LC_ALL": true, "LC_CTYPE": true,
		"GOROOT":      true,
		"CGO_ENABLED": true, "GOOS": true, "GOARCH": true, "DEVELOPER_DIR": true, "SDKROOT": true,
	}
	result := make([]string, 0, len(source))
	for _, item := range source {
		key, _, ok := strings.Cut(item, "=")
		if !ok || !allowed[key] && !strings.HasPrefix(key, "LC_") {
			continue
		}
		result = append(result, item)
	}
	result = append(result,
		"TMPDIR="+scratchDir,
		"GOCACHE="+filepath.Join(scratchDir, "gocache"),
		"GOPATH="+filepath.Join(scratchDir, "gopath"),
		"GOMODCACHE="+filepath.Join(scratchDir, "gopath", "pkg", "mod"),
	)
	return result
}
