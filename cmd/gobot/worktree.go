package main

import (
	"bufio"
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

const gitWorktreeTimeout = 2 * time.Minute
const maxGitOutputBytes = 4 << 20

// WorktreeOptions makes branch creation explicit. With no branch, a detached
// worktree at the repository's current HEAD is created.
type WorktreeOptions struct {
	Branch       string
	CreateBranch bool
}

// GitWorktree describes the location created by createGitWorktree.
type GitWorktree struct {
	Path          string
	Branch        string
	Detached      bool
	CreatedBranch bool
}

type gitRunnerFunc func(ctx context.Context, repoRoot string, args ...string) ([]byte, error)

// Tests may replace the runner to exercise interrupted Git operations.
var gitCommandRunner gitRunnerFunc = executeGit

// createGitWorktree creates a linked worktree without changing the caller's
// working directory or mutating its index, worktree files, stash, or branch.
// Relative target paths are interpreted relative to repoRoot.
func createGitWorktree(ctx context.Context, repoRoot, targetPath string, opts WorktreeOptions) (GitWorktree, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if strings.TrimSpace(repoRoot) == "" || strings.TrimSpace(targetPath) == "" {
		return GitWorktree{}, errors.New("repository and target paths are required")
	}
	if err := ctx.Err(); err != nil {
		return GitWorktree{}, err
	}
	root, err := discoverGitRoot(ctx, repoRoot)
	if err != nil {
		return GitWorktree{}, err
	}
	target := targetPath
	if !filepath.IsAbs(target) {
		target = filepath.Join(root, target)
	}
	target, err = filepath.Abs(target)
	if err != nil {
		return GitWorktree{}, fmt.Errorf("resolve worktree target: %w", err)
	}
	parent := filepath.Dir(target)
	parentInfo, err := os.Stat(parent)
	if err != nil {
		return GitWorktree{}, fmt.Errorf("worktree target parent must exist: %w", err)
	}
	if !parentInfo.IsDir() {
		return GitWorktree{}, errors.New("worktree target parent is not a directory")
	}
	parent, err = filepath.EvalSymlinks(parent)
	if err != nil {
		return GitWorktree{}, fmt.Errorf("resolve worktree target parent: %w", err)
	}
	target = filepath.Join(parent, filepath.Base(target))
	if _, err := os.Lstat(target); err == nil {
		return GitWorktree{}, fmt.Errorf("worktree target already exists: %s", target)
	} else if !errors.Is(err, os.ErrNotExist) {
		return GitWorktree{}, fmt.Errorf("inspect worktree target: %w", err)
	}
	if pathWithin(root, target) {
		return GitWorktree{}, errors.New("worktree target must be outside the current repository worktree")
	}
	if opts.CreateBranch && strings.TrimSpace(opts.Branch) == "" {
		return GitWorktree{}, errors.New("a branch name is required when creating a branch")
	}
	if opts.Branch != "" {
		if strings.TrimSpace(opts.Branch) != opts.Branch {
			return GitWorktree{}, errors.New("branch name must not have leading or trailing whitespace")
		}
		if strings.HasPrefix(opts.Branch, "-") || strings.Contains(opts.Branch, "@{-") {
			return GitWorktree{}, fmt.Errorf("invalid branch name %q", opts.Branch)
		}
		if _, err := runGit(ctx, root, "check-ref-format", "refs/heads/"+opts.Branch); err != nil {
			return GitWorktree{}, fmt.Errorf("invalid branch name %q: %w", opts.Branch, err)
		}
		checkedOut, err := gitBranchCheckedOut(ctx, root, opts.Branch)
		if err != nil {
			return GitWorktree{}, err
		}
		if checkedOut {
			return GitWorktree{}, fmt.Errorf("branch %q is already checked out in another worktree", opts.Branch)
		}
		branchExists, err := gitLocalBranchExists(ctx, root, opts.Branch)
		if err != nil {
			return GitWorktree{}, err
		}
		if opts.CreateBranch && branchExists {
			return GitWorktree{}, fmt.Errorf("branch %q already exists; omit --new to use it", opts.Branch)
		}
		if !opts.CreateBranch && !branchExists {
			return GitWorktree{}, fmt.Errorf("branch %q does not exist; use --new to create it", opts.Branch)
		}
	}

	ownedBranch := false
	head := ""
	if opts.CreateBranch {
		head, err = gitOutput(ctx, root, "rev-parse", "HEAD")
		if err != nil {
			return GitWorktree{}, fmt.Errorf("resolve current HEAD: %w", err)
		}
		// Create the ref with an all-zero old value. This is an atomic
		// create-if-absent operation, so cleanup can only delete a branch we
		// actually created, even if another process wins the race.
		if _, err := runGit(ctx, root, "update-ref", "refs/heads/"+opts.Branch, head, strings.Repeat("0", len(head))); err != nil {
			return GitWorktree{}, fmt.Errorf("create branch %q: %w", opts.Branch, err)
		}
		ownedBranch = true
	}
	args := []string{"worktree", "add"}
	if opts.Branch == "" {
		args = append(args, "--detach")
	}
	args = append(args, target)
	if opts.Branch != "" {
		args = append(args, opts.Branch)
	}
	if _, err := runGit(ctx, root, args...); err != nil {
		// The request context may be canceled because Git was interrupted. Use a
		// fresh bounded context for cleanup so cancellation does not strand state.
		cleanupCtx, cancel := context.WithTimeout(context.Background(), gitWorktreeTimeout)
		defer cancel()
		residual := cleanupFailedWorktree(cleanupCtx, root, target, opts, head, ownedBranch)
		if residual != "" {
			return GitWorktree{}, fmt.Errorf("create worktree: %w; cleanup left %s", err, residual)
		}
		return GitWorktree{}, fmt.Errorf("create worktree: %w", err)
	}
	return GitWorktree{Path: target, Branch: opts.Branch, Detached: opts.Branch == "", CreatedBranch: opts.CreateBranch}, nil
}

func discoverGitRoot(ctx context.Context, path string) (string, error) {
	abs, err := filepath.Abs(path)
	if err != nil {
		return "", fmt.Errorf("resolve repository path: %w", err)
	}
	out, err := gitOutput(ctx, abs, "rev-parse", "--show-toplevel")
	if err != nil {
		return "", fmt.Errorf("discover Git repository: %w", err)
	}
	root, err := filepath.Abs(out)
	if err != nil {
		return "", fmt.Errorf("resolve Git repository root: %w", err)
	}
	return filepath.EvalSymlinks(root)
}

func gitBranchCheckedOut(ctx context.Context, repoRoot, branch string) (bool, error) {
	out, err := gitOutput(ctx, repoRoot, "worktree", "list", "--porcelain")
	if err != nil {
		return false, fmt.Errorf("list Git worktrees: %w", err)
	}
	want := "refs/heads/" + branch
	scanner := bufio.NewScanner(strings.NewReader(out))
	for scanner.Scan() {
		if strings.HasPrefix(scanner.Text(), "branch ") && strings.TrimPrefix(scanner.Text(), "branch ") == want {
			return true, nil
		}
	}
	if err := scanner.Err(); err != nil {
		return false, fmt.Errorf("parse Git worktree list: %w", err)
	}
	return false, nil
}

func gitLocalBranchExists(ctx context.Context, repoRoot, branch string) (bool, error) {
	_, err := runGit(ctx, repoRoot, "show-ref", "--verify", "--quiet", "refs/heads/"+branch)
	if err == nil {
		return true, nil
	}
	var exitErr *exec.ExitError
	if errors.As(err, &exitErr) && exitErr.ExitCode() == 1 {
		return false, nil
	}
	return false, fmt.Errorf("check local branch %q: %w", branch, err)
}

func runGit(ctx context.Context, repoRoot string, args ...string) ([]byte, error) {
	return gitCommandRunner(ctx, repoRoot, args...)
}

func executeGit(ctx context.Context, repoRoot string, args ...string) ([]byte, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	cmdCtx, cancel := context.WithTimeout(ctx, gitWorktreeTimeout)
	defer cancel()
	argv := append([]string{"-C", repoRoot}, args...)
	cmd := exec.CommandContext(cmdCtx, "git", argv...)
	stdout := &boundedGitBuffer{limit: maxGitOutputBytes}
	stderr := &boundedGitBuffer{limit: maxGitOutputBytes}
	cmd.Stdout = stdout
	cmd.Stderr = stderr
	err := cmd.Run()
	if err != nil {
		if cmdCtx.Err() != nil {
			return nil, cmdCtx.Err()
		}
		message := strings.TrimSpace(stderr.String())
		if message != "" {
			return nil, fmt.Errorf("git %s: %s: %w", strings.Join(args, " "), message, err)
		}
		return nil, fmt.Errorf("git %s: %w", strings.Join(args, " "), err)
	}
	if stdout.truncated || stderr.truncated {
		return nil, fmt.Errorf("git %s output exceeded the %d byte limit", strings.Join(args, " "), maxGitOutputBytes)
	}
	return stdout.Bytes(), nil
}

type boundedGitBuffer struct {
	bytes.Buffer
	limit     int
	truncated bool
}

func (b *boundedGitBuffer) Write(p []byte) (int, error) {
	remaining := b.limit - b.Len()
	if remaining <= 0 {
		b.truncated = true
		return len(p), nil
	}
	if len(p) > remaining {
		_, _ = b.Buffer.Write(p[:remaining])
		b.truncated = true
		return len(p), nil
	}
	return b.Buffer.Write(p)
}

var _ io.Writer = (*boundedGitBuffer)(nil)

func gitOutput(ctx context.Context, repoRoot string, args ...string) (string, error) {
	out, err := runGit(ctx, repoRoot, args...)
	if err != nil {
		return "", err
	}
	return strings.TrimSpace(string(out)), nil
}

func pathWithin(parent, candidate string) bool {
	rel, err := filepath.Rel(parent, candidate)
	if err != nil {
		return false
	}
	return rel == "." || (rel != ".." && !strings.HasPrefix(rel, ".."+string(os.PathSeparator)) && !filepath.IsAbs(rel))
}

func cleanupFailedWorktree(ctx context.Context, repoRoot, target string, opts WorktreeOptions, initialHead string, ownedBranch bool) string {
	registered := false
	list, err := gitOutput(ctx, repoRoot, "worktree", "list", "--porcelain")
	if err == nil {
		scanner := bufio.NewScanner(strings.NewReader(list))
		for scanner.Scan() {
			if strings.TrimPrefix(scanner.Text(), "worktree ") == target && strings.HasPrefix(scanner.Text(), "worktree ") {
				registered = true
				break
			}
		}
	}
	residual := ""
	if registered {
		if _, err := runGit(ctx, repoRoot, "worktree", "remove", target); err != nil {
			residual = target
			if opts.CreateBranch {
				residual += " and branch " + opts.Branch
			}
		} else {
			registered = false
		}
	} else if _, err := os.Lstat(target); err == nil {
		residual = target
	}
	if ownedBranch && opts.CreateBranch && initialHead != "" && !registered {
		checkedOut, checkErr := gitBranchCheckedOut(ctx, repoRoot, opts.Branch)
		if checkErr != nil || checkedOut {
			if residual != "" {
				residual += " and "
			}
			return residual + "branch " + opts.Branch + " (could not safely remove)"
		}
		if _, err := runGit(ctx, repoRoot, "update-ref", "-d", "refs/heads/"+opts.Branch, initialHead); err != nil {
			if exists, checkErr := gitLocalBranchExists(ctx, repoRoot, opts.Branch); checkErr == nil && exists {
				if residual != "" {
					residual += " and branch " + opts.Branch
				} else {
					residual = "branch " + opts.Branch
				}
			}
		}
	}
	return residual
}
