package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestCreateGitWorktreeCreatesBranchWithoutChangingDirtyParent(t *testing.T) {
	repo, parent := initTestGitRepo(t)
	if err := os.WriteFile(filepath.Join(repo, "tracked.txt"), []byte("dirty tracked contents"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(repo, "untracked.txt"), []byte("untracked parent data"), 0600); err != nil {
		t.Fatal(err)
	}
	statusBefore := mustGit(t, repo, "status", "--porcelain")
	trackedBefore, err := os.ReadFile(filepath.Join(repo, "tracked.txt"))
	if err != nil {
		t.Fatal(err)
	}
	target := filepath.Join(parent, "checkout with spaces")
	resolvedParent, err := filepath.EvalSymlinks(parent)
	if err != nil {
		t.Fatal(err)
	}
	got, err := createGitWorktree(context.Background(), repo, target, WorktreeOptions{Branch: "feature/fork", CreateBranch: true})
	if err != nil {
		t.Fatal(err)
	}
	if got.Path != filepath.Join(resolvedParent, filepath.Base(target)) || got.Branch != "feature/fork" || got.Detached || !got.CreatedBranch {
		t.Fatalf("unexpected result: %+v", got)
	}
	if content, err := os.ReadFile(filepath.Join(target, "tracked.txt")); err != nil || string(content) != "committed contents" {
		t.Fatalf("new worktree included dirty parent edit: content=%q err=%v", content, err)
	}
	if _, err := os.Lstat(filepath.Join(target, "untracked.txt")); !os.IsNotExist(err) {
		t.Fatalf("new worktree included parent untracked file: %v", err)
	}
	if statusAfter := mustGit(t, repo, "status", "--porcelain"); statusAfter != statusBefore {
		t.Fatalf("parent Git status changed\nbefore: %q\nafter:  %q", statusBefore, statusAfter)
	}
	trackedAfter, err := os.ReadFile(filepath.Join(repo, "tracked.txt"))
	if err != nil || string(trackedAfter) != string(trackedBefore) {
		t.Fatalf("parent tracked file changed: content=%q err=%v", trackedAfter, err)
	}
}

func TestCreateGitWorktreeUsesExistingBranchOrDetachedHead(t *testing.T) {
	repo, parent := initTestGitRepo(t)
	mustGit(t, repo, "branch", "feature/existing")
	existingPath := filepath.Join(parent, "existing")
	got, err := createGitWorktree(context.Background(), repo, existingPath, WorktreeOptions{Branch: "feature/existing"})
	if err != nil {
		t.Fatal(err)
	}
	if got.Branch != "feature/existing" || got.Detached || got.CreatedBranch {
		t.Fatalf("unexpected existing-branch result: %+v", got)
	}
	detachedPath := filepath.Join(parent, "detached")
	detached, err := createGitWorktree(context.Background(), repo, detachedPath, WorktreeOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if !detached.Detached || detached.Branch != "" || detached.CreatedBranch {
		t.Fatalf("unexpected detached result: %+v", detached)
	}
	head := strings.TrimSpace(mustGit(t, repo, "rev-parse", "HEAD"))
	if gotHead := strings.TrimSpace(mustGit(t, detachedPath, "rev-parse", "HEAD")); gotHead != head {
		t.Fatalf("detached worktree has HEAD %s, want %s", gotHead, head)
	}
}

func TestCreateGitWorktreeRejectsUnsafeOrAmbiguousRequests(t *testing.T) {
	repo, parent := initTestGitRepo(t)
	tests := []struct {
		name string
		path string
		opts WorktreeOptions
		want string
	}{
		{name: "existing target", path: repo, want: "already exists"},
		{name: "inside repository", path: filepath.Join(repo, "nested-worktree"), want: "outside"},
		{name: "missing parent", path: filepath.Join(parent, "missing", "checkout"), want: "parent must exist"},
		{name: "invalid branch", path: filepath.Join(parent, "bad-name"), opts: WorktreeOptions{Branch: "../oops"}, want: "invalid branch"},
		{name: "missing branch without create", path: filepath.Join(parent, "missing-branch"), opts: WorktreeOptions{Branch: "new/name"}, want: "use --new"},
		{name: "new without branch", path: filepath.Join(parent, "new-no-name"), opts: WorktreeOptions{CreateBranch: true}, want: "branch name is required"},
		{name: "checked out branch", path: filepath.Join(parent, "current-branch"), opts: WorktreeOptions{Branch: strings.TrimSpace(mustGit(t, repo, "branch", "--show-current"))}, want: "already checked out"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, err := createGitWorktree(context.Background(), repo, tc.path, tc.opts)
			if err == nil || !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %v, want substring %q", err, tc.want)
			}
			if tc.name != "existing target" {
				if _, statErr := os.Lstat(tc.path); !os.IsNotExist(statErr) {
					t.Fatalf("failed request left target path: %v", statErr)
				}
			}
		})
	}
}

func TestCreateGitWorktreeCreateBranchCollisionLeavesExistingBranch(t *testing.T) {
	repo, parent := initTestGitRepo(t)
	mustGit(t, repo, "branch", "feature/collision")
	target := filepath.Join(parent, "collision")
	_, err := createGitWorktree(context.Background(), repo, target, WorktreeOptions{Branch: "feature/collision", CreateBranch: true})
	if err == nil || !strings.Contains(err.Error(), "already exists") {
		t.Fatalf("expected create collision error, got %v", err)
	}
	if _, err := os.Lstat(target); !os.IsNotExist(err) {
		t.Fatalf("branch collision left a target path: %v", err)
	}
	if _, err := runGit(context.Background(), repo, "show-ref", "--verify", "refs/heads/feature/collision"); err != nil {
		t.Fatalf("existing branch was removed: %v", err)
	}
}

func TestCreateGitWorktreeDoesNotDeleteBranchWonByConcurrentWriter(t *testing.T) {
	repo, parent := initTestGitRepo(t)
	target := filepath.Join(parent, "race-target")
	branch := "feature/race"
	previousRunner := gitCommandRunner
	defer func() { gitCommandRunner = previousRunner }()
	wonRace := false
	gitCommandRunner = func(ctx context.Context, root string, args ...string) ([]byte, error) {
		if len(args) >= 1 && args[0] == "update-ref" && !wonRace {
			wonRace = true
			if _, err := executeGit(ctx, root, "branch", branch); err != nil {
				return nil, err
			}
		}
		return executeGit(ctx, root, args...)
	}
	_, err := createGitWorktree(context.Background(), repo, target, WorktreeOptions{Branch: branch, CreateBranch: true})
	if err == nil || !strings.Contains(err.Error(), "create branch") {
		t.Fatalf("expected atomic branch-create race error, got %v", err)
	}
	if !wonRace {
		t.Fatal("test runner did not inject the concurrent branch creation")
	}
	if _, err := executeGit(context.Background(), repo, "show-ref", "--verify", "refs/heads/"+branch); err != nil {
		t.Fatalf("concurrent branch was incorrectly removed: %v", err)
	}
	if _, err := os.Lstat(target); !os.IsNotExist(err) {
		t.Fatalf("race failure left a target path: %v", err)
	}
}

func initTestGitRepo(t *testing.T) (repo, parent string) {
	t.Helper()
	parent = t.TempDir()
	repo = filepath.Join(parent, "repo")
	if err := os.Mkdir(repo, 0700); err != nil {
		t.Fatal(err)
	}
	mustGit(t, repo, "init", "-b", "main")
	mustGit(t, repo, "config", "user.name", "Gobot Test")
	mustGit(t, repo, "config", "user.email", "gobot-test@example.invalid")
	if err := os.WriteFile(filepath.Join(repo, "tracked.txt"), []byte("committed contents"), 0600); err != nil {
		t.Fatal(err)
	}
	mustGit(t, repo, "add", "tracked.txt")
	mustGit(t, repo, "commit", "-m", "initial")
	return repo, parent
}

func mustGit(t *testing.T, repo string, args ...string) string {
	t.Helper()
	out, err := runGit(context.Background(), repo, args...)
	if err != nil {
		t.Fatalf("git %s failed: %v", strings.Join(args, " "), err)
	}
	return string(out)
}
