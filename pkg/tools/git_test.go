package tools

import "testing"

func TestGitCommitToolIsDangerous(t *testing.T) {
	if !(&GitCommitTool{}).IsDangerous() {
		t.Fatal("GitCommitTool.IsDangerous() = false, want true")
	}
}
