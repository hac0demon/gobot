package agent

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestEnrichPromptWithFileContext_DirectoryBundling(t *testing.T) {
	tmpDir := t.TempDir()
	origWd, _ := os.Getwd()
	_ = os.Chdir(tmpDir)
	defer func() { _ = os.Chdir(origWd) }()

	// Create test structure:
	// target/manifests/ (2 yaml files)
	// bazel-out/manifests/ (5 yaml files - SHOULD BE IGNORED)
	// other/manifests/ (1 yaml file - SHOULD BE IGNORED)
	targetDir := filepath.Join("platform", "helm-charts", "vmsp", "nwf-upgrade-plugin", "manifests")
	_ = os.MkdirAll(targetDir, 0755)
	_ = os.WriteFile(filepath.Join(targetDir, "package.yaml"), []byte("kind: Package"), 0644)
	_ = os.WriteFile(filepath.Join(targetDir, "version.yaml"), []byte("version: 1.0"), 0644)

	bazelDir := filepath.Join("bazel-out", "manifests")
	_ = os.MkdirAll(bazelDir, 0755)
	for i := 0; i < 5; i++ {
		_ = os.WriteFile(filepath.Join(bazelDir, fmt.Sprintf("gen%d.yaml", i)), []byte("generated"), 0644)
	}

	otherDir := filepath.Join("other", "manifests")
	_ = os.MkdirAll(otherDir, 0755)
	_ = os.WriteFile(filepath.Join(otherDir, "wrong.yaml"), []byte("wrong"), 0644)

	ctx := context.Background()

	t.Run("Exact Directory Match Bundles Only Target Files", func(t *testing.T) {
		prompt := "Look at platform/helm-charts/vmsp/nwf-upgrade-plugin/manifests for changes"
		enriched := EnrichPromptWithFileContext(ctx, nil, prompt)

		if !strings.Contains(enriched, "[ATTACHED PACKAGE BUNDLE: platform/helm-charts/vmsp/nwf-upgrade-plugin/manifests (2 files,") {
			t.Errorf("expected bundle for targetDir with 2 files, got:\n%s", enriched)
		}
		if strings.Contains(enriched, "gen0.yaml") || strings.Contains(enriched, "wrong.yaml") {
			t.Errorf("auto-context leaked files from ignored/unrelated directories:\n%s", enriched)
		}
	})

	t.Run("Fallback Matching Suffix Verification", func(t *testing.T) {
		// Prompt referencing partial path that doesn't exist directly via os.Stat from CWD
		prompt := "Look at vmsp/nwf-upgrade-plugin/manifests"
		enriched := EnrichPromptWithFileContext(ctx, nil, prompt)

		if !strings.Contains(enriched, "package.yaml") || !strings.Contains(enriched, "version.yaml") {
			t.Errorf("fallback suffix matching failed to locate target manifests:\n%s", enriched)
		}
	})
}
