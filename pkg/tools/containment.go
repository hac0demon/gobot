package tools

import (
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

// maxFileReadBytes bounds how much file content a read tool returns inline.
// Larger files are reported as truncated so a single read can never dump an
// unbounded body into the model context; the executor archives the bounded
// result and the agent pages further bytes with line ranges or read_tool_artifact.
const maxFileReadBytes = 256 << 10

// resolveWorkspaceRoot returns an absolute, symlink-resolved workspace root. An
// empty root falls back to the process working directory, which is the workspace
// in both interactive and headless runs (projectRoot/workspaceRoot are os.Getwd()).
func resolveWorkspaceRoot(root string) (string, error) {
	if strings.TrimSpace(root) == "" {
		root = "."
	}
	abs, err := filepath.Abs(root)
	if err != nil {
		return "", err
	}
	resolved, err := filepath.EvalSymlinks(abs)
	if err != nil {
		return "", fmt.Errorf("resolve workspace root: %w", err)
	}
	return resolved, nil
}

// resolveExistingAncestor resolves symlinks in the nearest existing ancestor of
// path and re-joins the missing trailing components, so a create target is
// compared against the same resolved tree as the workspace root even when the
// file itself does not exist yet.
func resolveExistingAncestor(path string) (string, error) {
	var missing []string
	cur := path
	for {
		_, err := os.Lstat(cur)
		if err == nil {
			break
		}
		if !errors.Is(err, os.ErrNotExist) {
			return "", err
		}
		parent := filepath.Dir(cur)
		if parent == cur {
			return "", fmt.Errorf("cannot resolve an existing ancestor of %q", path)
		}
		missing = append(missing, filepath.Base(cur))
		cur = parent
	}
	resolved, err := filepath.EvalSymlinks(cur)
	if err != nil {
		return "", err
	}
	for i := len(missing) - 1; i >= 0; i-- {
		resolved = filepath.Join(resolved, missing[i])
	}
	return filepath.Clean(resolved), nil
}

// containWriteTarget resolves a write destination inside the workspace and
// refuses symlink targets and any path that escapes the resolved root. It reuses
// the same containment discipline as the apply_patch preflight so every write
// path shares one containment decision instead of writing freely.
func containWriteTarget(root, target string) (string, error) {
	if strings.TrimSpace(target) == "" {
		return "", errors.New("target path is required")
	}
	resolvedRoot, err := resolveWorkspaceRoot(root)
	if err != nil {
		return "", err
	}
	input := target
	if !filepath.IsAbs(input) {
		input = filepath.Join(resolvedRoot, input)
	}
	absTarget := filepath.Clean(input)

	// Refuse to write through an existing symlink target, mirroring apply_patch's
	// "regular non-symlink file" requirement.
	if info, err := os.Lstat(absTarget); err == nil {
		if info.Mode()&os.ModeSymlink != 0 {
			return "", fmt.Errorf("target %q is a symlink; refusing to write through it", target)
		}
		if !info.Mode().IsRegular() {
			return "", fmt.Errorf("target %q is not a regular file", target)
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return "", err
	}

	resolvedTarget, err := resolveExistingAncestor(absTarget)
	if err != nil {
		return "", err
	}
	rel, err := filepath.Rel(resolvedRoot, resolvedTarget)
	if err != nil || rel == "." || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return "", fmt.Errorf("path %q is outside the workspace", target)
	}
	return resolvedTarget, nil
}

// readBoundedFile reads at most maxBytes bytes and reports whether more remain,
// so callers bound both memory and inline output instead of os.ReadFile dumping
// an entire file.
func readBoundedFile(path string, maxBytes int) ([]byte, bool, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, false, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, int64(maxBytes)+1))
	if err != nil {
		return nil, false, err
	}
	if len(data) > maxBytes {
		return data[:maxBytes], true, nil
	}
	return data, false, nil
}

// fileModeForWrite preserves an existing file's permission bits; a new file gets
// 0644. This matches apply_patch's mode-preserving commit instead of forcing
// 0644 over every overwrite.
func fileModeForWrite(path string) os.FileMode {
	if info, err := os.Lstat(path); err == nil && info.Mode().IsRegular() {
		return info.Mode().Perm()
	}
	return 0644
}
