package tools

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
)

const (
	maxPatchInputBytes = 4 << 20
	maxPatchFileBytes  = 4 << 20
	maxPatchFiles      = 32
	maxPatchBatchBytes = 16 << 20
)

// ApplyPatchTool applies a preflighted, multi-file JSON patch inside a workspace.
type ApplyPatchTool struct {
	WorkspaceRoot string
	renameFile    func(string, string) error
}

func NewApplyPatchTool(workspaceRoot string) *ApplyPatchTool {
	return &ApplyPatchTool{WorkspaceRoot: workspaceRoot}
}
func (t *ApplyPatchTool) Name() string      { return "apply_patch" }
func (t *ApplyPatchTool) IsDangerous() bool { return true }
func (t *ApplyPatchTool) Definition() ToolDefinition {
	return ToolDefinition{Type: "function", Function: FunctionDef{Name: t.Name(), Description: "Apply a preflighted multi-file patch. Updates use exact old_text/new_text edits that must match once; create and delete operations are supported. Optional expected_hash is the SHA-256 of the current file.", Parameters: json.RawMessage(`{"type":"object","properties":{"files":{"type":"array","items":{"type":"object","properties":{"path":{"type":"string"},"operation":{"type":"string","enum":["create","update","delete"]},"content":{"type":"string"},"expected_hash":{"type":"string"},"edits":{"type":"array","items":{"type":"object","properties":{"old_text":{"type":"string"},"new_text":{"type":"string"}},"required":["old_text","new_text"]}}},"required":["path","operation"]}}},"required":["files"]}`)}}
}

type applyPatchArgs struct {
	Files []patchFile `json:"files"`
}
type patchFile struct {
	Path         string      `json:"path"`
	Operation    string      `json:"operation"`
	Content      *string     `json:"content"`
	ExpectedHash string      `json:"expected_hash"`
	Edits        []patchEdit `json:"edits"`
}
type patchEdit struct {
	OldText string `json:"old_text"`
	NewText string `json:"new_text"`
}
type preparedPatch struct {
	path, rel  string
	operation  string
	before     []byte
	beforeMode os.FileMode
	exists     bool
	after      []byte
	targetMode os.FileMode
}

// ExportPatchTargetPaths returns every path affected by apply_patch. The executor
// uses this before execution to capture all files in its workspace checkpoint.
func ExportPatchTargetPaths(raw json.RawMessage, workspaceRoots ...string) ([]string, error) {
	if len(raw) > maxPatchInputBytes {
		return nil, fmt.Errorf("apply_patch input exceeds %d bytes", maxPatchInputBytes)
	}
	var args applyPatchArgs
	if err := json.Unmarshal(raw, &args); err != nil {
		return nil, fmt.Errorf("invalid apply_patch arguments: %w", err)
	}
	if len(args.Files) == 0 {
		return nil, errors.New("apply_patch requires at least one file")
	}
	if len(args.Files) > maxPatchFiles {
		return nil, fmt.Errorf("apply_patch supports at most %d files per batch", maxPatchFiles)
	}
	paths := make([]string, 0, len(args.Files))
	seen := map[string]bool{}
	root := "."
	if len(workspaceRoots) > 0 && strings.TrimSpace(workspaceRoots[0]) != "" {
		root = workspaceRoots[0]
	}
	root, err := filepath.Abs(root)
	if err != nil {
		return nil, err
	}
	root, err = filepath.EvalSymlinks(root)
	if err != nil {
		return nil, err
	}
	for _, f := range args.Files {
		p := strings.TrimSpace(f.Path)
		if p == "" {
			return nil, errors.New("patch path is required")
		}
		candidate := p
		if !filepath.IsAbs(candidate) {
			candidate = filepath.Join(root, candidate)
		}
		candidate, err = filepath.Abs(filepath.Clean(candidate))
		if err != nil {
			return nil, err
		}
		rel, relErr := filepath.Rel(root, candidate)
		if relErr != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
			return nil, fmt.Errorf("patch path %q is outside workspace", p)
		}
		key := filepath.Clean(candidate)
		if seen[key] {
			return nil, fmt.Errorf("duplicate normalized patch path %q", p)
		}
		seen[key] = true
		paths = append(paths, rel)
	}
	return paths, nil
}

func (t *ApplyPatchTool) Execute(ctx context.Context, raw json.RawMessage) (string, error) {
	return t.ApplyContext(ctx, raw)
}

func (t *ApplyPatchTool) Apply(raw json.RawMessage) (string, error) {
	return t.ApplyContext(context.Background(), raw)
}

func (t *ApplyPatchTool) ApplyContext(ctx context.Context, raw json.RawMessage) (string, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return "", fmt.Errorf("apply_patch canceled before execution: %w", err)
	}
	if len(raw) > maxPatchInputBytes {
		return "", fmt.Errorf("apply_patch input exceeds %d bytes", maxPatchInputBytes)
	}
	var args applyPatchArgs
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", err
	}
	root, err := filepath.Abs(t.WorkspaceRoot)
	if err != nil {
		return "", err
	}
	root, err = filepath.EvalSymlinks(root)
	if err != nil {
		return "", fmt.Errorf("resolve workspace root: %w", err)
	}
	paths, err := ExportPatchTargetPaths(raw, root)
	if err != nil {
		return "", err
	}
	prepared := make([]preparedPatch, 0, len(args.Files))
	totalBytes := 0
	for i, f := range args.Files {
		if err := ctx.Err(); err != nil {
			return "", fmt.Errorf("apply_patch canceled during preflight: %w", err)
		}
		p, err := preparePatch(root, f)
		if err != nil {
			return "", fmt.Errorf("preflight %q: %w", paths[i], err)
		}
		totalBytes += len(p.before) + len(p.after)
		if totalBytes > maxPatchBatchBytes {
			return "", fmt.Errorf("apply_patch batch exceeds %d bytes of original and replacement content", maxPatchBatchBytes)
		}
		prepared = append(prepared, p)
	}
	return commitPatches(ctx, root, prepared, t.renameFile)
}

func preparePatch(root string, f patchFile) (preparedPatch, error) {
	if f.Operation != "create" && f.Operation != "update" && f.Operation != "delete" {
		return preparedPatch{}, fmt.Errorf("unsupported operation %q", f.Operation)
	}
	input := f.Path
	if !filepath.IsAbs(input) {
		input = filepath.Join(root, input)
	}
	path, err := filepath.Abs(filepath.Clean(input))
	if err != nil {
		return preparedPatch{}, err
	}
	rel, err := filepath.Rel(root, path)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) || filepath.IsAbs(rel) {
		return preparedPatch{}, errors.New("path is outside workspace")
	}
	if rel == "." {
		return preparedPatch{}, errors.New("workspace root is not a file target")
	}
	if err := rejectSymlinkComponents(root, path); err != nil {
		return preparedPatch{}, err
	}
	entry := preparedPatch{path: path, rel: rel, operation: f.Operation, targetMode: 0644}
	info, err := os.Lstat(path)
	if err == nil {
		if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
			return preparedPatch{}, errors.New("target must be a regular non-symlink file")
		}
		entry.exists = true
		entry.beforeMode = info.Mode().Perm()
		entry.targetMode = entry.beforeMode
		entry.before, err = readPatchFile(path, info)
		if err != nil {
			return preparedPatch{}, err
		}
	}
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return preparedPatch{}, err
	}
	if f.ExpectedHash != "" {
		if !entry.exists {
			return preparedPatch{}, errors.New("expected_hash supplied for a missing target")
		}
		if !strings.EqualFold(f.ExpectedHash, hashString(entry.before)) {
			return preparedPatch{}, errors.New("expected_hash does not match current file")
		}
	}
	switch f.Operation {
	case "create":
		if entry.exists {
			return preparedPatch{}, errors.New("create target already exists")
		}
		if f.Content == nil {
			return preparedPatch{}, errors.New("create content is required")
		}
		entry.after = []byte(*f.Content)
	case "update":
		if !entry.exists {
			return preparedPatch{}, errors.New("update target does not exist")
		}
		if len(f.Edits) == 0 {
			return preparedPatch{}, errors.New("update requires at least one edit")
		}
		content := string(entry.before)
		for n, e := range f.Edits {
			if e.OldText == "" {
				return preparedPatch{}, fmt.Errorf("edit %d old_text must not be empty", n)
			}
			count := strings.Count(content, e.OldText)
			if count != 1 {
				return preparedPatch{}, fmt.Errorf("edit %d context matched %d times; exactly one match is required", n, count)
			}
			content = strings.Replace(content, e.OldText, e.NewText, 1)
		}
		entry.after = []byte(content)
	case "delete":
		if !entry.exists {
			return preparedPatch{}, errors.New("delete target does not exist")
		}
	}
	if len(entry.after) > maxPatchFileBytes {
		return preparedPatch{}, fmt.Errorf("result exceeds %d bytes", maxPatchFileBytes)
	}
	return entry, nil
}

func rejectSymlinkComponents(root, path string) error {
	rootInfo, err := os.Lstat(root)
	if err != nil {
		return err
	}
	if rootInfo.Mode()&os.ModeSymlink != 0 {
		return errors.New("workspace root is a symlink")
	}
	rel, err := filepath.Rel(root, path)
	if err != nil {
		return err
	}
	cur := root
	parts := strings.Split(rel, string(filepath.Separator))
	for i, part := range parts {
		cur = filepath.Join(cur, part)
		info, statErr := os.Lstat(cur)
		if errors.Is(statErr, os.ErrNotExist) {
			continue
		}
		if statErr != nil {
			return statErr
		}
		if info.Mode()&os.ModeSymlink != 0 {
			return fmt.Errorf("path component %q is a symlink", cur)
		}
		if i < len(parts)-1 && !info.IsDir() {
			return fmt.Errorf("parent component %q is not a directory", cur)
		}
	}
	return nil
}

func readPatchFile(path string, info os.FileInfo) ([]byte, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	opened, err := f.Stat()
	if err != nil {
		return nil, err
	}
	if !os.SameFile(info, opened) {
		return nil, errors.New("target changed while being read")
	}
	data, err := io.ReadAll(io.LimitReader(f, maxPatchFileBytes+1))
	if err != nil {
		return nil, err
	}
	if len(data) > maxPatchFileBytes {
		return nil, fmt.Errorf("target exceeds %d bytes", maxPatchFileBytes)
	}
	return data, nil
}

func commitPatches(ctx context.Context, root string, files []preparedPatch, renameFile func(string, string) error) (string, error) {
	if renameFile == nil {
		renameFile = os.Rename
	}
	createdDirs := []string{}
	staged := make([]string, len(files))
	committed := []int{}
	cleanup := func() {
		for _, p := range staged {
			if p != "" {
				_ = os.Remove(p)
			}
		}
	}
	defer cleanup()
	for i, f := range files {
		if f.operation == "delete" {
			continue
		}
		if err := makePatchDirs(filepath.Dir(f.path), &createdDirs); err != nil {
			cleanup()
			removeCreatedDirs(createdDirs)
			return "", err
		}
		tmp, err := os.CreateTemp(filepath.Dir(f.path), ".gobot-patch-*")
		if err != nil {
			cleanup()
			removeCreatedDirs(createdDirs)
			return "", err
		}
		staged[i] = tmp.Name()
		if _, err = tmp.Write(f.after); err == nil {
			err = tmp.Chmod(f.targetMode)
		}
		closeErr := tmp.Close()
		if err == nil {
			err = closeErr
		}
		if err != nil {
			cleanup()
			removeCreatedDirs(createdDirs)
			return "", err
		}
	}
	if err := ctx.Err(); err != nil {
		cleanup()
		removeCreatedDirs(createdDirs)
		return "", fmt.Errorf("apply_patch canceled before commit: %w", err)
	}
	for _, f := range files {
		if err := validatePatchState(root, f); err != nil {
			cleanup()
			removeCreatedDirs(createdDirs)
			return "", fmt.Errorf("target changed before commit: %w", err)
		}
	}
	rollback := func(cause error) (string, error) {
		var rollbackErr error
		cleanup()
		for j := len(committed) - 1; j >= 0; j-- {
			f := files[committed[j]]
			if err := validateAppliedState(root, f); err != nil {
				rollbackErr = errors.Join(rollbackErr, fmt.Errorf("refusing rollback of %q: %w", f.rel, err))
				continue
			}
			if f.exists {
				rollbackErr = errors.Join(rollbackErr, atomicPatchWrite(f.path, f.before, f.beforeMode))
			} else {
				rollbackErr = errors.Join(rollbackErr, os.Remove(f.path))
			}
		}
		removeCreatedDirs(createdDirs)
		if rollbackErr != nil {
			return "", fmt.Errorf("patch commit failed: %v; rollback failed: %w", cause, rollbackErr)
		}
		return "", fmt.Errorf("patch commit failed and was rolled back: %w", cause)
	}
	for i, f := range files {
		if err := ctx.Err(); err != nil {
			return rollback(fmt.Errorf("apply_patch canceled during commit: %w", err))
		}
		if err := validatePatchState(root, f); err != nil {
			return rollback(fmt.Errorf("target changed during commit: %w", err))
		}
		if f.operation == "delete" {
			if err := os.Remove(f.path); err != nil {
				return rollback(err)
			}
			committed = append(committed, i)
			continue
		}
		if err := renameFile(staged[i], f.path); err != nil {
			return rollback(err)
		}
		staged[i] = ""
		committed = append(committed, i)
	}
	results := make([]string, 0, len(files))
	for _, f := range files {
		switch f.operation {
		case "delete":
			results = append(results, "deleted "+f.rel)
		case "create":
			results = append(results, fmt.Sprintf("created %s (%d bytes)", f.rel, len(f.after)))
		default:
			results = append(results, fmt.Sprintf("updated %s (%d bytes)", f.rel, len(f.after)))
		}
	}
	return strings.Join(results, "\n"), nil
}

func validatePatchState(root string, f preparedPatch) error {
	if err := rejectSymlinkComponents(root, f.path); err != nil {
		return err
	}
	info, err := os.Lstat(f.path)
	if errors.Is(err, os.ErrNotExist) {
		if f.exists {
			return errors.New("target was removed after preflight")
		}
		return nil
	}
	if err != nil {
		return err
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return errors.New("target is no longer a regular file")
	}
	if !f.exists {
		return errors.New("target was created after preflight")
	}
	if info.Mode().Perm() != f.beforeMode {
		return errors.New("target permissions changed after preflight")
	}
	data, err := readPatchFile(f.path, info)
	if err != nil {
		return err
	}
	if string(data) != string(f.before) {
		return errors.New("target content changed after preflight")
	}
	return nil
}

func validateAppliedState(root string, f preparedPatch) error {
	if err := rejectSymlinkComponents(root, f.path); err != nil {
		return err
	}
	info, err := os.Lstat(f.path)
	if f.operation == "delete" {
		if errors.Is(err, os.ErrNotExist) {
			return nil
		}
		if err != nil {
			return err
		}
		return errors.New("deleted target was recreated after commit")
	}
	if err != nil {
		return err
	}
	if info.Mode()&os.ModeSymlink != 0 || !info.Mode().IsRegular() {
		return errors.New("committed target is no longer a regular file")
	}
	if info.Mode().Perm() != f.targetMode {
		return errors.New("committed target permissions changed after commit")
	}
	data, err := readPatchFile(f.path, info)
	if err != nil {
		return err
	}
	if string(data) != string(f.after) {
		return errors.New("committed target content changed after commit")
	}
	return nil
}

func makePatchDirs(dir string, created *[]string) error {
	var missing []string
	for current := dir; ; current = filepath.Dir(current) {
		info, err := os.Stat(current)
		if err == nil {
			if !info.IsDir() {
				return fmt.Errorf("%q is not a directory", current)
			}
			break
		}
		if !errors.Is(err, os.ErrNotExist) {
			return err
		}
		missing = append(missing, current)
		parent := filepath.Dir(current)
		if parent == current {
			return err
		}
	}
	for i := len(missing) - 1; i >= 0; i-- {
		if err := os.Mkdir(missing[i], 0755); err != nil {
			if !errors.Is(err, os.ErrExist) {
				return err
			}
			info, statErr := os.Stat(missing[i])
			if statErr != nil {
				return statErr
			}
			if !info.IsDir() {
				return fmt.Errorf("%q is not a directory", missing[i])
			}
		} else {
			*created = append(*created, missing[i])
		}
	}
	return nil
}

func removeCreatedDirs(dirs []string) {
	for i := len(dirs) - 1; i >= 0; i-- {
		_ = os.Remove(dirs[i])
	}
}

func atomicPatchWrite(path string, data []byte, mode os.FileMode) error {
	tmp, err := os.CreateTemp(filepath.Dir(path), ".gobot-rollback-*")
	if err != nil {
		return err
	}
	name := tmp.Name()
	defer os.Remove(name)
	if _, err = tmp.Write(data); err == nil {
		err = tmp.Chmod(mode)
	}
	closeErr := tmp.Close()
	if err == nil {
		err = closeErr
	}
	if err != nil {
		return err
	}
	return os.Rename(name, path)
}

func hashString(data []byte) string { sum := sha256.Sum256(data); return hex.EncodeToString(sum[:]) }
