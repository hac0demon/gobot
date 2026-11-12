package agent

import (
	"context"
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"unicode/utf8"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func TestArtifactStoreConcurrentWritesAreUniqueAndImmutable(t *testing.T) {
	store, err := NewArtifactStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	const n = 32
	metas := make(chan ArtifactMetadata, n)
	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			payload := []byte(strings.Repeat(string(rune('a'+i)), 100))
			meta, err := store.Save("shared/../call", "term\ninal", ToolStatusSuccess, payload)
			if err != nil {
				t.Errorf("Save: %v", err)
				return
			}
			metas <- meta
		}(i)
	}
	wg.Wait()
	close(metas)
	seen := map[string]bool{}
	for meta := range metas {
		if seen[meta.ID] {
			t.Fatalf("duplicate artifact id %q", meta.ID)
		}
		seen[meta.ID] = true
		f, info, err := store.Open(meta.ID)
		if err != nil {
			t.Fatal(err)
		}
		if info.Size() != meta.SizeBytes || info.Size() == 0 {
			t.Fatalf("size=%d metadata=%d", info.Size(), meta.SizeBytes)
		}
		f.Close()
	}
	if len(seen) != n {
		t.Fatalf("saved %d artifacts, want %d", len(seen), n)
	}
}

func TestBoundedUTF8PreviewHandlesGiantLine(t *testing.T) {
	input := strings.Repeat("🙂", 20000)
	preview := boundedUTF8Preview(input, maxToolOutputBytes)
	if len(preview) > maxToolOutputBytes {
		t.Fatalf("preview is %d bytes", len(preview))
	}
	if !utf8.ValidString(preview) {
		t.Fatal("preview is not valid UTF-8")
	}
	if !strings.HasPrefix(preview, "🙂") || !strings.HasSuffix(preview, "🙂") {
		t.Fatal("preview did not retain both ends")
	}
}

type outcomeTestTool struct {
	name      string
	result    string
	err       error
	dangerous bool
}

func (t outcomeTestTool) Name() string {
	if t.name != "" {
		return t.name
	}
	return "fixture"
}
func (t outcomeTestTool) Definition() tools.ToolDefinition {
	return tools.ToolDefinition{Function: tools.FunctionDef{Name: t.Name()}}
}
func (t outcomeTestTool) Execute(context.Context, json.RawMessage) (string, error) {
	return t.result, t.err
}
func (t outcomeTestTool) IsDangerous() bool { return t.dangerous }

func TestExecuteToolCallWithOutcomeStoresLargeSuccessAndFailedOutput(t *testing.T) {
	for _, tc := range []struct {
		name string
		tool outcomeTestTool
		want ToolStatus
	}{
		{"success", outcomeTestTool{name: "search_grep", result: strings.Repeat("x", maxToolOutputBytes+1000)}, ToolStatusSuccess},
		{"failure", outcomeTestTool{name: "search_grep", result: strings.Repeat("λ", maxToolOutputBytes), err: errors.New("command exited 7")}, ToolStatusFailure},
	} {
		t.Run(tc.name, func(t *testing.T) {
			reg := tools.NewRegistry()
			reg.Register(tc.tool)
			session := t.TempDir()
			lctx := &LoopContext{Registry: reg, Security: &SecurityGuard{mode: ModeAuto}, SessionDir: session}
			out := ExecuteToolCallWithOutcome(context.Background(), lctx, types.ToolCall{ID: "../../same", Function: types.ToolCallFunction{Name: "search_grep"}})
			if out.Status != tc.want || !out.Truncated || out.Artifact == nil {
				t.Fatalf("unexpected outcome: %+v", out)
			}
			if len(out.Text) > maxToolOutputBytes {
				t.Fatalf("preview too large: %d", len(out.Text))
			}
			stored, err := os.ReadFile(filepath.Join(session, filepath.FromSlash(out.Artifact.Path)))
			if err != nil {
				t.Fatal(err)
			}
			if !strings.Contains(string(stored), tc.tool.result[:100]) {
				t.Fatal("stored output is missing tool output")
			}
			if tc.tool.err != nil && !strings.Contains(string(stored), tc.tool.err.Error()) {
				t.Fatal("stored failure output lost error")
			}
		})
	}
}

func TestExecutorDoesNotClaimArtifactAfterPersistenceFailure(t *testing.T) {
	parent := t.TempDir()
	blocker := filepath.Join(parent, "file")
	if err := os.WriteFile(blocker, []byte("x"), 0600); err != nil {
		t.Fatal(err)
	}
	reg := tools.NewRegistry()
	reg.Register(outcomeTestTool{name: "search_grep", result: strings.Repeat("z", maxToolOutputBytes+100)})
	out := ExecuteToolCallWithOutcome(context.Background(), &LoopContext{Registry: reg, Security: &SecurityGuard{mode: ModeAuto}, SessionDir: blocker}, types.ToolCall{ID: "x", Function: types.ToolCallFunction{Name: "search_grep"}})
	if out.Artifact != nil {
		t.Fatalf("unexpected artifact reference after storage failure: %+v", out.Artifact)
	}
	if !strings.Contains(out.Text, "Artifact storage failed") {
		t.Fatalf("missing storage failure notice: %q", out.Text)
	}
	if len(out.Text) > maxToolOutputBytes {
		t.Fatalf("preview too large: %d", len(out.Text))
	}
}

func TestExecuteToolCallWithOutcomeClassifiesDeniedAndCanceled(t *testing.T) {
	call := types.ToolCall{ID: "x", Function: types.ToolCallFunction{Name: "fixture"}}
	deniedRegistry := tools.NewRegistry()
	deniedRegistry.Register(outcomeTestTool{dangerous: true})
	denied := ExecuteToolCallWithOutcome(context.Background(), &LoopContext{Registry: deniedRegistry, Security: &SecurityGuard{mode: ModePlan}}, call)
	if denied.Status != ToolStatusPermissionDenied {
		t.Fatalf("status=%s, want permission_denied", denied.Status)
	}

	canceledRegistry := tools.NewRegistry()
	canceledRegistry.Register(outcomeTestTool{err: context.Canceled})
	canceled := ExecuteToolCallWithOutcome(context.Background(), &LoopContext{Registry: canceledRegistry, Security: &SecurityGuard{mode: ModeAuto}}, call)
	if canceled.Status != ToolStatusCanceled {
		t.Fatalf("status=%s, want canceled", canceled.Status)
	}
}

func TestRegisterSessionArtifactToolsIsScopedAndIdempotent(t *testing.T) {
	reg := tools.NewRegistry()
	lctx := &LoopContext{Registry: reg, SessionDir: filepath.Join("sessions", "session-a")}
	registerSessionArtifactTools(lctx)
	registerSessionArtifactTools(lctx)
	defs := reg.GetDefinitions()
	names := make(map[string]bool)
	for _, def := range defs {
		names[def.Function.Name] = true
	}
	for _, name := range []string{"read_tool_artifact", "search_tool_artifact", "ask_user", "report_task_status", "discover_tools"} {
		if !names[name] {
			t.Fatalf("tool %q was not registered: %+v", name, defs)
		}
	}
	if len(defs) != len(names) {
		t.Fatalf("duplicate session tools registered: %+v", defs)
	}
	for _, def := range defs {
		if def.Function.Name == "read_tool_artifact" && !strings.Contains(def.Function.Description, "saved tool output") {
			t.Fatalf("read tool description changed: %s", def.Function.Description)
		}
	}
}

func TestArtifactStoreRejectsTraversalAndSymlinks(t *testing.T) {
	base := t.TempDir()
	store, err := NewArtifactStore(base)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := store.Open("../secret"); err == nil {
		t.Fatal("accepted traversal")
	}
	outside := filepath.Join(t.TempDir(), "outside.txt")
	if err := os.WriteFile(outside, []byte("secret"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := os.Symlink(outside, filepath.Join(base, "artifacts", "link.txt")); err != nil {
		t.Fatal(err)
	}
	if _, _, err := store.Open("link"); err == nil {
		t.Fatal("accepted symlink artifact")
	}
}
