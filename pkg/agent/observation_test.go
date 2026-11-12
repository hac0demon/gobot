package agent

import (
	"context"
	"strings"
	"testing"

	"gobot/pkg/tools"
	"gobot/pkg/types"
)

func TestArtifactHandleIsShortStableAndResolves(t *testing.T) {
	store, err := NewArtifactStore(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	meta, err := store.Save("call-9", "search_grep", ToolStatusSuccess, []byte("hello world"))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.HasPrefix(meta.Handle, "H-") {
		t.Fatalf("handle %q is not short-prefixed", meta.Handle)
	}
	if len(meta.Handle) > 24 {
		t.Fatalf("handle %q is too long", meta.Handle)
	}
	if meta.Handle != meta.ID {
		t.Fatalf("handle %q != id %q", meta.Handle, meta.ID)
	}
	if meta.CallID != "call-9" {
		t.Fatalf("call id %q, want call-9", meta.CallID)
	}
	file, info, err := store.Open(meta.Handle)
	if err != nil {
		t.Fatalf("handle did not resolve: %v", err)
	}
	defer file.Close()
	if info.Size() != meta.SizeBytes {
		t.Fatalf("size %d != metadata %d", info.Size(), meta.SizeBytes)
	}
}

func TestBoundedUTF8PreviewKeepsBuildLogTail(t *testing.T) {
	head := "compiling many files\n"
	middle := strings.Repeat("noise line\n", 1000)
	tail := "FAILED: some/target: error exit status 2\n"
	preview := boundedUTF8Preview(head+middle+tail, maxToolOutputBytes)
	if !strings.Contains(preview, tail) {
		t.Fatal("build-log tail was dropped from the preview")
	}
	if !strings.Contains(preview, head) {
		t.Fatal("build-log head was dropped from the preview")
	}
	if !strings.Contains(preview, "bytes total") {
		t.Fatalf("byte-count marker missing: %q", preview)
	}
}

func TestSmallNonBulkyOutputIsNotTruncated(t *testing.T) {
	reg := tools.NewRegistry()
	reg.Register(outcomeTestTool{name: "read_local_file", result: strings.Repeat("y", maxToolOutputBytes+500)})
	out := ExecuteToolCallWithOutcome(context.Background(), &LoopContext{Registry: reg, Security: &SecurityGuard{mode: ModeAuto}, SessionDir: t.TempDir()}, types.ToolCall{ID: "w", Function: types.ToolCallFunction{Name: "read_local_file"}})
	if out.Truncated || out.Artifact != nil {
		t.Fatalf("non-bulky output was truncated: %+v", out)
	}
	if len(out.Text) != maxToolOutputBytes+500 {
		t.Fatalf("text length %d, want %d", len(out.Text), maxToolOutputBytes+500)
	}
}

func TestObservationGraceDeliversFullThenPreview(t *testing.T) {
	session := t.TempDir()
	store, err := NewArtifactStore(session)
	if err != nil {
		t.Fatal(err)
	}
	full := "BUILD START\n" + strings.Repeat("work\n", 2000) + "BUILD FAILED: error exit status 2\n"
	meta, err := store.Save("call-1", "shell_exec", ToolStatusSuccess, []byte(full))
	if err != nil {
		t.Fatal(err)
	}
	obs := NewObservationState(session)
	obs.Register("call-1", meta.Handle, meta.ID, int64(len(full)))

	preview := "[bounded preview]"
	canonical := []types.Message{{Role: "tool", Name: "shell_exec", ToolCallID: "call-1", Content: preview}}

	if out := obs.Apply(canonical); out[0].Content != full {
		t.Fatalf("request 1 should deliver full output")
	}
	if out := obs.Apply(canonical); out[0].Content != full {
		t.Fatalf("request 2 should deliver full output")
	}
	if out := obs.Apply(canonical); out[0].Content != preview {
		t.Fatalf("request 3 should fall back to the preview")
	}
	if canonical[0].Content != preview {
		t.Fatal("canonical history was mutated by the grace pass")
	}
}

func TestObservationSkipsGraceForOversizedArtifact(t *testing.T) {
	session := t.TempDir()
	obs := NewObservationState(session)
	obs.Register("call-2", "H-abcdef0123456789", "H-abcdef0123456789", observationFullInjectCeiling+1)
	canonical := []types.Message{{Role: "tool", Name: "shell_exec", ToolCallID: "call-2", Content: "[bounded preview]"}}
	if out := obs.Apply(canonical); out[0].Content != "[bounded preview]" {
		t.Fatal("oversized artifact should skip the full-output grace")
	}
	if out := obs.Apply(canonical); out[0].Content != "[bounded preview]" {
		t.Fatal("oversized artifact should keep the preview")
	}
}
