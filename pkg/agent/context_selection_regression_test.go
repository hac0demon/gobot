package agent

import (
	"context"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"gobot/pkg/types"
)

func TestContextSelectionRejectsInvalidTextOversizeAndCanceledReads(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "invalid.go"), []byte{0xff, 0xfe}, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := SelectFileContext(context.Background(), root, "@invalid.go", nil, -1); err == nil {
		t.Fatal("invalid UTF-8 was accepted")
	}
	f, err := os.Create(filepath.Join(root, "large.go"))
	if err != nil {
		t.Fatal(err)
	}
	if err = f.Truncate(maxContextFileBytes + 1); err != nil {
		f.Close()
		t.Fatal(err)
	}
	f.Close()
	if _, err := SelectFileContext(context.Background(), root, "@large.go:L1-L2", nil, -1); err == nil {
		t.Fatal("oversized ranged scan was accepted")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := SelectFileContext(ctx, root, "@invalid.go", nil, -1); err != context.Canceled {
		t.Fatalf("cancellation lost: %v", err)
	}
}

func TestContextPinsDoNotChangeAfterFailedPersistence(t *testing.T) {
	parent := t.TempDir()
	blocked := filepath.Join(parent, "not-a-directory")
	if err := os.WriteFile(blocked, []byte("keep"), 0600); err != nil {
		t.Fatal(err)
	}
	initial := []PinnedContextRange{{Path: "existing.go"}}
	state := &SessionContextState{SessionDir: filepath.Join(blocked, "session"), pins: append([]PinnedContextRange(nil), initial...)}
	if err := state.Pin(ContextReference{Path: "new.go"}); err == nil {
		t.Fatal("expected failed save")
	}
	if !reflect.DeepEqual(state.Pins(), initial) {
		t.Fatal("failed pin changed in-memory state")
	}
	if err := state.Unpin(initial[0]); err == nil {
		t.Fatal("expected failed removal save")
	}
	if !reflect.DeepEqual(state.Pins(), initial) {
		t.Fatal("failed unpin changed in-memory state")
	}
}

func TestContextAttachmentBudgetPreservesInstructionsAndOutput(t *testing.T) {
	root := t.TempDir()
	if err := os.WriteFile(filepath.Join(root, "a.go"), []byte("package a\n"), 0600); err != nil {
		t.Fatal(err)
	}
	input := "inspect @a.go"
	messages := []types.Message{{Role: "system", Content: strings.Repeat("x", 2000)}, {Role: "user", Content: input}}
	state, err := NewSessionContextState(root, t.TempDir(), 10000)
	if err != nil {
		t.Fatal(err)
	}
	lctx := &LoopContext{Messages: &messages, MaxContextLength: 128, ContextState: state}
	before := append([]types.Message(nil), messages...)
	if _, _, err := EnrichPromptWithFileContextChecked(context.Background(), lctx, input); err == nil {
		t.Fatal("explicit attachment exceeded remaining context budget")
	}
	if !reflect.DeepEqual(messages, before) {
		t.Fatal("failed selection changed canonical history")
	}
}

func TestContextAttachmentBudgetIncludesFusionOverlayWithAndWithoutHistory(t *testing.T) {
	const window = 8192
	input := "inspect @a.go"
	for _, test := range []struct {
		name     string
		messages []types.Message
		set      bool
	}{
		{name: "nil history"},
		{name: "empty history", messages: []types.Message{}, set: true},
		{name: "existing history", messages: []types.Message{{Role: "system", Content: "Base instructions."}, {Role: "user", Content: input}}, set: true},
	} {
		t.Run(test.name, func(t *testing.T) {
			var messages *[]types.Message
			if test.set {
				messages = &test.messages
			}
			before := append([]types.Message{}, test.messages...)
			lctx := &LoopContext{Messages: messages, MaxContextLength: window, Role: RoleOrchestrator, Fusion: &FusionRuntime{}}
			got, err := contextAttachmentBudget(lctx, input)
			if err != nil {
				t.Fatal(err)
			}
			baseMessages := test.messages
			if !test.set {
				baseMessages = nil
			}
			requestMessages := requestMessagesForLoop(baseMessages, lctx)
			baseTokens := EstimateMessageTokens(requestMessages, nil)
			found := false
			for i := len(requestMessages) - 1; i >= 0; i-- {
				if requestMessages[i].Role == "user" {
					found = requestMessages[i].Content == input
					break
				}
			}
			if !found {
				baseTokens += EstimateMessageTokens([]types.Message{{Role: "user", Content: input}}, nil)
			}
			reserve := min(4096, window/3)
			want := max(0, window-baseTokens-reserve)
			if got != want {
				t.Fatalf("attachment budget=%d, want %d including guidance", got, want)
			}
			if countFusionGuidance(requestMessages) != 1 {
				t.Fatal("active Fusion request budget omitted its guidance")
			}
			if test.set && !reflect.DeepEqual(test.messages, before) {
				t.Fatal("budget estimate changed canonical history")
			}
		})
	}
}
