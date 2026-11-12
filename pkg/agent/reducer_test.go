package agent

import (
	"context"
	"strings"
	"testing"

	"gobot/pkg/config"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

type fakeReducerClient struct {
	content string
	tools   bool
	calls   int
}

func (c *fakeReducerClient) CallLLM(context.Context, types.ChatRequest) (*types.ChatResponse, error) {
	c.calls++
	msg := types.Message{Role: "assistant", Content: c.content}
	if c.tools {
		msg.ToolCalls = []types.ToolCall{{ID: "t1"}}
	}
	return &types.ChatResponse{Choices: []types.ChatChoice{{Message: msg}}}, nil
}

func TestVerifyQuotedLinesDropsFabricatedText(t *testing.T) {
	source := []byte("compiling\nsrc/app.go:12: error: undefined: foo\nFAIL: //pkg:target\n")
	model := "src/app.go:12: error: undefined: foo\nTOTALLY INVENTED LINE\nFAIL: //pkg:target"
	kept := verifyQuotedLines(model, source)
	if strings.Contains(strings.Join(kept, "\n"), "INVENTED") {
		t.Fatalf("fabricated line survived verification: %v", kept)
	}
	if len(kept) != 2 {
		t.Fatalf("kept=%v, want the two verbatim lines only", kept)
	}
}

func TestReducerKeepsOnlyVerifiedQuotes(t *testing.T) {
	session := t.TempDir()
	store, err := NewArtifactStore(session)
	if err != nil {
		t.Fatal(err)
	}
	log := "compiling many files\nsrc/app.go:12: error: undefined: foo\nFAIL: //pkg:target: exit 1\n"
	meta, err := store.Save("c1", "run_terminal_command", ToolStatusFailure, []byte(log))
	if err != nil {
		t.Fatal(err)
	}
	fake := &fakeReducerClient{content: "src/app.go:12: error: undefined: foo\nINVENTED: not in the log\nFAIL: //pkg:target: exit 1"}
	route := AuxRoute{Client: fake, ModelID: "micro-model", SeparateRoute: true, Slot: "reducer"}
	receipt, verified, ok := reduceWithRoute(context.Background(), route, &LoopContext{SessionDir: session}, store, meta.ID, meta.Handle)
	if !ok {
		t.Fatal("expected a reduced receipt when verbatim lines exist")
	}
	if strings.Contains(receipt, "INVENTED") {
		t.Fatalf("fabricated line leaked into the receipt: %s", receipt)
	}
	if len(verified) != 2 {
		t.Fatalf("verified=%v, want 2", verified)
	}
	for _, q := range verified {
		if !strings.Contains(log, q) {
			t.Fatalf("retained quote %q is not a substring of the artifact", q)
		}
	}
}

func TestReducerDegradesWhenNothingVerifies(t *testing.T) {
	session := t.TempDir()
	store, _ := NewArtifactStore(session)
	meta, _ := store.Save("c2", "run_terminal_command", ToolStatusFailure, []byte("real log content here\n"))
	fake := &fakeReducerClient{content: "pure fabrication\nnothing real"}
	route := AuxRoute{Client: fake, ModelID: "micro-model", SeparateRoute: true}
	if _, _, ok := reduceWithRoute(context.Background(), route, &LoopContext{SessionDir: session}, store, meta.ID, meta.Handle); ok {
		t.Fatal("nothing verified must degrade to the preview, not produce a receipt")
	}
}

func TestReducerMakesNoModelCallWithoutCheaperRoute(t *testing.T) {
	main := &fakeReducerClient{content: "unused"}
	lctx := &LoopContext{
		ModelsConfig: &config.ModelsConfig{}, // no reducer/micro block
		LLMClient:    main,
		ModelID:      strPtr("main-model"),
		SessionDir:   t.TempDir(),
	}
	store, _ := NewArtifactStore(lctx.SessionDir)
	meta, _ := store.Save("c3", "run_terminal_command", ToolStatusFailure, []byte("log\n"))
	if _, _, ok := reduceArchivedLog(context.Background(), lctx, store, meta.ID, meta.Handle); ok {
		t.Fatal("unconfigured reducer must keep the preview")
	}
	if main.calls != 0 {
		t.Fatalf("unconfigured reducer made %d model calls, want 0", main.calls)
	}
}

func strPtr(s string) *string { return &s }

func TestExecutorArchivesBuildTestLogAtFourKiB(t *testing.T) {
	reg := tools.NewRegistry()
	reg.Register(outcomeTestTool{name: "run_terminal_command", result: strings.Repeat("x", buildTestLogBytes+500)})
	guard := NewSecurityGuard()
	guard.SetMode(ModeAuto)
	guard.SetApprovalCallback(func(ApprovalRequest) ApprovalDecision { return ApprovalAllowOnce })
	out := ExecuteToolCallWithOutcome(context.Background(), &LoopContext{Registry: reg, Security: guard, SessionDir: t.TempDir(), ModelsConfig: &config.ModelsConfig{}}, types.ToolCall{ID: "b1", Function: types.ToolCallFunction{Name: "run_terminal_command", Arguments: `{"command":"go test"}`}})
	if !out.Truncated || out.Artifact == nil {
		t.Fatalf("a build/test log under 6000 should still archive at the 4 KiB threshold: %+v", out)
	}
	if strings.Contains(out.Text, "Reduced build/test log") {
		t.Fatal("must not fabricate a reduced receipt without a cheaper reducer route")
	}
}
