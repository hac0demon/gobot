package context

import (
	"context"
	"errors"
	"strings"
	"testing"
	"unicode/utf8"

	"gobot/pkg/prompts"
	"gobot/pkg/types"
)

type summaryClient struct {
	response *types.ChatResponse
	err      error
	request  types.ChatRequest
	calls    int
}

func (c *summaryClient) CallLLM(_ context.Context, req types.ChatRequest) (*types.ChatResponse, error) {
	c.calls++
	c.request = req
	return c.response, c.err
}

func testSummarizer(t *testing.T) *Summarizer {
	t.Helper()
	manager := prompts.NewManager(t.TempDir())
	if err := manager.EnsureDefaults(); err != nil {
		t.Fatal(err)
	}
	return NewSummarizer(manager)
}

func TestSelectHistoryForSummaryKeepsToolBatchesPairedAndBounded(t *testing.T) {
	calls := []types.ToolCall{
		{ID: "call-a", Type: "function", Function: types.ToolCallFunction{Name: "read", Arguments: `{"path":"a.go"}`}},
		{ID: "call-b", Type: "function", Function: types.ToolCallFunction{Name: "read", Arguments: `{"path":"b.go"}`}},
	}
	messages := []types.Message{
		{Role: "system", Content: "system rules"},
		{Role: "user", Content: "Earlier request"},
		{Role: "assistant", Content: "", ToolCalls: calls},
		{Role: "tool", ToolCallID: "call-a", Name: "read", Content: strings.Repeat("a", 1000)},
		{Role: "tool", ToolCallID: "call-b", Name: "read", Content: strings.Repeat("b", 1000)},
		{Role: "user", Content: "Latest goal: preserve this exact request."},
		{Role: "assistant", Content: "done"},
	}
	selected, err := selectHistoryForSummary(messages, 1600)
	if err != nil {
		t.Fatal(err)
	}
	if got := selected[len(selected)-2].Content; got == "" {
		t.Fatal("expected recent user goal to remain in summarization input")
	}
	if !strings.Contains(strings.Join(messageContents(selected), "\n"), "Latest goal: preserve this exact request.") {
		t.Fatal("latest user goal was dropped")
	}
	assertNoOrphanToolCalls(t, selected)
	if got := types.EstimateMessageTokens(selected, nil); got > 1600 {
		t.Fatalf("selected summarization history exceeds budget: %d", got)
	}
}

func TestHistorySelectionDropsUnpairedToolReferences(t *testing.T) {
	messages := []types.Message{
		{Role: "system", Content: "system"},
		{Role: "user", Content: "goal"},
		{Role: "assistant", ToolCalls: []types.ToolCall{{ID: "missing-result", Type: "function", Function: types.ToolCallFunction{Name: "read"}}}},
		{Role: "tool", ToolCallID: "no-matching-call", Content: "orphan"},
		{Role: "user", Content: "latest goal"},
	}
	selected, err := selectHistoryForSummary(messages, 500)
	if err != nil {
		t.Fatal(err)
	}
	assertNoOrphanToolCalls(t, selected)
	for _, message := range selected {
		if message.Role == "tool" || len(message.ToolCalls) > 0 {
			t.Fatalf("unpaired tool reference survived selection: %+v", message)
		}
	}
}

func TestCompactOversizedGroupPreservesWithinBudgetReasoningAndUnicodeExcerpts(t *testing.T) {
	group := []types.Message{
		{Role: "user", Content: "continue"},
		{Role: "assistant", ReasoningContent: "separate Mellum reasoning", Content: "visible response"},
	}
	got, err := compactOversizedGroup(group, types.EstimateMessageTokens(group, nil)+1)
	if err != nil {
		t.Fatal(err)
	}
	if got[1].ReasoningContent != group[1].ReasoningContent || got[1].Content != group[1].Content {
		t.Fatal("a group that fits was modified during compaction")
	}
	excerpt := transcriptExcerpt(strings.Repeat("界😀", 200), 90)
	if !utf8.ValidString(excerpt) {
		t.Fatalf("excerpt split a UTF-8 sequence: %q", excerpt)
	}
	for size := 1; size <= len("\n[transcript excerpt; middle omitted from summary input]")+2; size++ {
		tiny := transcriptExcerpt(strings.Repeat("界😀", 5), size)
		if !utf8.ValidString(tiny) || len(tiny) > size {
			t.Fatalf("tiny excerpt at %d bytes is invalid or oversized: %q", size, tiny)
		}
	}
}

func TestGenerateProtocolUsesBoundedInputAndPreservesLatestGoal(t *testing.T) {
	client := &summaryClient{response: &types.ChatResponse{Choices: []types.ChatChoice{{Message: types.Message{Role: "assistant", Content: "summary text"}}}}}
	summarizer := testSummarizer(t)
	messages := []types.Message{
		{Role: "system", Content: "system"},
		{Role: "user", Content: "old request"},
		{Role: "assistant", ToolCalls: []types.ToolCall{{ID: "x", Type: "function", Function: types.ToolCallFunction{Name: "read", Arguments: `{"p":"x"}`}}}},
		{Role: "tool", ToolCallID: "x", Content: strings.Repeat("large result ", 9000)},
		{Role: "user", Content: "Keep the latest goal intact."},
	}
	compacted, err := summarizer.GenerateProtocol(context.Background(), client, "model", 8192, messages, nil, 2048)
	if err != nil {
		t.Fatal(err)
	}
	if client.calls != 1 {
		t.Fatalf("summary client called %d times", client.calls)
	}
	if used := types.EstimateMessageTokens(client.request.Messages, client.request.Tools); used+client.request.MaxTokens > 8192 {
		t.Fatalf("summary request exceeds context: prompt=%d output=%d", used, client.request.MaxTokens)
	}
	foundToolExcerpt := false
	for _, message := range client.request.Messages {
		if message.Role == "tool" && strings.Contains(message.Content, "transcript excerpt") {
			foundToolExcerpt = true
		}
	}
	if !foundToolExcerpt {
		t.Fatal("oversized tool evidence was omitted without a bounded excerpt")
	}
	if !strings.Contains(strings.Join(messageContents(compacted), "\n"), "Keep the latest goal intact.") {
		t.Fatal("compacted history lost the latest user goal")
	}
	assertNoOrphanToolCalls(t, compacted)
	if used := types.EstimateMessageTokens(compacted, nil); used+2048 > 8192 {
		t.Fatalf("compacted history leaves no room for a normal response: %d", used)
	}
}

func TestGenerateProtocolPropagatesSessionAndQwenDefaults(t *testing.T) {
	client := &summaryClient{response: &types.ChatResponse{Choices: []types.ChatChoice{{Message: types.Message{Role: "assistant", Content: "summary"}}}}}
	summarizer := testSummarizer(t)
	messages := []types.Message{{Role: "user", Content: "latest goal"}}
	_, err := summarizer.GenerateProtocol(context.Background(), client, "Qwen3.8", 8192, messages, nil, 1024, types.RequestIdentity{SessionID: "session-summary", UserID: "user-summary"})
	if err != nil {
		t.Fatal(err)
	}
	request := client.request
	if request.SessionID != "session-summary" || request.UserID != "user-summary" || request.RequestID == "" {
		t.Fatalf("summary request identity missing: %+v", request)
	}
	if request.Temperature != 1 || request.TopP == nil || *request.TopP != 0.95 || request.TopK == nil || *request.TopK != 20 || request.ReasoningEffort != "xhigh" {
		t.Fatalf("summary request profile defaults missing: %+v", request)
	}
	if request.ChatTemplateKwargs["enable_thinking"] != true || request.ChatTemplateKwargs["preserve_thinking"] != true || request.ChatTemplateKwargs["reasoning_effort"] != "xhigh" {
		t.Fatalf("summary template kwargs missing: %#v", request.ChatTemplateKwargs)
	}
}

func TestGenerateProtocolShrinksReserveForSmallWindowAndPreservesSystemVerbatim(t *testing.T) {
	client := &summaryClient{response: &types.ChatResponse{Choices: []types.ChatChoice{{Message: types.Message{Role: "assistant", Content: "summary"}}}}}
	system := "System instructions must remain byte-for-byte intact. " + strings.Repeat("rule ", 30)
	messages := []types.Message{
		{Role: "system", Content: system},
		{Role: "user", Content: "latest goal stays complete"},
	}
	compacted, err := testSummarizer(t).GenerateProtocol(context.Background(), client, "model", 4096, messages, map[string]any{"tools": strings.Repeat("schema ", 40)}, 1000)
	if err != nil {
		t.Fatal(err)
	}
	if compacted[0].Content != system {
		t.Fatal("system instructions were changed during compaction")
	}
	if !strings.Contains(compacted[len(compacted)-1].Content, "latest goal stays complete") {
		t.Fatal("latest user goal was changed during compaction")
	}
	if used := types.EstimateMessageTokens(compacted, map[string]any{"tools": strings.Repeat("schema ", 40)}) + 1000; used > 4096 {
		t.Fatalf("compacted history exceeds bounded small window: %d", used)
	}
}

func TestGenerateProtocolRejectsTruncatedOrToolCallingSummary(t *testing.T) {
	for _, choice := range []types.ChatChoice{
		{Message: types.Message{Content: "partial summary"}, FinishReason: "length"},
		{Message: types.Message{ToolCalls: []types.ToolCall{{ID: "unexpected", Type: "function", Function: types.ToolCallFunction{Name: "run"}}}}},
	} {
		client := &summaryClient{response: &types.ChatResponse{Choices: []types.ChatChoice{choice}}}
		if _, err := testSummarizer(t).GenerateProtocol(context.Background(), client, "model", 8192, []types.Message{{Role: "user", Content: "goal"}}, nil, 2048); err == nil {
			t.Fatal("expected incomplete or tool-call summary to be rejected")
		}
	}
}

func TestGenerateProtocolReturnsErrorsInsteadOfTruncatingInstructionsOrIgnoringHugeTools(t *testing.T) {
	client := &summaryClient{response: &types.ChatResponse{Choices: []types.ChatChoice{{Message: types.Message{Content: "summary"}}}}}
	hugeSystem := types.Message{Role: "system", Content: strings.Repeat("mandatory instruction ", 4000)}
	if _, err := testSummarizer(t).GenerateProtocol(context.Background(), client, "model", 4096, []types.Message{hugeSystem, {Role: "user", Content: "goal"}}, nil, 1000); err == nil {
		t.Fatal("oversized system instructions should produce a clear error")
	}
	client.calls = 0
	if _, err := testSummarizer(t).GenerateProtocol(context.Background(), client, "model", 8192, []types.Message{{Role: "user", Content: "goal"}}, map[string]any{"schema": strings.Repeat("schema ", 10000)}, 2000); err == nil {
		t.Fatal("oversized tool schemas should be included in final budget validation")
	}
}

func TestGenerateProtocolCancellationAndErrorsDoNotProduceCompaction(t *testing.T) {
	messages := []types.Message{{Role: "system", Content: "s"}, {Role: "user", Content: "goal"}}
	canceled, cancel := context.WithCancel(context.Background())
	cancel()
	client := &summaryClient{response: &types.ChatResponse{Choices: []types.ChatChoice{{Message: types.Message{Content: "unused"}}}}}
	if _, err := testSummarizer(t).GenerateProtocol(canceled, client, "model", 8192, messages, nil, 2048); !errors.Is(err, context.Canceled) {
		t.Fatalf("expected cancellation error, got %v", err)
	}
	if client.calls != 0 {
		t.Fatal("summarizer called the model after cancellation")
	}
	client.err = errors.New("summary service failed")
	if _, err := testSummarizer(t).GenerateProtocol(context.Background(), client, "model", 8192, messages, nil, 2048); err == nil {
		t.Fatal("expected model error")
	}
}

func assertNoOrphanToolCalls(t *testing.T, messages []types.Message) {
	t.Helper()
	responded := make(map[string]int)
	for _, message := range messages {
		if message.Role == "tool" {
			responded[message.ToolCallID]++
		}
	}
	for _, message := range messages {
		if message.Role != "assistant" {
			continue
		}
		for _, call := range message.ToolCalls {
			if responded[call.ID] != 1 {
				t.Errorf("tool call %q has %d matching responses", call.ID, responded[call.ID])
			}
		}
	}
	for id := range responded {
		found := false
		for _, message := range messages {
			for _, call := range message.ToolCalls {
				if call.ID == id {
					found = true
				}
			}
		}
		if !found {
			t.Errorf("tool result %q has no matching call", id)
		}
	}
}

func messageContents(messages []types.Message) []string {
	contents := make([]string, 0, len(messages))
	for _, message := range messages {
		contents = append(contents, message.Content)
	}
	return contents
}
