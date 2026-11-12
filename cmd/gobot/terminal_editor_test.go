package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"

	"gobot/pkg/agent"
	"gobot/pkg/types"
	"golang.org/x/sys/unix"
)

func TestTerminalEditorPTYHelper(t *testing.T) {
	if os.Getenv("GOBOT_TERMINAL_TEST_HELPER") != "1" {
		return
	}
	initial := os.Getenv("GOBOT_TERMINAL_TEST_INITIAL")
	activeTerminalHistory = newTerminalHistory("", true)
	var seeded []string
	if raw := os.Getenv("GOBOT_TERMINAL_TEST_HISTORY"); raw != "" {
		_ = json.Unmarshal([]byte(raw), &seeded)
		activeTerminalHistory.entries = seeded
	}
	security := agent.NewSecurityGuard()
	if active := os.Getenv("GOBOT_TERMINAL_TEST_ACTIVE"); active != "" {
		initialState, initialStateErr := getTerminalTermios(int(os.Stdin.Fd()))
		messages := []types.Message{{Role: "system", Content: "instructions"}}
		controller := newTurnController(nil, os.Stdout)
		loopCtx := &agent.LoopContext{Messages: &messages, MaxContextLength: 8192, Security: security}
		loopCtx.AtSafePoint = controller.AtSafePoint
		var loopErr error
		var pending []string
		var questionRuns int
		if active == "question" {
			loopErr, pending = runInteractiveTask(ptyQuestionLoop{runs: &questionRuns}, loopCtx, bufio.NewReader(os.Stdin), security, controller)
		} else {
			loopErr, pending = runInteractiveLoop(ptyActiveLoop{mode: active}, loopCtx, bufio.NewReader(os.Stdin), security, controller)
		}
		marker := struct {
			Result           string          `json:"result"`
			Error            string          `json:"error,omitempty"`
			Pending          []string        `json:"pending,omitempty"`
			Messages         []types.Message `json:"messages,omitempty"`
			QuestionRuns     int             `json:"question_runs,omitempty"`
			TerminalRestored bool            `json:"terminal_restored"`
		}{Result: controller.TakeDraft(), Pending: pending, Messages: messages, QuestionRuns: questionRuns}
		if initialStateErr == nil {
			finalState, finalStateErr := getTerminalTermios(int(os.Stdin.Fd()))
			if finalStateErr == nil {
				initialState.Lflag &^= unix.PENDIN
				finalState.Lflag &^= unix.PENDIN
				marker.TerminalRestored = reflect.DeepEqual(initialState, finalState)
			}
		}
		if loopErr != nil {
			marker.Error = loopErr.Error()
		}
		_ = json.NewEncoder(os.Stdout).Encode(marker)
		os.Exit(0)
	}
	result, err := readInputWithInitial(bufio.NewReader(os.Stdin), security, initial)
	marker := struct {
		Result string `json:"result"`
		Error  string `json:"error,omitempty"`
		Mode   int    `json:"mode"`
		Emoji  string `json:"emoji"`
	}{Result: result, Mode: int(security.GetMode()), Emoji: security.GetMode().Emoji()}
	if err != nil {
		marker.Error = err.Error()
	}
	_ = json.NewEncoder(os.Stdout).Encode(marker)
	os.Exit(0)
}

type ptyActiveLoop struct{ mode string }

type ptyQuestionLoop struct{ runs *int }

func (l ptyQuestionLoop) Run(ctx context.Context, loopCtx *agent.LoopContext) error {
	*l.runs++
	if *l.runs == 1 {
		timer := time.NewTimer(700 * time.Millisecond)
		defer timer.Stop()
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-timer.C:
		}
		return &agent.LoopOutcomeError{
			State: agent.TaskNeedsInput,
			Question: &agent.QuestionRequest{
				ID:      "pty-question",
				Prompt:  "PTY question: choose a target",
				Options: []string{"first", "second"},
			},
		}
	}
	if *l.runs != 2 {
		return fmt.Errorf("question loop ran %d times, want exactly two", *l.runs)
	}
	if loopCtx.PendingQuestion != nil {
		return errors.New("question remained pending after answer")
	}
	answerCount := 0
	for _, message := range *loopCtx.Messages {
		if message.Role == "user" {
			answerCount++
			if message.Content != "2" {
				return fmt.Errorf("question answer = %q, want exact answer %q", message.Content, "2")
			}
		}
	}
	if answerCount != 1 {
		return fmt.Errorf("question history contains %d user answers, want one", answerCount)
	}
	timer := time.NewTimer(700 * time.Millisecond)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
	}
	*loopCtx.Messages = append(*loopCtx.Messages, types.Message{Role: "assistant", Content: "question continuation completed"})
	return nil
}

func (l ptyActiveLoop) Run(ctx context.Context, loopCtx *agent.LoopContext) error {
	if l.mode != "wait" && l.mode != "approval" {
		time.Sleep(150 * time.Millisecond)
		fmt.Print("worker fixture line one\nworker fixture line two\n")
		if loopCtx.OnDelta != nil {
			loopCtx.OnDelta(types.StreamDelta{Content: "stream fixture "})
			loopCtx.OnDelta(types.StreamDelta{Content: "content"})
		}
	}
	if l.mode == "approval" {
		loopCtx.Security.SetMode(agent.ModeManual)
		time.Sleep(150 * time.Millisecond)
		allowed, reason := loopCtx.Security.AuthorizeExecution("shell_exec", true, "echo review the complete command text")
		if !allowed {
			return errors.New(reason)
		}
		if loopCtx.AtSafePoint != nil {
			if err := loopCtx.AtSafePoint(ctx, loopCtx); err != nil {
				return err
			}
		}
		*loopCtx.Messages = append(*loopCtx.Messages, types.Message{Role: "assistant", Content: "known active turn result"})
		return nil
	}
	if l.mode == "wait" {
		<-ctx.Done()
		return ctx.Err()
	}
	delay := 750 * time.Millisecond
	if l.mode == "steer" {
		delay = 1200 * time.Millisecond
	}
	timer := time.NewTimer(delay)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
	}
	if loopCtx.AtSafePoint != nil {
		if err := loopCtx.AtSafePoint(ctx, loopCtx); err != nil {
			return err
		}
	}
	*loopCtx.Messages = append(*loopCtx.Messages, types.Message{Role: "assistant", Content: "known active turn result"})
	return nil
}

func TestStreamDecoderFragmentedPasteAndUTF8(t *testing.T) {
	d := streamDecoder{}
	now := time.Now()
	d.feed([]byte("\x1b[20"))
	if _, ok := d.next(now, false); ok {
		t.Fatal("incomplete paste marker decoded")
	}
	d.feed([]byte("0~"))
	k, ok := d.next(now, false)
	if !ok || k.kind != "paste_start" {
		t.Fatalf("paste start = %#v, %v", k, ok)
	}
	d.feed([]byte{0xc3})
	if _, ok := d.next(now, true); ok {
		t.Fatal("partial UTF-8 rune decoded")
	}
	d.feed([]byte{0xa9, 0xf0, 0x9f})
	want := []editKey{{kind: "rune", r: 'é'}}
	for _, w := range want {
		got, ok := d.next(now, true)
		if !ok || got != w {
			t.Fatalf("got %#v, %v; want %#v", got, ok, w)
		}
	}
	if _, ok := d.next(now, true); ok {
		t.Fatal("fragmented emoji decoded early")
	}
	d.feed([]byte{0x98, 0x80, '\r'})
	for _, w := range []editKey{{kind: "rune", r: '😀'}, {kind: "paste_cr"}} {
		got, ok := d.next(now, true)
		if !ok || got != w {
			t.Fatalf("got %#v,%v want %#v", got, ok, w)
		}
	}
	d.feed([]byte("\n\x1b[20"))
	if k, ok := d.next(now, true); !ok || k.kind != "paste_lf" {
		t.Fatalf("paste LF = %#v,%v", k, ok)
	}
	if _, ok := d.next(now, true); ok {
		t.Fatal("fragmented end marker decoded early")
	}
	d.feed([]byte("1~"))
	k, ok = d.next(now, true)
	if !ok || k.kind != "paste_end" {
		t.Fatalf("paste end = %#v, %v", k, ok)
	}
}

func TestLargePasteDoesNotSubmitAndNormalizesCRLF(t *testing.T) {
	data := strings.Repeat("x", 9000) + "\r\ny"
	e := newLineEditor("")
	d := streamDecoder{}
	d.feed([]byte("\x1b[200~"))
	consumeEditorDecoder(t, &d, e)
	for i := 0; i < len(data); i += 731 {
		end := i + 731
		if end > len(data) {
			end = len(data)
		}
		d.feed([]byte(data[i:end]))
		consumeEditorDecoder(t, &d, e)
	}
	d.feed([]byte("\x1b[201~"))
	consumeEditorDecoder(t, &d, e)
	if got := e.value(); got != strings.Repeat("x", 9000)+"\ny" {
		t.Fatalf("paste mismatch: len=%d suffix=%q", len(got), got[len(got)-3:])
	}
	if got := renderEditor(e); !strings.Contains(got, "[Pasted 2 lines]") {
		t.Fatalf("compact paste preview missing: %q", got[:min(len(got), 100)])
	}
	if _, submit := e.handle(editKey{kind: "rune", r: 'z'}); submit {
		t.Fatal("pasted text submitted input")
	}
}

func TestPasteShortcutBytesRemainLiteralAndInert(t *testing.T) {
	payload := []byte{0x03, 0x04, 0x07, 0x12, 0x15, 0x17, 0x01, 0x05, 0x0b, '\x1b', '[', 'Z'}
	d := streamDecoder{}
	e := newLineEditor("")
	d.feed([]byte("\x1b[200~"))
	consumeEditorDecoder(t, &d, e)
	d.feed(payload)
	consumeEditorDecoder(t, &d, e)
	d.feed([]byte("\x1b[201~"))
	consumeEditorDecoder(t, &d, e)
	if got := []byte(e.value()); !reflect.DeepEqual(got, payload) {
		t.Fatalf("paste shortcuts changed: got %v want %v", got, payload)
	}
	if strings.Contains(renderEditor(e), "\x1b") {
		t.Fatal("pasted ESC reached terminal rendering")
	}
}

func TestUnknownEscapeAndBareEscape(t *testing.T) {
	d := streamDecoder{}
	now := time.Now()
	d.feed([]byte("\x1b[999;?"))
	if _, ok := d.next(now, false); ok {
		t.Fatal("incomplete unknown CSI decoded early")
	}
	if k, ok := d.next(now.Add(escapeTimeout+time.Millisecond), false); !ok || k.kind != "unknown" {
		t.Fatalf("expired CSI = %#v, %v", k, ok)
	}
	d.feed([]byte("\x1b"))
	if _, ok := d.next(now, false); ok {
		t.Fatal("bare Escape decoded before timeout")
	}
	if k, ok := d.next(now.Add(escapeTimeout+time.Millisecond), false); !ok || k.kind != "escape" {
		t.Fatalf("bare Escape = %#v, %v", k, ok)
	}
}

func TestNonTTYInputPreservesWhitespaceAndPartialEOF(t *testing.T) {
	old := os.Stdin
	defer func() { os.Stdin = old }()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	os.Stdin = r
	go func() { _, _ = w.WriteString("  keep me  \r\npartial"); _ = w.Close() }()
	reader := bufio.NewReader(r)
	first, err := readInputWithInitial(reader, agent.NewSecurityGuard(), "")
	if err != nil || first != "  keep me  " {
		t.Fatalf("first=(%q,%v)", first, err)
	}
	second, err := readInputWithInitial(reader, agent.NewSecurityGuard(), "")
	if err != nil || second != "partial" {
		t.Fatalf("partial EOF=(%q,%v)", second, err)
	}
	_, err = readInputWithInitial(bufio.NewReader(r), agent.NewSecurityGuard(), "")
	if err != io.EOF {
		t.Fatalf("expected terminal EOF, got %v", err)
	}
}

func TestCanceledApprovalReadLeavesLaterInputUnread(t *testing.T) {
	old := os.Stdin
	defer func() { os.Stdin = old }()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	defer r.Close()
	defer w.Close()
	os.Stdin = r
	if _, err := w.WriteString("3\n"); err != nil {
		t.Fatal(err)
	}
	reader := bufio.NewReader(r)
	operationCtx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err, _ := readInputOptionsContext(reader, agent.NewSecurityGuard(), "", nil, nil, operationCtx); !errors.Is(err, errApprovalCanceled) {
		t.Fatalf("canceled approval read error = %v", err)
	}
	answer, err := reader.ReadString('\n')
	if err != nil || answer != "3\n" {
		t.Fatalf("later input was consumed by canceled approval: answer=%q err=%v", answer, err)
	}
}

func TestEditorUnicodeCursorHistorySearchAndDraftRestore(t *testing.T) {
	e := newLineEditor("界🙂")
	e.handle(editKey{kind: "left"})
	e.handle(editKey{kind: "backspace"})
	if got := e.value(); got != "🙂" {
		t.Fatalf("codepoint delete damaged UTF8/other chars: %q", got)
	}
	e = newLineEditor("x\u0301")
	e.handle(editKey{kind: "backspace"})
	if got := e.value(); got != "x" {
		t.Fatalf("combining codepoint delete=%q", got)
	}
	if displayWidth([]rune("界e\u0301🙂")) != 5 {
		t.Fatalf("unexpected display width: %d", displayWidth([]rune("界e\u0301🙂")))
	}
	e.history = []string{"git status", "go test ./cmd/gobot", "git diff"}
	e.replace("unsaved draft")
	e.handle(editKey{kind: "up"})
	if got := e.value(); got != "git diff" {
		t.Fatalf("history up=%q", got)
	}
	e.handle(editKey{kind: "down"})
	if got := e.value(); got != "unsaved draft" {
		t.Fatalf("draft restore=%q", got)
	}
	e.handle(editKey{kind: "ctrl_r"})
	e.handle(editKey{kind: "rune", r: 'g'})
	if got := e.value(); got != "git diff" {
		t.Fatalf("search result=%q", got)
	}
	e.handle(editKey{kind: "escape"})
	if got := e.value(); got != "unsaved draft" {
		t.Fatalf("search cancel=%q", got)
	}
	e.handle(editKey{kind: "ctrl_r"})
	e.handle(editKey{kind: "rune", r: 'g'})
	e.handle(editKey{kind: "enter"})
	if e.search || e.value() != "git diff" {
		t.Fatalf("search accept: search=%v value=%q", e.search, e.value())
	}
	e.beginSearch()
	e.searchQuery = []rune("git")
	e.findSearch()
	view, cursor := editorViewport(e, 40)
	wantCursor := displayWidth([]rune("(reverse-i-search)`git': "))
	if cursor != wantCursor || cursor > 40 {
		t.Fatalf("search viewport cursor=%d want=%d view=%q", cursor, wantCursor, view)
	}
	e.search = true
	e.searchDraft = "draft"
	e.replace("git diff")
	// Ctrl+G is handled by the terminal loop; it must leave search mode before
	// invoking the external editor so the returned buffer redraws normally.
	e.search = false
	e.replace("edited selection")
	if e.search || e.value() != "edited selection" {
		t.Fatalf("edited search result stuck in search mode: %v %q", e.search, e.value())
	}
}

func TestRenderEscapedTextNeverEmitsControlSequences(t *testing.T) {
	e := newLineEditor("plain\x1b[31mred\nline\t")
	rendered := renderEditor(e)
	if strings.Contains(rendered, "\x1b") {
		t.Fatalf("render leaked terminal escape: %q", rendered)
	}
	if !strings.Contains(rendered, "↵") || !strings.Contains(rendered, "⇥") {
		t.Fatalf("control chars not made visible: %q", rendered)
	}
}

func TestMultilineInputBypassesDirectExecution(t *testing.T) {
	for _, input := range []string{"git status\ncode", "git status\r\ncode"} {
		if tryDirectExecution(input, nil) {
			t.Fatalf("multiline input routed to direct execution: %q", input)
		}
	}
	if !reflect.DeepEqual([]int{displayWidth([]rune("界")), displayWidth([]rune("🙂"))}, []int{2, 2}) {
		t.Fatal("wide character widths changed")
	}
}

func TestEditorViewportBoundsLongContentAndWideRunes(t *testing.T) {
	e := newLineEditor(strings.Repeat("x", 1000) + "界🙂")
	for i := 0; i < 2; i++ {
		e.handle(editKey{kind: "left"})
	}
	view, cursor := editorViewport(e, 12)
	if displayWidth([]rune(view)) > 12 {
		t.Fatalf("viewport exceeds width: %q width=%d", view, displayWidth([]rune(view)))
	}
	if cursor < 0 || cursor > 12 {
		t.Fatalf("cursor outside viewport: %d", cursor)
	}
	if !strings.Contains(view, "界") || !strings.Contains(view, "🙂") {
		t.Fatalf("viewport lost cursor-adjacent wide text: %q", view)
	}
	if view == e.value() {
		t.Fatal("long input was not clipped to a viewport")
	}
}

func TestFragmentedPasteMarkersSurviveSlowReads(t *testing.T) {
	d := streamDecoder{}
	now := time.Now()
	d.feed([]byte("\x1b[20"))
	if _, ok := d.next(now, false); ok {
		t.Fatal("paste start decoded early")
	}
	if k, ok := d.next(now.Add(50*time.Millisecond), false); ok {
		t.Fatalf("slow start fragment expired: %#v", k)
	}
	d.feed([]byte("0~"))
	if k, ok := d.next(now.Add(50*time.Millisecond), false); !ok || k.kind != "paste_start" {
		t.Fatalf("slow paste start=%#v,%v", k, ok)
	}
	d.feed([]byte("\x1b[201"))
	if k, ok := d.next(now.Add(2*time.Second), true); ok {
		t.Fatalf("slow end fragment expired: %#v", k)
	}
	d.feed([]byte("~"))
	if k, ok := d.next(now.Add(2*time.Second), true); !ok || k.kind != "paste_end" {
		t.Fatalf("slow paste end=%#v,%v", k, ok)
	}
}

func TestSS3ArrowsAndIncompleteSequenceExpire(t *testing.T) {
	d := streamDecoder{}
	now := time.Now()
	d.feed([]byte("\x1bO"))
	if _, ok := d.next(now, false); ok {
		t.Fatal("incomplete SS3 decoded early")
	}
	if k, ok := d.next(now.Add(escapeTimeout+time.Millisecond), false); !ok || k.kind != "unknown" {
		t.Fatalf("incomplete SS3=%#v,%v", k, ok)
	}
	d.feed([]byte("\x1bOA"))
	if k, ok := d.next(now, false); !ok || k.kind != "up" {
		t.Fatalf("SS3 up=%#v,%v", k, ok)
	}
}

func consumeEditorDecoder(t *testing.T, d *streamDecoder, e *lineEditor) {
	t.Helper()
	for {
		k, ok := d.next(time.Now(), e.inPaste)
		if !ok {
			return
		}
		if k.kind == "enter" {
			t.Fatal("paste content triggered submit")
		}
		_, exit := e.handle(k)
		if exit {
			t.Fatal("paste content triggered exit")
		}
	}
}

func TestLineEditorCtrlCExitWindowIsPerEditor(t *testing.T) {
	first := newLineEditor("draft a")
	second := newLineEditor("draft b")

	if done, exit := first.handle(editKey{kind: "ctrl_c"}); done || exit {
		t.Fatalf("first ctrl+c in first editor should arm, not exit: done=%v exit=%v", done, exit)
	}
	if _, exit := first.handle(editKey{kind: "ctrl_c"}); !exit {
		t.Fatal("second ctrl+c within 2s should exit first editor")
	}

	if done, exit := second.handle(editKey{kind: "ctrl_c"}); done || exit {
		t.Fatalf("fresh editor must not inherit the armed window: done=%v exit=%v", done, exit)
	}
}

func TestLineEditorCtrlDPreservesNonEmptyDraft(t *testing.T) {
	e := newLineEditor("abcd")
	e.cursor = 2
	if done, exit := e.handle(editKey{kind: "ctrl_d"}); done || exit {
		t.Fatalf("ctrl+d on non-empty line must not exit: done=%v exit=%v", done, exit)
	}
	if got := e.value(); got != "abd" {
		t.Fatalf("ctrl+d forward delete=%q want %q", got, "abd")
	}

	e = newLineEditor("keep me")
	if done, exit := e.handle(editKey{kind: "ctrl_d"}); done || exit {
		t.Fatalf("ctrl+d at end of non-empty line must not exit: done=%v exit=%v", done, exit)
	}
	if got := e.value(); got != "keep me" {
		t.Fatalf("ctrl+d at end damaged draft: %q", got)
	}

	e = newLineEditor("")
	if _, exit := e.handle(editKey{kind: "ctrl_d"}); !exit {
		t.Fatal("ctrl+d on empty line should signal exit")
	}
}
