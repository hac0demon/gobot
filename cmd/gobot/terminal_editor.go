package main

import (
	"bufio"
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"gobot/pkg/agent"

	"golang.org/x/sys/unix"
	"golang.org/x/term"
)

const escapeTimeout = 100 * time.Millisecond

var (
	errTurnFinished     = errors.New("active turn finished")
	errTurnInterrupted  = errors.New("active turn interrupted")
	errApprovalCanceled = errors.New("approval operation canceled")
)

type approvalPrompt struct {
	request  agent.ApprovalRequest
	response chan agent.ApprovalDecision
	cancel   context.CancelFunc
}

type editKey struct {
	kind string
	r    rune
}

// streamDecoder parses complete keys while retaining incomplete UTF-8 and escape
// sequences across reads. Unknown CSI sequences are consumed through their final
// byte so their payload cannot become prompt text.
type streamDecoder struct {
	pending []byte
	escAt   time.Time
}

func (d *streamDecoder) feed(p []byte) { d.pending = append(d.pending, p...) }

func (d *streamDecoder) next(now time.Time, inPaste bool) (editKey, bool) {
	if len(d.pending) == 0 {
		return editKey{}, false
	}
	b := d.pending[0]
	if inPaste && b == 0x1b {
		end := []byte("\x1b[201~")
		prefix := len(d.pending) < len(end) && string(d.pending) == string(end[:len(d.pending)])
		if prefix {
			return editKey{}, false
		}
		if len(d.pending) >= len(end) && string(d.pending[:len(end)]) == string(end) {
			d.pending = d.pending[len(end):]
			d.escAt = time.Time{}
			return editKey{kind: "paste_end"}, true
		}
		d.pending = d.pending[1:]
		d.escAt = time.Time{}
		return editKey{kind: "rune", r: '\x1b'}, true
	}
	if b == 0x1b {
		if len(d.pending) == 1 {
			if d.escAt.IsZero() {
				d.escAt = now
			}
			if now.Sub(d.escAt) < escapeTimeout {
				return editKey{}, false
			}
			d.pending = d.pending[1:]
			d.escAt = time.Time{}
			return editKey{kind: "escape"}, true
		}
		if d.pending[1] != '[' {
			if d.pending[1] == 'O' {
				if len(d.pending) < 3 {
					if d.escAt.IsZero() {
						d.escAt = now
					}
					if now.Sub(d.escAt) >= escapeTimeout {
						d.pending = nil
						d.escAt = time.Time{}
						return editKey{kind: "unknown"}, true
					}
					return editKey{}, false
				}
				seq := string(d.pending[:3])
				d.pending = d.pending[3:]
				d.escAt = time.Time{}
				switch seq {
				case "\x1bOA":
					return editKey{kind: "up"}, true
				case "\x1bOB":
					return editKey{kind: "down"}, true
				case "\x1bOC":
					return editKey{kind: "right"}, true
				case "\x1bOD":
					return editKey{kind: "left"}, true
				case "\x1bOH":
					return editKey{kind: "home"}, true
				case "\x1bOF":
					return editKey{kind: "end"}, true
				default:
					return editKey{kind: "unknown"}, true
				}
			}
			d.pending = d.pending[2:]
			d.escAt = time.Time{}
			return editKey{kind: "unknown"}, true
		}
		for i := 2; i < len(d.pending) && i < 64; i++ {
			c := d.pending[i]
			if c < 0x40 || c > 0x7e {
				continue
			}
			seq := string(d.pending[:i+1])
			d.pending = d.pending[i+1:]
			d.escAt = time.Time{}
			switch seq {
			case "\x1b[A":
				return editKey{kind: "up"}, true
			case "\x1b[B":
				return editKey{kind: "down"}, true
			case "\x1b[C":
				return editKey{kind: "right"}, true
			case "\x1b[D":
				return editKey{kind: "left"}, true
			case "\x1b[H", "\x1b[1~", "\x1b[7~":
				return editKey{kind: "home"}, true
			case "\x1b[F", "\x1b[4~", "\x1b[8~":
				return editKey{kind: "end"}, true
			case "\x1b[3~":
				return editKey{kind: "delete"}, true
			case "\x1b[Z":
				return editKey{kind: "shift_tab"}, true
			case "\x1b[200~":
				return editKey{kind: "paste_start"}, true
			case "\x1b[201~":
				return editKey{kind: "paste_end"}, true
			default:
				return editKey{kind: "unknown"}, true
			}
		}
		if inPaste {
			d.pending = d.pending[1:]
			return editKey{kind: "rune", r: '\x1b'}, true
		}
		if isKnownEscapePrefix(d.pending) {
			if d.escAt.IsZero() {
				d.escAt = now
			}
			if now.Sub(d.escAt) < escapeTimeout {
				return editKey{}, false
			}
			d.pending = nil
			d.escAt = time.Time{}
			return editKey{kind: "unknown"}, true
		}
		if d.escAt.IsZero() {
			d.escAt = now
		}
		if now.Sub(d.escAt) >= escapeTimeout || len(d.pending) >= 64 {
			d.pending = nil
			d.escAt = time.Time{}
			return editKey{kind: "unknown"}, true
		}
		return editKey{}, false
	}
	if b < 0x20 || b == 0x7f {
		if inPaste && b != '\r' && b != '\n' {
			d.pending = d.pending[1:]
			return editKey{kind: "rune", r: rune(b)}, true
		}
		d.pending = d.pending[1:]
		switch b {
		case '\r':
			if inPaste {
				return editKey{kind: "paste_cr"}, true
			}
			return editKey{kind: "enter"}, true
		case '\n':
			if inPaste {
				return editKey{kind: "paste_lf"}, true
			}
			return editKey{kind: "ctrl_j"}, true
		case 0x03:
			return editKey{kind: "ctrl_c"}, true
		case 0x07:
			return editKey{kind: "ctrl_g"}, true
		case 0x04:
			return editKey{kind: "ctrl_d"}, true
		case 0x08, 0x7f:
			return editKey{kind: "backspace"}, true
		case 0x09:
			return editKey{kind: "tab"}, true
		case 0x0b:
			return editKey{kind: "ctrl_k"}, true
		case 0x15:
			return editKey{kind: "ctrl_u"}, true
		case 0x17:
			return editKey{kind: "ctrl_w"}, true
		case 0x01:
			return editKey{kind: "home"}, true
		case 0x05:
			return editKey{kind: "end"}, true
		case 0x12:
			return editKey{kind: "ctrl_r"}, true
		case 0x0c:
			return editKey{kind: "redraw"}, true
		default:
			return editKey{kind: "control"}, true
		}
	}
	r, n := utf8.DecodeRune(d.pending)
	if r == utf8.RuneError && n == 1 && !utf8.FullRune(d.pending) {
		return editKey{}, false
	}
	if n == 0 {
		return editKey{}, false
	}
	d.pending = d.pending[n:]
	return editKey{kind: "rune", r: r}, true
}

func isKnownEscapePrefix(p []byte) bool {
	for _, seq := range []string{"\x1b[A", "\x1b[B", "\x1b[C", "\x1b[D", "\x1b[H", "\x1b[F", "\x1b[1~", "\x1b[3~", "\x1b[4~", "\x1b[7~", "\x1b[8~", "\x1b[Z", "\x1b[200~", "\x1b[201~", "\x1bOA", "\x1bOB", "\x1bOC", "\x1bOD", "\x1bOH", "\x1bOF"} {
		if len(p) < len(seq) && string(p) == seq[:len(p)] {
			return true
		}
	}
	return false
}

type lineEditor struct {
	runes       []rune
	pasted      []bool
	cursor      int
	search      bool
	searchQuery []rune
	searchAt    int
	searchDraft string
	history     []string
	historyAt   int
	draft       string
	inPaste     bool
	pasteCR     bool
	lastCtrlC   time.Time
}

func newLineEditor(initial string) *lineEditor {
	r := []rune(initial)
	return &lineEditor{runes: r, pasted: make([]bool, len(r)), cursor: len(r), history: terminalHistoryEntries(), historyAt: -1}
}

func (e *lineEditor) value() string { return string(e.runes) }
func (e *lineEditor) replace(s string) {
	e.runes = []rune(s)
	e.pasted = make([]bool, len(e.runes))
	e.cursor = len(e.runes)
}
func (e *lineEditor) clearPastePreview() {
	for i := range e.pasted {
		e.pasted[i] = false
	}
}
func (e *lineEditor) insert(r rune, pasted bool) {
	e.runes = append(e.runes, 0)
	copy(e.runes[e.cursor+1:], e.runes[e.cursor:])
	e.runes[e.cursor] = r
	e.pasted = append(e.pasted, false)
	copy(e.pasted[e.cursor+1:], e.pasted[e.cursor:])
	e.pasted[e.cursor] = pasted
	e.cursor++
}
func (e *lineEditor) remove(a, b int) {
	if a < 0 {
		a = 0
	}
	if b > len(e.runes) {
		b = len(e.runes)
	}
	if a >= b {
		return
	}
	e.runes = append(e.runes[:a], e.runes[b:]...)
	e.pasted = append(e.pasted[:a], e.pasted[b:]...)
	e.cursor = a
}
func (e *lineEditor) handle(k editKey) (submit, exit bool) {
	if e.search {
		return e.handleSearch(k), false
	}
	if !e.inPaste && k.kind != "enter" && k.kind != "paste_start" {
		e.clearPastePreview()
	}
	if e.inPaste {
		switch k.kind {
		case "paste_end":
			e.inPaste = false
			e.pasteCR = false
		case "paste_cr":
			e.insert('\n', true)
			e.pasteCR = true
		case "paste_lf":
			if !e.pasteCR {
				e.insert('\n', true)
			}
			e.pasteCR = false
		case "rune":
			if k.r == '\r' {
				e.insert('\n', true)
				e.pasteCR = true
			} else if k.r == '\n' {
				if !e.pasteCR {
					e.insert('\n', true)
				}
				e.pasteCR = false
			} else {
				e.pasteCR = false
				e.insert(k.r, true)
			}
		case "ctrl_c":
			return false, false
		case "ctrl_d":
			return false, true
		default:
			e.pasteCR = false
			if k.kind == "tab" {
				e.insert('\t', true)
			}
		}
		return false, false
	}
	switch k.kind {
	case "paste_start":
		e.inPaste = true
		e.pasteCR = false
	case "enter":
		return true, false
	case "ctrl_j":
		e.insert('\n', false)
	case "rune":
		e.insert(k.r, false)
	case "tab":
		e.insert('\t', false)
	case "backspace":
		if e.cursor > 0 {
			e.remove(e.cursor-1, e.cursor)
		}
	case "delete":
		if e.cursor < len(e.runes) {
			e.remove(e.cursor, e.cursor+1)
		}
	case "left":
		if e.cursor > 0 {
			e.cursor--
		}
	case "right":
		if e.cursor < len(e.runes) {
			e.cursor++
		}
	case "home":
		e.cursor = 0
	case "end":
		e.cursor = len(e.runes)
	case "ctrl_u":
		e.remove(0, e.cursor)
	case "ctrl_k":
		e.remove(e.cursor, len(e.runes))
	case "ctrl_w":
		i := e.cursor
		for i > 0 && unicode.IsSpace(e.runes[i-1]) {
			i--
		}
		for i > 0 && !unicode.IsSpace(e.runes[i-1]) {
			i--
		}
		e.remove(i, e.cursor)
	case "up":
		e.recall(-1)
	case "down":
		e.recall(1)
	case "ctrl_r":
		e.beginSearch()
	case "ctrl_g":
	case "ctrl_c":
		if time.Since(e.lastCtrlC) < 2*time.Second {
			return false, true
		}
		e.lastCtrlC = time.Now()
	case "ctrl_d":
		if len(e.runes) == 0 {
			return false, true
		}
		if e.cursor < len(e.runes) {
			e.remove(e.cursor, e.cursor+1)
		}
	}
	return false, false
}
func (e *lineEditor) recall(delta int) {
	if len(e.history) == 0 {
		return
	}
	if e.historyAt < 0 {
		e.draft = e.value()
		e.historyAt = len(e.history)
	}
	n := e.historyAt + delta
	if n < 0 {
		n = 0
	}
	if n >= len(e.history) {
		e.historyAt = -1
		e.replace(e.draft)
		return
	}
	e.historyAt = n
	e.replace(e.history[n])
}
func (e *lineEditor) beginSearch() {
	e.search = true
	e.searchDraft = e.value()
	e.searchQuery = nil
	e.searchAt = len(e.history) - 1
	e.findSearch()
}
func (e *lineEditor) findSearch() {
	q := string(e.searchQuery)
	for i := e.searchAt; i >= 0; i-- {
		if strings.Contains(e.history[i], q) {
			e.searchAt = i
			e.replace(e.history[i])
			return
		}
	}
	e.replace(e.searchDraft)
}
func (e *lineEditor) handleSearch(k editKey) bool {
	switch k.kind {
	case "escape":
		e.search = false
		e.replace(e.searchDraft)
	case "ctrl_c":
		e.search = false
		e.replace(e.searchDraft)
	case "enter":
		e.search = false
	case "ctrl_r":
		if e.searchAt > 0 {
			e.searchAt--
		}
		e.findSearch()
	case "backspace":
		if len(e.searchQuery) > 0 {
			e.searchQuery = e.searchQuery[:len(e.searchQuery)-1]
			e.searchAt = len(e.history) - 1
			e.findSearch()
		}
	case "rune":
		e.searchQuery = append(e.searchQuery, k.r)
		e.searchAt = len(e.history) - 1
		e.findSearch()
	}
	return false
}

func readInputWithInitial(reader *bufio.Reader, security *agent.SecurityGuard, initial string) (string, error) {
	input, err, _ := readInputOptions(reader, security, initial, nil, nil)
	return input, err
}

func readInputDuringTurn(reader *bufio.Reader, security *agent.SecurityGuard, initial string, done <-chan struct{}, approvals <-chan approvalPrompt) (string, error, *approvalPrompt) {
	return readInputOptions(reader, security, initial, done, approvals)
}

func readInputOptions(reader *bufio.Reader, security *agent.SecurityGuard, initial string, done <-chan struct{}, approvals <-chan approvalPrompt) (string, error, *approvalPrompt) {
	return readInputOptionsContext(reader, security, initial, done, approvals, nil)
}

func readInputOptionsContext(reader *bufio.Reader, security *agent.SecurityGuard, initial string, done <-chan struct{}, approvals <-chan approvalPrompt, operationCtx context.Context) (string, error, *approvalPrompt) {
	if operationCtx != nil && operationCtx.Err() != nil {
		return "", errApprovalCanceled, nil
	}
	fd := int(os.Stdin.Fd())
	if !term.IsTerminal(fd) {
		if operationCtx != nil {
			return "", errors.New("approval input requires an interactive terminal"), nil
		}
		line, err := reader.ReadString('\n')
		if len(line) > 0 && line[len(line)-1] == '\n' {
			line = line[:len(line)-1]
			if len(line) > 0 && line[len(line)-1] == '\r' {
				line = line[:len(line)-1]
			}
			return line, nil, nil
		}
		if err == io.EOF && line != "" {
			return line, nil, nil
		}
		return line, err, nil
	}
	enableBracketedPaste()
	defer disableBracketedPaste()
	old, err := term.MakeRaw(fd)
	if err != nil {
		if operationCtx != nil {
			return "", err, nil
		}
		line, e := reader.ReadString('\n')
		if len(line) > 0 && line[len(line)-1] == '\n' {
			line = line[:len(line)-1]
			if len(line) > 0 && line[len(line)-1] == '\r' {
				line = line[:len(line)-1]
			}
			return line, nil, nil
		}
		if e == io.EOF && line != "" {
			return line, nil, nil
		}
		return line, e, nil
	}
	defer term.Restore(fd, old)
	if done != nil {
		enableTerminalOutputProcessing(fd)
	}
	// Poll lets a lone Escape expire without a blocking lookahead read.
	e := newLineEditor(initial)
	dec := streamDecoder{}
	buf := make([]byte, 4096)
	prompt := func() {
		mode := security.GetMode()
		cols, _, sizeErr := term.GetSize(fd)
		if sizeErr != nil || cols < 8 {
			cols = 80
		}
		label := mode.Emoji() + " > "
		if displayWidth([]rune(label)) >= cols-1 {
			label = "> "
		}
		available := cols - displayWidth([]rune(label)) - 1 // keep the terminal's last column clear of auto-wrap
		if available < 1 {
			available = 1
		}
		rendered, cursor := editorViewport(e, available)
		fmt.Printf("\r\x1b[2K%s%s", label, rendered)
		back := displayWidth([]rune(rendered)) - cursor
		if back > 0 {
			fmt.Printf("\x1b[%dD", back)
		}
	}
	prompt()
	for {
		if operationCtx != nil && operationCtx.Err() != nil {
			return e.value(), errApprovalCanceled, nil
		}
		if done != nil {
			select {
			case <-done:
				fmt.Print("\r\n")
				return e.value(), errTurnFinished, nil
			default:
			}
		}
		if approvals != nil {
			select {
			case request := <-approvals:
				if replyCanceledApproval(request) {
					continue
				}
				term.Restore(fd, old)
				disableBracketedPaste()
				fmt.Printf("\r\n\033[31mPermission requested [%s]\033[0m\nTool: %s\nDetail:\n%s\nNotice: %s\n1. Allow in this session\n2. Allow for this project\n3. Allow once\n4. Deny\nChoice [1-4] (default deny): ", request.request.Mode.String(), request.request.ToolName, request.request.Detail, request.request.SafeguardReason)
				answer, readErr, _ := readInputOptionsContext(reader, security, "", done, nil, request.request.Context)
				if request.request.Context != nil && request.request.Context.Err() != nil && readErr == nil {
					readErr = errApprovalCanceled
				}
				decision := agent.ApprovalDeny
				if errors.Is(readErr, errTurnInterrupted) && request.cancel != nil {
					request.cancel()
				}
				if readErr == nil {
					switch strings.TrimSpace(answer) {
					case "1":
						decision = agent.ApprovalAllowSession
					case "2":
						decision = agent.ApprovalAllowProject
					case "3":
						decision = agent.ApprovalAllowOnce
					}
				}
				if errors.Is(readErr, errApprovalCanceled) {
					replyCanceledApproval(request)
					clearApprovalPrompt(fd, request)
					fmt.Print("\r\nApproval canceled; returning to the active prompt.\r\n")
					old, err = term.MakeRaw(fd)
					if err != nil {
						return e.value(), err, nil
					}
					if done != nil {
						enableTerminalOutputProcessing(fd)
					}
					enableBracketedPaste()
					prompt()
					continue
				}
				request.response <- decision
				if readErr != nil {
					return e.value(), readErr, nil
				}
				old, err = term.MakeRaw(fd)
				if err != nil {
					return e.value(), err, nil
				}
				if done != nil {
					enableTerminalOutputProcessing(fd)
				}
				enableBracketedPaste()
				prompt()
				continue
			default:
			}
		}
		changed := false
		for {
			k, ok := dec.next(time.Now(), e.inPaste)
			if !ok {
				break
			}
			if k.kind == "shift_tab" && !e.inPaste {
				security.CycleMode()
				changed = true
				continue
			}
			if k.kind == "redraw" {
				changed = true
				continue
			}
			if k.kind == "unknown" || k.kind == "control" {
				continue
			}
			if done == nil && k.kind == "ctrl_c" && !e.search && time.Since(e.lastCtrlC) >= 2*time.Second {
				fmt.Print("\r\n[Press Ctrl+C again within 2s to exit]\r\n")
			}
			if done != nil && k.kind == "ctrl_c" && !e.search {
				fmt.Print("\r\nCanceling the active turn...\r\n")
				return e.value(), errTurnInterrupted, nil
			}
			if e.search && k.kind == "escape" {
				e.handle(k)
				prompt()
				continue
			}
			if k.kind == "ctrl_g" {
				e.clearPastePreview()
				e.search = false
				term.Restore(fd, old)
				disableBracketedPaste()
				fmt.Print("\r\n")
				changed, editErr := editDraft(e.value())
				if editErr == nil {
					e.replace(changed)
				} else {
					fmt.Print("[External editor failed; draft unchanged]\r\n")
				}
				enableBracketedPaste()
				old, err = term.MakeRaw(fd)
				if err != nil {
					return e.value(), err, nil
				}
				if done != nil {
					enableTerminalOutputProcessing(fd)
				}
				prompt()
				continue
			}
			done, exit := e.handle(k)
			if exit {
				fmt.Print("\r\n")
				return e.value(), io.EOF, nil
			}
			if done {
				fmt.Print("\r\n")
				return e.value(), nil, nil
			}
			changed = true
		}
		if changed && !e.inPaste {
			prompt()
		}
		fds := []unix.PollFd{{Fd: int32(fd), Events: unix.POLLIN}}
		timeout := 50
		if len(dec.pending) > 0 && dec.pending[0] == 0x1b {
			timeout = int(escapeTimeout / time.Millisecond)
		}
		n, perr := unix.Poll(fds, timeout)
		if perr == unix.EINTR {
			continue
		}
		if perr != nil {
			return e.value(), perr, nil
		}
		if operationCtx != nil && operationCtx.Err() != nil {
			return e.value(), errApprovalCanceled, nil
		}
		if n == 0 {
			continue
		}
		if fds[0].Revents&(unix.POLLHUP|unix.POLLERR|unix.POLLNVAL) != 0 {
			return e.value(), io.EOF, nil
		}
		count, rerr := os.Stdin.Read(buf)
		if count > 0 {
			dec.feed(buf[:count])
		}
		if rerr != nil {
			return e.value(), rerr, nil
		}
		if count == 0 {
			return e.value(), io.EOF, nil
		}
	}
}

func replyCanceledApproval(request approvalPrompt) bool {
	if request.request.Context == nil || request.request.Context.Err() == nil {
		return false
	}
	select {
	case request.response <- agent.ApprovalDeny:
	default:
	}
	return true
}

func clearApprovalPrompt(fd int, request approvalPrompt) {
	columns, _, err := term.GetSize(fd)
	if err != nil || columns < 1 {
		columns = 80
	}
	detailLines := strings.Split(request.request.Detail, "\n")
	lines := []string{
		fmt.Sprintf("Permission requested [%s]", request.request.Mode.String()),
		"Tool: " + request.request.ToolName,
		"Detail:",
	}
	lines = append(lines, detailLines...)
	lines = append(lines,
		"Notice: "+request.request.SafeguardReason,
		"1. Allow in this session", "2. Allow for this project", "3. Allow once", "4. Deny",
		"Choice [1-4] (default deny): ",
	)
	rows := 0
	for _, line := range lines {
		rows += max(1, (displayWidth([]rune(line))+columns-1)/columns)
	}
	for row := 0; row < rows; row++ {
		fmt.Print("\r\x1b[2K")
		if row+1 < rows {
			fmt.Print("\x1b[1A")
		}
	}
	fmt.Print("\r")
}

// MakeRaw disables output post-processing. While the model writes concurrently,
// keep the terminal's normal newline handling so its output remains readable.
func enableTerminalOutputProcessing(fd int) {
	state, err := getTerminalTermios(fd)
	if err != nil {
		return
	}
	state.Oflag |= unix.OPOST
	_ = setTerminalTermios(fd, state)
}

func renderEditor(e *lineEditor) string {
	text := renderRunes(e.runes, e.pasted, len(e.runes))
	if e.search {
		var q strings.Builder
		for _, r := range e.searchQuery {
			writeSafeRune(&q, r)
		}
		return "(reverse-i-search)`" + q.String() + "': " + text
	}
	return text
}
func renderEditorPrefix(e *lineEditor) string { return renderRunes(e.runes, e.pasted, e.cursor) }

func editorViewport(e *lineEditor, width int) (string, int) {
	if width < 1 {
		return "", 0
	}
	full := renderEditor(e)
	prefix := renderEditorPrefix(e)
	if e.search {
		searchPrefix := "(reverse-i-search)`"
		var query strings.Builder
		for _, r := range e.searchQuery {
			writeSafeRune(&query, r)
		}
		searchPrefix += query.String() + "': "
		return clipDisplay(full, width), min(displayWidth([]rune(searchPrefix)), width)
	}
	cursorCol := displayWidth([]rune(prefix))
	rs := []rune(full)
	startWant := cursorCol - width/2
	if startWant < 0 {
		startWant = 0
	}
	col, start := 0, 0
	for start < len(rs) {
		w := runeWidth(rs[start])
		if col+w > startWant {
			break
		}
		col += w
		start++
	}
	var b strings.Builder
	used := 0
	for i := start; i < len(rs); i++ {
		w := runeWidth(rs[i])
		if used+w > width {
			break
		}
		b.WriteRune(rs[i])
		used += w
	}
	cursor := cursorCol - col
	if cursor < 0 {
		cursor = 0
	}
	if cursor > width {
		cursor = width
	}
	return b.String(), cursor
}

func clipDisplay(s string, width int) string {
	var b strings.Builder
	n := 0
	for _, r := range s {
		w := runeWidth(r)
		if n+w > width {
			break
		}
		b.WriteRune(r)
		n += w
	}
	return b.String()
}
func runeWidth(r rune) int {
	if unicode.Is(unicode.Mn, r) || unicode.Is(unicode.Me, r) || r == '\u200d' {
		return 0
	}
	if r >= 0x2600 && r <= 0x27ff || r >= 0x1100 && (r <= 0x115f || r >= 0x2e80 && r <= 0xa4cf || r >= 0xac00 && r <= 0xd7a3 || r >= 0xf900 && r <= 0xfaff || r >= 0xfe10 && r <= 0xfe6f || r >= 0xff00 && r <= 0xff60 || r >= 0x1f300) {
		return 2
	}
	return 1
}
func renderRunes(runes []rune, pasted []bool, limit int) string {
	var b strings.Builder
	if limit > len(runes) {
		limit = len(runes)
	}
	for i := 0; i < limit; {
		if pasted[i] {
			j := i
			lines := 0
			multiline := false
			for j < limit && pasted[j] {
				if runes[j] == '\n' {
					lines++
					multiline = true
				}
				j++
			}
			if multiline {
				fmt.Fprintf(&b, "[Pasted %d lines]", lines+1)
			} else if j-i > 120 {
				fmt.Fprintf(&b, "[Pasted %d characters]", j-i)
			} else {
				for _, r := range runes[i:j] {
					writeSafeRune(&b, r)
				}
			}
			i = j
			continue
		}
		writeSafeRune(&b, runes[i])
		i++
	}
	return b.String()
}
func writeSafeRune(b *strings.Builder, r rune) {
	if r == '\n' {
		b.WriteString("↵")
		return
	}
	if r == '\t' {
		b.WriteString("⇥")
		return
	}
	if unicode.IsControl(r) {
		b.WriteRune('�')
		return
	}
	b.WriteRune(r)
}
func displayWidth(rs []rune) int {
	n := 0
	for _, r := range rs {
		n += runeWidth(r)
	}
	return n
}
