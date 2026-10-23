package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
	"strings"
	"sync"
	"unicode/utf8"
)

const (
	maxContextFileBytes   = 64 << 20
	maxFullContextBytes   = 8 << 20
	maxSelectedRangeBytes = 1 << 20
)

// ContextReference identifies a workspace file, optionally limited to a line range.
type ContextReference struct {
	Path      string `json:"path"`
	StartLine int    `json:"start_line,omitempty"`
	EndLine   int    `json:"end_line,omitempty"`
}

// PinnedContextRange is a persistent, user-selected file range.
type PinnedContextRange = ContextReference

// ContextAttachment describes one selected attachment and its estimated cost.
type ContextAttachment struct {
	Reference       ContextReference `json:"reference"`
	Pinned          bool             `json:"pinned"`
	Explicit        bool             `json:"explicit"`
	EstimatedTokens int              `json:"estimated_tokens"`
	Content         string           `json:"content"`
}

// ContextSelection is deterministic for the same inputs and budget.
type ContextSelection struct {
	Attachments     []ContextAttachment `json:"attachments"`
	EstimatedTokens int                 `json:"estimated_tokens"`
	Text            string              `json:"text"`
}

// SessionContextState keeps pins and the latest inspection result for one session.
type SessionContextState struct {
	mu               sync.RWMutex
	Workspace        string
	SessionDir       string
	AttachmentBudget int
	pins             []PinnedContextRange
	last             ContextSelection
}

func NewSessionContextState(workspace, sessionDir string, attachmentBudget int) (*SessionContextState, error) {
	pins, err := LoadPinnedContextRanges(sessionDir)
	if err != nil {
		return nil, err
	}
	return &SessionContextState{Workspace: workspace, SessionDir: sessionDir, AttachmentBudget: attachmentBudget, pins: pins}, nil
}

func (s *SessionContextState) Pins() []PinnedContextRange {
	if s == nil {
		return nil
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	return append([]PinnedContextRange(nil), s.pins...)
}

func (s *SessionContextState) Pin(ref PinnedContextRange) error {
	if s == nil {
		return errors.New("context state is unavailable")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	next := PinContextRange(append([]PinnedContextRange(nil), s.pins...), ref)
	if err := SavePinnedContextRanges(s.SessionDir, next); err != nil {
		return err
	}
	s.pins = next
	return nil
}

func (s *SessionContextState) Unpin(ref ContextReference) error {
	if s == nil {
		return errors.New("context state is unavailable")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	next := UnpinContextRange(append([]PinnedContextRange(nil), s.pins...), ref)
	if err := SavePinnedContextRanges(s.SessionDir, next); err != nil {
		return err
	}
	s.pins = next
	return nil
}

func (s *SessionContextState) Select(ctx context.Context, input string) (ContextSelection, error) {
	return s.SelectWithBudget(ctx, input, -1)
}

func (s *SessionContextState) SelectWithBudget(ctx context.Context, input string, budget int) (ContextSelection, error) {
	if s == nil {
		return ContextSelection{}, errors.New("context state is unavailable")
	}
	if s.AttachmentBudget >= 0 && (budget < 0 || s.AttachmentBudget < budget) {
		budget = s.AttachmentBudget
	}
	selection, err := SelectFileContext(ctx, s.Workspace, input, s.Pins(), budget)
	if err != nil {
		return ContextSelection{}, err
	}
	s.mu.Lock()
	s.last = selection
	s.mu.Unlock()
	return selection, nil
}

func (s *SessionContextState) LastSelection() ContextSelection {
	if s == nil {
		return ContextSelection{}
	}
	s.mu.RLock()
	defer s.mu.RUnlock()
	result := s.last
	result.Attachments = append([]ContextAttachment(nil), result.Attachments...)
	return result
}

var contextRangeSuffix = regexp.MustCompile(`^(.*?):L([1-9][0-9]*)-L?([1-9][0-9]*)$`)

// ParseContextReferences parses explicit @path and @path:L1-L2 references.
// Quoted paths may contain spaces: @"folder/my file.go":L2-L8.
func ParseContextReferences(input string) ([]ContextReference, error) {
	var refs []ContextReference
	for i := 0; i < len(input); {
		if input[i] != '@' || (i > 0 && isContextWordByte(input[i-1])) {
			i++
			continue
		}
		start := i + 1
		if start >= len(input) {
			break
		}
		var value string
		if input[start] == '"' || input[start] == '\'' {
			quote := input[start]
			j := start + 1
			var b strings.Builder
			for j < len(input) && input[j] != quote {
				if input[j] == '\\' && j+1 < len(input) && (input[j+1] == quote || input[j+1] == '\\') {
					j++
				}
				b.WriteByte(input[j])
				j++
			}
			if j >= len(input) {
				return nil, fmt.Errorf("unterminated quoted context path beginning at byte %d", i)
			}
			value = b.String()
			i = j + 1
			if i < len(input) && input[i] == ':' {
				j = i
				for j < len(input) && !isContextDelimiter(input[j]) {
					j++
				}
				value += input[i:j]
				i = j
			}
		} else {
			j := start
			for j < len(input) && !isContextDelimiter(input[j]) {
				j++
			}
			value = strings.Trim(input[start:j], "`'\"(),;[]{}<>")
			i = j
		}
		if value == "" {
			continue
		}
		ref, ok, err := parseContextReference(value)
		if err != nil {
			return nil, err
		}
		if ok {
			refs = append(refs, ref)
		}
	}
	return refs, nil
}

func parseContextReference(value string) (ContextReference, bool, error) {
	ref := ContextReference{Path: value}
	if match := contextRangeSuffix.FindStringSubmatch(value); match != nil {
		start, err1 := strconv.Atoi(match[2])
		end, err2 := strconv.Atoi(match[3])
		if err1 != nil || err2 != nil || end < start {
			return ContextReference{}, false, fmt.Errorf("invalid line range in @%s", value)
		}
		ref.Path, ref.StartLine, ref.EndLine = match[1], start, end
	}
	if !hasContextFileExtension(ref.Path) {
		return ContextReference{}, false, nil
	}
	return ref, true, nil
}

// LoadPinnedContextRanges reads per-session pins. A missing file means no pins.
func LoadPinnedContextRanges(sessionDir string) ([]PinnedContextRange, error) {
	if strings.TrimSpace(sessionDir) == "" {
		return nil, nil
	}
	data, err := os.ReadFile(filepath.Join(sessionDir, "context_pins.json"))
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read pinned context ranges: %w", err)
	}
	var pins []PinnedContextRange
	if err := json.Unmarshal(data, &pins); err != nil {
		return nil, fmt.Errorf("decode pinned context ranges: %w", err)
	}
	return pins, nil
}

// SavePinnedContextRanges atomically persists per-session pins.
func SavePinnedContextRanges(sessionDir string, pins []PinnedContextRange) error {
	if strings.TrimSpace(sessionDir) == "" {
		return errors.New("cannot persist context pins without a session directory")
	}
	if err := os.MkdirAll(sessionDir, 0700); err != nil {
		return fmt.Errorf("create session directory for context pins: %w", err)
	}
	data, err := json.MarshalIndent(pins, "", "  ")
	if err != nil {
		return err
	}
	path := filepath.Join(sessionDir, "context_pins.json")
	tmp, err := os.CreateTemp(sessionDir, ".context-pins-*.tmp")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	defer os.Remove(tmpName)
	if err := tmp.Chmod(0600); err != nil {
		tmp.Close()
		return err
	}
	if _, err := tmp.Write(data); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmpName, path)
}

// PinContextRange adds or replaces a pin with the same normalized path and range.
func PinContextRange(pins []PinnedContextRange, pin PinnedContextRange) []PinnedContextRange {
	key := contextReferenceKey(pin)
	for i := range pins {
		if contextReferenceKey(pins[i]) == key {
			pins[i] = pin
			return pins
		}
	}
	return append(pins, pin)
}

// UnpinContextRange removes a pin matching the supplied path and optional range.
func UnpinContextRange(pins []PinnedContextRange, ref ContextReference) []PinnedContextRange {
	key := contextReferenceKey(ref)
	out := make([]PinnedContextRange, 0, len(pins))
	for _, pin := range pins {
		if contextReferenceKey(pin) != key {
			out = append(out, pin)
		}
	}
	return out
}

// SelectFileContext selects safe file ranges within an approximate token budget.
// Pins rank first, then explicit @references, then legacy automatic file mentions.
func SelectFileContext(ctx context.Context, workspace, input string, pins []PinnedContextRange, tokenBudget int) (ContextSelection, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return ContextSelection{}, err
	}
	if workspace == "" {
		workspace = "."
	}
	root, err := filepath.Abs(workspace)
	if err != nil {
		return ContextSelection{}, err
	}
	rootReal, err := filepath.EvalSymlinks(root)
	if err != nil {
		return ContextSelection{}, fmt.Errorf("resolve workspace: %w", err)
	}
	explicit, err := ParseContextReferences(input)
	if err != nil {
		return ContextSelection{}, err
	}
	automatic := automaticContextReferences(input)
	items := make([]contextCandidate, 0, len(pins)+len(explicit)+len(automatic))
	for _, p := range pins {
		items = append(items, contextCandidate{ref: p, pinned: true, explicit: true})
	}
	for _, r := range explicit {
		items = append(items, contextCandidate{ref: r, explicit: true})
	}
	for _, r := range automatic {
		items = append(items, contextCandidate{ref: r, legacy: true})
	}
	seen := make(map[string]bool)
	selection := ContextSelection{}
	for _, candidate := range items {
		if err := ctx.Err(); err != nil {
			return ContextSelection{}, err
		}
		key := contextReferenceKey(candidate.ref)
		if seen[key] {
			continue
		}
		seen[key] = true
		if candidate.legacy {
			if resolved, ok := resolveLegacyContextPath(ctx, root, candidate.ref.Path); ok {
				candidate.ref.Path = resolved
			} else {
				continue
			}
		}
		attachment, err := readContextCandidate(ctx, root, rootReal, candidate)
		if err != nil {
			if candidate.pinned || candidate.explicit {
				return ContextSelection{}, err
			}
			continue
		}
		cost := contextAttachmentTokenCost(attachment.Reference, attachment.Content)
		if candidate.pinned || candidate.explicit {
			if tokenBudget >= 0 && selection.EstimatedTokens+cost > tokenBudget {
				return ContextSelection{}, fmt.Errorf("explicit context %s needs about %d tokens; selected attachments would use %d of %d. Raise the context attachment budget or narrow the pinned range", displayContextReference(candidate.ref), cost, selection.EstimatedTokens, tokenBudget)
			}
		} else if tokenBudget >= 0 && selection.EstimatedTokens+cost > tokenBudget {
			continue
		}
		attachment.Pinned = candidate.pinned
		attachment.Explicit = candidate.explicit
		attachment.EstimatedTokens = cost
		selection.EstimatedTokens += cost
		selection.Attachments = append(selection.Attachments, attachment)
	}
	selection.Text = renderContextAttachments(selection.Attachments)
	return selection, nil
}

type contextCandidate struct {
	ref      ContextReference
	pinned   bool
	explicit bool
	legacy   bool
}

func readContextCandidate(ctx context.Context, root, rootReal string, candidate contextCandidate) (ContextAttachment, error) {
	rel := filepath.Clean(filepath.FromSlash(candidate.ref.Path))
	if filepath.IsAbs(rel) || rel == ".." || strings.HasPrefix(rel, ".."+string(filepath.Separator)) {
		return ContextAttachment{}, fmt.Errorf("context path %q is outside the workspace", candidate.ref.Path)
	}
	path := filepath.Join(root, rel)
	real, err := filepath.EvalSymlinks(path)
	if err != nil {
		return ContextAttachment{}, fmt.Errorf("cannot read context path %q: %w", candidate.ref.Path, err)
	}
	if !withinPath(rootReal, real) {
		return ContextAttachment{}, fmt.Errorf("context path %q resolves outside the workspace", candidate.ref.Path)
	}
	info, err := os.Stat(real)
	if err != nil || !info.Mode().IsRegular() {
		return ContextAttachment{}, fmt.Errorf("context path %q is not a readable file", candidate.ref.Path)
	}
	if info.Size() > maxContextFileBytes {
		return ContextAttachment{}, fmt.Errorf("context path %q is %d bytes; context selection scans files up to %d bytes", candidate.ref.Path, info.Size(), maxContextFileBytes)
	}
	if candidate.ref.StartLine == 0 && info.Size() > maxFullContextBytes {
		return ContextAttachment{}, fmt.Errorf("context path %q is %d bytes; use @%s:L1-LN to attach a bounded line range (full file limit %d bytes)", candidate.ref.Path, info.Size(), candidate.ref.Path, maxFullContextBytes)
	}
	if ignoredContextPath(rel) {
		return ContextAttachment{}, fmt.Errorf("context path %q is ignored by Gobot context selection", candidate.ref.Path)
	}
	if ignoredByGit(ctx, root, rel) {
		return ContextAttachment{}, fmt.Errorf("context path %q is ignored by Git", candidate.ref.Path)
	}
	file, err := os.Open(real)
	if err != nil {
		return ContextAttachment{}, fmt.Errorf("read context path %q: %w", candidate.ref.Path, err)
	}
	defer file.Close()
	var data []byte
	buffer := make([]byte, 64*1024)
	for {
		if err := ctx.Err(); err != nil {
			return ContextAttachment{}, err
		}
		n, readErr := file.Read(buffer)
		if n > 0 {
			data = append(data, buffer[:n]...)
			if len(data) > maxContextFileBytes {
				return ContextAttachment{}, fmt.Errorf("context path %q exceeds the %d byte scan limit", candidate.ref.Path, maxContextFileBytes)
			}
		}
		if readErr == io.EOF {
			break
		}
		if readErr != nil {
			return ContextAttachment{}, fmt.Errorf("read context path %q: %w", candidate.ref.Path, readErr)
		}
	}
	if strings.IndexByte(string(data), 0) >= 0 {
		return ContextAttachment{}, fmt.Errorf("context path %q appears to be binary and cannot be attached", candidate.ref.Path)
	}
	if !utf8.Valid(data) {
		return ContextAttachment{}, fmt.Errorf("context path %q is not valid UTF-8 text and cannot be attached", candidate.ref.Path)
	}
	content := string(data)
	if candidate.ref.StartLine > 0 {
		lines := strings.Split(content, "\n")
		if candidate.ref.StartLine > len(lines) {
			return ContextAttachment{}, fmt.Errorf("context range %s starts after the file's %d lines", displayContextReference(candidate.ref), len(lines))
		}
		end := candidate.ref.EndLine
		if end <= 0 || end > len(lines) {
			end = len(lines)
		}
		content = strings.Join(lines[candidate.ref.StartLine-1:end], "\n")
		if len(content) > maxSelectedRangeBytes {
			return ContextAttachment{}, fmt.Errorf("context range %s is %d bytes; narrow the range to at most %d bytes", displayContextReference(candidate.ref), len(content), maxSelectedRangeBytes)
		}
	}
	return ContextAttachment{Reference: candidate.ref, Content: content}, nil
}

func automaticContextReferences(input string) []ContextReference {
	var refs []ContextReference
	// Strip markup only while discovering path tokens. File contents and attached
	// code are never passed through this path parser.
	pathText := xmlTagRe.ReplaceAllString(input, " ")
	for _, word := range strings.Fields(pathText) {
		word = strings.Trim(word, "`'\"(),;[]{}<>")
		if openParen := strings.LastIndex(word, "("); openParen >= 0 {
			word = word[openParen+1:]
		}
		if colon := strings.LastIndex(word, ":"); colon >= 0 && colon+1 < len(word) {
			digits := true
			for _, r := range word[colon+1:] {
				if r < '0' || r > '9' {
					digits = false
					break
				}
			}
			if digits {
				word = word[:colon]
			}
		}
		if strings.HasPrefix(word, "@") {
			continue
		}
		if match := contextRangeSuffix.FindStringSubmatch(word); match != nil {
			word = match[1]
		}
		if hasContextFileExtension(word) {
			refs = append(refs, ContextReference{Path: word})
		}
	}
	return refs
}

func resolveLegacyContextPath(ctx context.Context, root, requested string) (string, bool) {
	clean := filepath.ToSlash(filepath.Clean(filepath.FromSlash(requested)))
	if clean == "." || clean == "" || filepath.IsAbs(clean) || strings.HasPrefix(clean, "../") {
		return "", false
	}
	if info, err := os.Stat(filepath.Join(root, filepath.FromSlash(clean))); err == nil && info.Mode().IsRegular() {
		return clean, true
	}
	match := ""
	ambiguous := false
	_ = filepath.WalkDir(root, func(path string, entry os.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if entry.IsDir() {
			if path != root && shouldSkipDir(entry.Name()) {
				return filepath.SkipDir
			}
			return nil
		}
		rel, err := filepath.Rel(root, path)
		if err != nil {
			return nil
		}
		relSlash := filepath.ToSlash(rel)
		if strings.EqualFold(entry.Name(), filepath.Base(clean)) && (strings.HasPrefix(clean, "..") == false) && (strings.HasSuffix(relSlash, clean) || !strings.Contains(clean, "/")) {
			if match != "" && match != relSlash {
				ambiguous = true
				return filepath.SkipAll
			}
			match = relSlash
		}
		return nil
	})
	if ambiguous || match == "" {
		return "", false
	}
	return match, true
}

func hasContextFileExtension(path string) bool {
	switch strings.ToLower(filepath.Ext(path)) {
	case ".go", ".md", ".json", ".yaml", ".yml", ".toml", ".ts", ".js", ".py", ".java", ".rs", ".sql", ".sh", ".txt", ".html", ".css", ".xml", ".c", ".h", ".cpp", ".hpp", ".swift", ".kt", ".rb", ".php", ".proto":
		return true
	default:
		return false
	}
}

func ignoredContextPath(path string) bool {
	for _, part := range strings.Split(filepath.ToSlash(path), "/") {
		if shouldSkipDir(part) {
			return true
		}
	}
	return false
}

func ignoredByGit(ctx context.Context, root, rel string) bool {
	cmd := exec.CommandContext(ctx, "git", "check-ignore", "--quiet", "--", rel)
	cmd.Dir = root
	if err := cmd.Run(); err == nil {
		return true
	}
	return false
}

func withinPath(root, target string) bool {
	rel, err := filepath.Rel(root, target)
	return err == nil && rel != ".." && !strings.HasPrefix(rel, ".."+string(filepath.Separator))
}

func estimateContextTokens(text string) int {
	if text == "" {
		return 0
	}
	return int((float64(len(text)) / 3.5) + 0.999999)
}

func renderContextAttachments(attachments []ContextAttachment) string {
	var b strings.Builder
	for _, a := range attachments {
		fmt.Fprintf(&b, "\n\n[ATTACHED FILE CONTEXT: %s]: [about %d tokens]\n```\n%s\n```", displayContextReference(a.Reference), a.EstimatedTokens, a.Content)
	}
	return b.String()
}

func contextAttachmentTokenCost(ref ContextReference, content string) int {
	cost := estimateContextTokens(fmt.Sprintf("\n\n[ATTACHED FILE CONTEXT: %s]: [about 0 tokens]\n```\n%s\n```", displayContextReference(ref), content))
	for i := 0; i < 3; i++ {
		next := estimateContextTokens(fmt.Sprintf("\n\n[ATTACHED FILE CONTEXT: %s]: [about %d tokens]\n```\n%s\n```", displayContextReference(ref), cost, content))
		if next == cost {
			break
		}
		cost = next
	}
	return cost
}

func contextReferenceKey(ref ContextReference) string {
	return filepath.ToSlash(filepath.Clean(ref.Path)) + ":" + strconv.Itoa(ref.StartLine) + "-" + strconv.Itoa(ref.EndLine)
}

func displayContextReference(ref ContextReference) string {
	if ref.StartLine > 0 {
		end := ref.EndLine
		if end <= 0 {
			end = ref.StartLine
		}
		return fmt.Sprintf("%s:L%d-L%d", ref.Path, ref.StartLine, end)
	}
	return ref.Path
}

func isContextWordByte(b byte) bool {
	return b == '_' || b == '-' || b == '.' || b == '/' || b == '\\' || (b >= '0' && b <= '9') || (b >= 'A' && b <= 'Z') || (b >= 'a' && b <= 'z')
}

func isContextDelimiter(b byte) bool {
	return b == ' ' || b == '\t' || b == '\n' || b == '\r' || b == ',' || b == ';' || b == ')' || b == ']' || b == '}' || b == '<' || b == '>'
}

// SortContextAttachmentsByPath returns a stable copy ordered by workspace path.
func SortContextAttachmentsByPath(attachments []ContextAttachment) []ContextAttachment {
	result := append([]ContextAttachment(nil), attachments...)
	sort.SliceStable(result, func(i, j int) bool { return result[i].Reference.Path < result[j].Reference.Path })
	return result
}
