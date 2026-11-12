package agent

import (
	"io"
	"sync"
	"unicode/utf8"

	"gobot/pkg/types"
)

const (
	// observationGraceRequests is how many model requests receive the full
	// archived output before the harness swaps to the bounded preview + handle.
	observationGraceRequests = 2
	// observationFullInjectCeiling bounds how much archived output is re-injected
	// into a request during the grace window, so an absurdly large artifact
	// cannot blow the model window; larger artifacts skip the grace and send the
	// preview immediately.
	observationFullInjectCeiling = 128 << 10
)

type observationEntry struct {
	handle     string
	artifactID string
	sizeBytes  int64
	requests   int
}

// ObservationState tracks, per session, how many model requests have already
// consumed each archived tool result so the harness can deliver the full output
// briefly and then swap to the bounded head/tail preview. It is shared by every
// loop of a session through the LoopContext pointer, so it survives loop copies.
// Canonical history is never mutated: the substitution happens on a request copy.
type ObservationState struct {
	mu         sync.Mutex
	sessionDir string
	entries    map[string]*observationEntry
}

func NewObservationState(sessionDir string) *ObservationState {
	return &ObservationState{sessionDir: sessionDir, entries: map[string]*observationEntry{}}
}

// Register records an archived result keyed by its originating tool-call ID.
func (s *ObservationState) Register(callID, handle, artifactID string, sizeBytes int64) {
	if s == nil || callID == "" || artifactID == "" {
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.entries == nil {
		s.entries = map[string]*observationEntry{}
	}
	s.entries[callID] = &observationEntry{handle: handle, artifactID: artifactID, sizeBytes: sizeBytes}
}

// Apply advances the per-result request count and returns the messages to send.
// Within the two-request grace window it substitutes the archived full output
// for the bounded preview so the model sees the complete result while it is
// fresh; once the window closes the canonical preview is sent unchanged and the
// entry is dropped. The canonical slice is copied only when a substitution is
// needed, so a request with nothing to inject shares the original slice.
func (s *ObservationState) Apply(messages []types.Message) []types.Message {
	if s == nil {
		return messages
	}
	s.mu.Lock()
	if len(s.entries) == 0 {
		s.mu.Unlock()
		return messages
	}
	// Advance counts for results present in this request and decide injections.
	type inject struct {
		idx        int
		artifactID string
	}
	var injects []inject
	var copied []types.Message
	for i := range messages {
		if messages[i].Role != "tool" {
			continue
		}
		entry, ok := s.entries[messages[i].ToolCallID]
		if !ok {
			continue
		}
		entry.requests++
		if entry.requests <= observationGraceRequests && entry.sizeBytes <= observationFullInjectCeiling {
			if copied == nil {
				copied = append([]types.Message(nil), messages...)
			}
			injects = append(injects, inject{idx: i, artifactID: entry.artifactID})
		}
	}
	// Drop entries whose grace has closed.
	for id, entry := range s.entries {
		if entry.requests > observationGraceRequests {
			delete(s.entries, id)
		}
	}
	s.mu.Unlock()

	if copied == nil {
		return messages
	}
	store, err := NewArtifactStore(s.sessionDir)
	if err != nil {
		return messages
	}
	for _, inj := range injects {
		full, ok := readArtifactFull(store, inj.artifactID)
		if ok {
			copied[inj.idx].Content = full
		}
	}
	return copied
}

// readArtifactFull reads the archived original byte-for-byte up to the inject
// ceiling. It returns ok=false (leave the preview in place) on any read error.
func readArtifactFull(store *ArtifactStore, id string) (string, bool) {
	file, _, err := store.Open(id)
	if err != nil {
		return "", false
	}
	defer file.Close()
	data, err := io.ReadAll(io.LimitReader(file, observationFullInjectCeiling+1))
	if err != nil || len(data) > observationFullInjectCeiling {
		return "", false
	}
	if !utf8.Valid(data) {
		return "", false
	}
	return string(data), true
}
