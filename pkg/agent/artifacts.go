package agent

import (
	"crypto/rand"
	"encoding/hex"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

var artifactPartRE = regexp.MustCompile(`[^a-zA-Z0-9_-]+`)

// ArtifactMetadata identifies an immutable tool output stored in a session.
type ArtifactMetadata struct {
	ID string `json:"id"`
	// Handle is the short, session-scoped, fork-stable reference shown to the
	// model (e.g. "H-1a2b3c4d5e6f7a8b"). It is the artifact file stem, so it
	// survives a session fork (forks copy the immutable .txt files and keep
	// their IDs) and resolves directly through the same validation path as a
	// legacy full tool-call ID.
	Handle    string     `json:"handle"`
	CallID    string     `json:"call_id"`
	Path      string     `json:"path"`
	ToolName  string     `json:"tool_name"`
	Status    ToolStatus `json:"status"`
	SizeBytes int64      `json:"size_bytes"`
	CreatedAt time.Time  `json:"created_at"`
	// VerifiedQuotes are the reduced error lines that the deterministic verifier
	// confirmed are verbatim substrings of the archived bytes. They are the
	// reducer receipt's provenance; the receipt text itself lives in canonical
	// history (and so survives a fork), while this records which lines were checked.
	VerifiedQuotes []string `json:"verified_quotes,omitempty"`
}

// ArtifactStore writes each tool result to a unique file under <session>/artifacts.
type ArtifactStore struct {
	dir string
}

func NewArtifactStore(sessionDir string) (*ArtifactStore, error) {
	if strings.TrimSpace(sessionDir) == "" {
		return nil, errors.New("session directory is unavailable")
	}
	dir := filepath.Join(sessionDir, "artifacts")
	if err := os.MkdirAll(dir, 0700); err != nil {
		return nil, fmt.Errorf("create artifact directory: %w", err)
	}
	return &ArtifactStore{dir: dir}, nil
}

func (s *ArtifactStore) Save(callID, toolName string, status ToolStatus, output []byte) (ArtifactMetadata, error) {
	if s == nil || s.dir == "" {
		return ArtifactMetadata{}, errors.New("artifact store is unavailable")
	}
	callPart := sanitizeArtifactPart(callID, "call")
	for attempt := 0; attempt < 5; attempt++ {
		var nonce [8]byte
		if _, err := rand.Read(nonce[:]); err != nil {
			return ArtifactMetadata{}, fmt.Errorf("generate artifact id: %w", err)
		}
		// The artifact ID doubles as the short handle: opaque, bounded,
		// path-safe, and copied verbatim by a fork. Provenance (tool name and
		// sanitized call id) lives in the metadata, not in the file stem.
		id := "H-" + hex.EncodeToString(nonce[:])
		path := filepath.Join(s.dir, id+".txt")
		file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
		if errors.Is(err, os.ErrExist) {
			continue
		}
		if err != nil {
			return ArtifactMetadata{}, fmt.Errorf("create artifact: %w", err)
		}
		if _, err = file.Write(output); err == nil {
			err = file.Sync()
		}
		closeErr := file.Close()
		if err == nil {
			err = closeErr
		}
		if err != nil {
			_ = os.Remove(path)
			return ArtifactMetadata{}, fmt.Errorf("persist artifact: %w", err)
		}
		return ArtifactMetadata{
			ID: id, Handle: id, CallID: callPart, ToolName: toolName,
			Path:   filepath.ToSlash(filepath.Join("artifacts", id+".txt")),
			Status: status, SizeBytes: int64(len(output)), CreatedAt: time.Now().UTC(),
		}, nil
	}
	return ArtifactMetadata{}, errors.New("could not allocate unique artifact id")
}

func sanitizeArtifactPart(value, fallback string) string {
	value = artifactPartRE.ReplaceAllString(value, "-")
	value = strings.Trim(value, "-_ ")
	if value == "" {
		value = fallback
	}
	if len(value) > 40 {
		value = value[:40]
	}
	return value
}

// Open resolves an artifact ID and confirms that it is a regular file confined to this store.
func (s *ArtifactStore) Open(id string) (*os.File, os.FileInfo, error) {
	if s == nil || !validArtifactID(id) {
		return nil, nil, errors.New("invalid artifact id")
	}
	root, err := filepath.EvalSymlinks(s.dir)
	if err != nil {
		return nil, nil, fmt.Errorf("resolve artifact directory: %w", err)
	}
	path := filepath.Join(s.dir, id+".txt")
	resolved, err := filepath.EvalSymlinks(path)
	if err != nil {
		return nil, nil, fmt.Errorf("resolve artifact: %w", err)
	}
	rel, err := filepath.Rel(root, resolved)
	if err != nil || rel == ".." || strings.HasPrefix(rel, ".."+string(os.PathSeparator)) || filepath.IsAbs(rel) {
		return nil, nil, errors.New("artifact path escapes the artifact directory")
	}
	info, err := os.Lstat(path)
	if err != nil {
		return nil, nil, err
	}
	if !info.Mode().IsRegular() || info.Mode()&os.ModeSymlink != 0 {
		return nil, nil, errors.New("artifact is not a regular file")
	}
	file, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	openedInfo, err := file.Stat()
	if err != nil {
		file.Close()
		return nil, nil, err
	}
	if !os.SameFile(info, openedInfo) {
		file.Close()
		return nil, nil, errors.New("artifact changed while opening")
	}
	return file, openedInfo, nil
}

func validArtifactID(id string) bool {
	if id == "" || len(id) > 160 || strings.Contains(id, "..") {
		return false
	}
	for _, r := range id {
		if !(r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' || r == '_' || r == '-') {
			return false
		}
	}
	return true
}
