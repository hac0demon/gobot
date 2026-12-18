package agent

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"

	"gobot/pkg/types"
)

// SessionPrefixFingerprint is a digest of the request prefix Gobot relies on for
// provider prompt caching: model identity, leading system/developer instructions,
// and the tool schema. A changed fingerprint means the warm prefix cannot be
// reused; compaction, a prompt edit, or a tool-profile switch all change it.
type SessionPrefixFingerprint struct {
	Fingerprint string
	SystemBytes int
	ToolBytes   int
}

// FingerprintSessionPrefix hashes only the stable prefix, not conversation tail,
// so appending a user turn does not look like a cache-destroying change.
func FingerprintSessionPrefix(model string, messages []types.Message, tools any) SessionPrefixFingerprint {
	hash := sha256.New()
	hash.Write([]byte(model))
	hash.Write([]byte{0})
	systemBytes := 0
	for _, msg := range messages {
		if msg.Role != "system" && msg.Role != "developer" {
			break
		}
		hash.Write([]byte(msg.Role))
		hash.Write([]byte{0})
		hash.Write([]byte(msg.Content))
		hash.Write([]byte{0})
		systemBytes += len(msg.Content)
	}
	toolBytes := 0
	if tools != nil {
		if encoded, err := json.Marshal(tools); err == nil {
			hash.Write(encoded)
			toolBytes = len(encoded)
		}
	}
	sum := hash.Sum(nil)
	return SessionPrefixFingerprint{
		Fingerprint: hex.EncodeToString(sum[:8]),
		SystemBytes: systemBytes,
		ToolBytes:   toolBytes,
	}
}
