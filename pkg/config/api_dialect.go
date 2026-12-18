package config

import (
	"fmt"
	"os"
	"strings"
)

// Model API dialects are explicit: Gobot never infers a wire protocol from a
// response body. "openai" is the default OpenAI-compatible chat-completions
// route; "anthropic" speaks the Anthropic Messages protocol.
const (
	DialectOpenAI    = "openai"
	DialectAnthropic = "anthropic"

	// ModelDialectEnv overrides models.json "dialect" for the main model. An
	// explicit CLI flag still wins over the environment.
	ModelDialectEnv = "GOBOT_MODEL_DIALECT"
)

// NormalizeDialect accepts only the two supported dialects and treats an empty
// value as the OpenAI-compatible default.
func NormalizeDialect(value string) (string, error) {
	switch strings.ToLower(strings.TrimSpace(value)) {
	case "", DialectOpenAI:
		return DialectOpenAI, nil
	case DialectAnthropic:
		return DialectAnthropic, nil
	default:
		return "", fmt.Errorf("dialect must be %q or %q, got %q", DialectOpenAI, DialectAnthropic, value)
	}
}

// ResolveDialect applies precedence flag > GOBOT_MODEL_DIALECT > models.json
// "dialect" > OpenAI-compatible default, so an explicit run cannot be silently
// redirected by a stale config file.
func ResolveDialect(flagValue string, cfg *ModelsConfig) (string, error) {
	if strings.TrimSpace(flagValue) != "" {
		return NormalizeDialect(flagValue)
	}
	if env := strings.TrimSpace(os.Getenv(ModelDialectEnv)); env != "" {
		return NormalizeDialect(env)
	}
	if cfg != nil && strings.TrimSpace(cfg.Dialect) != "" {
		return NormalizeDialect(cfg.Dialect)
	}
	return DialectOpenAI, nil
}

// normalizeDialect validates the persisted dialect and stores its canonical
// spelling so callers never need to re-parse user input.
func normalizeDialect(cfg *ModelsConfig) error {
	dialect, err := NormalizeDialect(cfg.Dialect)
	if err != nil {
		return fmt.Errorf("models.json \"dialect\": %w", err)
	}
	cfg.Dialect = dialect
	return nil
}
