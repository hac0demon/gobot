package config

import (
	"testing"
)

func TestResolveDialectPrecedence(t *testing.T) {
	cfg := &ModelsConfig{Dialect: DialectAnthropic}
	if got, err := ResolveDialect("", cfg); err != nil || got != DialectAnthropic {
		t.Fatalf("config dialect: %q %v", got, err)
	}
	t.Setenv(ModelDialectEnv, DialectOpenAI)
	if got, err := ResolveDialect("", cfg); err != nil || got != DialectOpenAI {
		t.Fatalf("env should override config: %q %v", got, err)
	}
	if got, err := ResolveDialect(DialectAnthropic, cfg); err != nil || got != DialectAnthropic {
		t.Fatalf("explicit flag should override env and config: %q %v", got, err)
	}
	if got, err := ResolveDialect("", &ModelsConfig{}); err != nil || got != DialectOpenAI {
		t.Fatalf("default dialect: %q %v", got, err)
	}
}

func TestNormalizeDialectRejectsUnknownProtocol(t *testing.T) {
	if _, err := NormalizeDialect("bedrock"); err == nil {
		t.Fatal("unknown dialect should be rejected")
	}
	if got, err := NormalizeDialect(" ANTHROPIC "); err != nil || got != DialectAnthropic {
		t.Fatalf("normalized dialect: %q %v", got, err)
	}
}

func TestNormalizeDialectPersistsCanonicalValue(t *testing.T) {
	cfg := &ModelsConfig{Dialect: "Anthropic"}
	if err := normalizeDialect(cfg); err != nil {
		t.Fatalf("normalizeDialect: %v", err)
	}
	if cfg.Dialect != DialectAnthropic {
		t.Fatalf("persisted dialect: %q", cfg.Dialect)
	}
}
