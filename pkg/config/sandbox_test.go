package config

import "testing"

func TestResolveShellSandboxConfigIsOptIn(t *testing.T) {
	t.Setenv("GOBOT_SANDBOX", "")
	if _, err := ResolveShellSandboxConfig(false, false); err == nil {
		t.Fatal("empty environment value should fail closed")
	}
	t.Setenv("GOBOT_SANDBOX", "0")
	cfg, err := ResolveShellSandboxConfig(false, false)
	if err != nil || cfg.Enabled {
		t.Fatalf("disabled config = (%+v, %v), want disabled", cfg, err)
	}
	t.Setenv("GOBOT_SANDBOX", "1")
	cfg, err = ResolveShellSandboxConfig(false, false)
	if err != nil || !cfg.Enabled {
		t.Fatalf("environment opt-in = (%+v, %v), want enabled", cfg, err)
	}
	if cfg.NetworkDisabled || cfg.AllowGitMetadata || cfg.AllowGobotMetadata {
		t.Fatalf("sandbox defaults should allow network and deny metadata: %+v", cfg)
	}
}

func TestResolveShellSandboxConfigRejectsInvalidEnvironmentValue(t *testing.T) {
	for _, value := range []string{"true", "yes", "2", "1x"} {
		t.Run(value, func(t *testing.T) {
			t.Setenv("GOBOT_SANDBOX", value)
			if _, err := ResolveShellSandboxConfig(false, false); err == nil {
				t.Fatalf("ResolveShellSandboxConfig(%q) accepted invalid value", value)
			}
		})
	}
	for _, value := range []string{"true", "yes", "2", "1x"} {
		t.Run("network_"+value, func(t *testing.T) {
			t.Setenv("GOBOT_SANDBOX", "1")
			t.Setenv("GOBOT_SANDBOX_NO_NETWORK", value)
			if _, err := ResolveShellSandboxConfig(false, false); err == nil {
				t.Fatalf("ResolveShellSandboxConfig network value %q accepted invalid value", value)
			}
		})
	}
}

func TestResolveShellSandboxConfigFlags(t *testing.T) {
	t.Setenv("GOBOT_SANDBOX", "0")
	t.Setenv("GOBOT_SANDBOX_NO_NETWORK", "0")
	cfg, err := ResolveShellSandboxConfig(true, false)
	if err != nil || !cfg.Enabled {
		t.Fatalf("CLI opt-in = (%+v, %v), want enabled", cfg, err)
	}
	if cfg.NetworkDisabled {
		t.Fatalf("network should be enabled by default: %+v", cfg)
	}
	cfg, err = ResolveShellSandboxConfig(true, true)
	if err != nil || !cfg.Enabled || !cfg.NetworkDisabled {
		t.Fatalf("no-network option = (%+v, %v), want enabled with network disabled", cfg, err)
	}
	cfg, err = ResolveShellSandboxConfig(false, true)
	if err != nil || !cfg.Enabled || !cfg.NetworkDisabled {
		t.Fatalf("no-network option without --sandbox = (%+v, %v), want enabled with network disabled", cfg, err)
	}
	t.Setenv("GOBOT_SANDBOX", "0")
	t.Setenv("GOBOT_SANDBOX_NO_NETWORK", "1")
	cfg, err = ResolveShellSandboxConfig(false, false)
	if err != nil || !cfg.Enabled || !cfg.NetworkDisabled {
		t.Fatalf("no-network environment without sandbox opt-in = (%+v, %v), want enabled with network disabled", cfg, err)
	}
}
