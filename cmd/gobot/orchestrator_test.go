package main

import "testing"

func TestOrchestratorRequested(t *testing.T) {
	if orchestratorRequested(true) {
		// explicit flag wins even with no environment value
	} else {
		t.Fatal("explicit flag must enable orchestrator mode")
	}
	for _, value := range []string{"1", "on", "TRUE", "yes"} {
		t.Setenv(OrchestratorEnv, value)
		if !orchestratorRequested(false) {
			t.Fatalf("%s=%q should enable orchestrator mode", OrchestratorEnv, value)
		}
	}
	for _, value := range []string{"", "0", "off", "no", "maybe"} {
		t.Setenv(OrchestratorEnv, value)
		if orchestratorRequested(false) {
			t.Fatalf("%s=%q should not enable orchestrator mode", OrchestratorEnv, value)
		}
	}
}
