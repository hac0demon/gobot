package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
)

// EditAndVerifyTool fuses an apply_patch edit with a verification command so an
// edit immediately followed by a build/test completes in a single model round
// trip and returns both outcomes. The edit half reuses apply_patch (preflight,
// workspace containment, symlink refusal); the verification half runs through the
// normal run_terminal_command registry entry, inheriting its sandbox and
// timeouts. The composite is dangerous: the security guard authorizes the whole
// action once and headless runs fail closed when no approval is available. It is
// deliberately NOT named "fusion" to avoid conflating it with the multi-model
// Fusion orchestrator.
//
// Hook precedence: the fused verification command replaces the after_edit hook for
// this tool. edit_and_verify is not a file-edit tool name, so the loop does not
// capture a checkpoint or run after_edit for it; the explicit command is the
// check, and a failing command is returned as a tool error, never as completion.
type EditAndVerifyTool struct {
	Registry *Registry
}

func (t *EditAndVerifyTool) Name() string      { return "edit_and_verify" }
func (t *EditAndVerifyTool) IsDangerous() bool { return true }

func (t *EditAndVerifyTool) Definition() ToolDefinition {
	return ToolDefinition{Type: "function", Function: FunctionDef{
		Name:        t.Name(),
		Description: "Apply an apply_patch edit and then run a verification command in one call, returning both outcomes. Use for an edit immediately followed by a build/test so the result is seen without an extra round trip. The command runs only if the edit succeeds; a failing command is reported as a tool failure, not completion.",
		Parameters: json.RawMessage(`{"type":"object","properties":{
			"files": {"type":"array","description":"apply_patch files payload (same schema as apply_patch).","items":{"type":"object"}},
			"command": {"type":"string","description":"Verification command to run after the edit succeeds."}
		},"required":["files","command"]}`),
	}}
}

func (t *EditAndVerifyTool) Execute(ctx context.Context, raw json.RawMessage) (string, error) {
	if t.Registry == nil {
		return "", fmt.Errorf("edit_and_verify requires the tool registry")
	}
	var args struct {
		Files   json.RawMessage `json:"files"`
		Command string          `json:"command"`
	}
	if err := json.Unmarshal(raw, &args); err != nil {
		return "", fmt.Errorf("invalid edit_and_verify arguments: %w", err)
	}
	if len(args.Files) == 0 || strings.TrimSpace(args.Command) == "" {
		return "", fmt.Errorf("edit_and_verify requires both a non-empty 'files' patch and a 'command'")
	}
	if err := ctx.Err(); err != nil {
		return "", err
	}

	patchArgs, err := json.Marshal(map[string]json.RawMessage{"files": args.Files})
	if err != nil {
		return "", fmt.Errorf("encode apply_patch payload: %w", err)
	}
	editResult, editErr := t.Registry.Execute(ctx, "apply_patch", patchArgs)
	if editErr != nil {
		// The edit half failed or was canceled: do not run the command. One tool
		// result still pairs with the single assistant tool_call, so canonical
		// history stays intact.
		return editResult, editErr
	}
	if err := ctx.Err(); err != nil {
		return editResult, fmt.Errorf("edit applied but verification canceled before it ran: %w", err)
	}

	cmdArgs, err := json.Marshal(map[string]string{"command": args.Command})
	if err != nil {
		return editResult, fmt.Errorf("encode verification command: %w", err)
	}
	verifyResult, verifyErr := t.Registry.Execute(ctx, "run_terminal_command", cmdArgs)
	combined := "=== EDIT ===\n" + strings.TrimSpace(editResult) + "\n\n=== VERIFY ===\n" + strings.TrimSpace(verifyResult)
	if verifyErr != nil {
		return combined, verifyErr
	}
	return combined, nil
}
