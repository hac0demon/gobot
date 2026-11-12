package agent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// UserPromptSubmit fires when the user submits a prompt, before the model sees
// it. The config, stdin JSON and stdout envelope follow the Claude Code /
// Codex common denominator so scripts written for either work unchanged.

// UserPromptResult is the aggregated outcome of every UserPromptSubmit hook.
type UserPromptResult struct {
	// Blocked is true when a hook refused the prompt (exit code 2 or
	// "continue": false). The caller must not submit the prompt.
	Blocked bool
	// BlockReason explains a blocked prompt (stderr, systemMessage or stopReason).
	BlockReason string
	// SystemMessage is user-displayable text a hook asked to surface.
	SystemMessage string
	// AdditionalContext is injected into the prompt context (Claude Code adds
	// UserPromptSubmit stdout to the context).
	AdditionalContext string
}

type userPromptStdin struct {
	SessionID      string `json:"session_id"`
	TranscriptPath string `json:"transcript_path"`
	CWD            string `json:"cwd"`
	HookEventName  string `json:"hook_event_name"`
	Prompt         string `json:"prompt"`
}

// hookOutputEnvelope is the shared stdout response envelope. continue is a Go
// keyword, so the field is named Continue with the JSON tag "continue".
type hookOutputEnvelope struct {
	Continue          *bool  `json:"continue"`
	StopReason        string `json:"stopReason"`
	SystemMessage     string `json:"systemMessage"`
	AdditionalContext string `json:"additionalContext"`
}

// RunUserPromptSubmit runs every configured user_prompt_submit hook with the
// prompt on stdin and aggregates their context/blocking decisions. A hook that
// cannot be authorized or run returns an error so the caller fails closed.
func (h *HookRunner) RunUserPromptSubmit(ctx context.Context, prompt, sessionID string) (UserPromptResult, error) {
	result := UserPromptResult{}
	if h == nil {
		return result, nil
	}
	if err := h.load(); err != nil {
		return result, err
	}
	matching := 0
	for _, hook := range h.config.Hooks {
		if hook.Event == "user_prompt_submit" {
			matching++
		}
	}
	if matching == 0 {
		return result, nil
	}
	payload, err := json.Marshal(userPromptStdin{
		SessionID:      sessionID,
		TranscriptPath: "",
		CWD:            h.ProjectDir,
		HookEventName:  "UserPromptSubmit",
		Prompt:         prompt,
	})
	if err != nil {
		return result, fmt.Errorf("encode UserPromptSubmit stdin: %w", err)
	}
	for _, hook := range h.config.Hooks {
		if hook.Event != "user_prompt_submit" {
			continue
		}
		stdout, stderr, record, runErr := h.execHook(ctx, hook, payload)
		if runErr != nil {
			return result, fmt.Errorf("user_prompt_submit hook %q failed (exit %d, cwd %q): %w", hook.Command[0], record.ExitCode, record.CWD, runErr)
		}
		env, isJSON := parseHookEnvelope(stdout)
		if record.ExitCode == 2 {
			result.Blocked = true
			result.BlockReason = firstNonEmpty(stderr, env.SystemMessage, env.StopReason, "prompt blocked by UserPromptSubmit hook")
			return result, nil
		}
		if env.Continue != nil && !*env.Continue {
			result.Blocked = true
			result.BlockReason = firstNonEmpty(env.StopReason, env.SystemMessage, strings.TrimSpace(stderr), "prompt blocked by UserPromptSubmit hook")
			return result, nil
		}
		if env.SystemMessage != "" {
			result.SystemMessage = appendLine(result.SystemMessage, env.SystemMessage)
		}
		if env.AdditionalContext != "" {
			result.AdditionalContext = appendLine(result.AdditionalContext, env.AdditionalContext)
		} else if !isJSON {
			if trimmed := strings.TrimSpace(stdout); trimmed != "" {
				result.AdditionalContext = appendLine(result.AdditionalContext, trimmed)
			}
		}
	}
	return result, nil
}

func parseHookEnvelope(stdout string) (hookOutputEnvelope, bool) {
	trimmed := strings.TrimSpace(stdout)
	if trimmed == "" || trimmed[0] != '{' {
		return hookOutputEnvelope{}, false
	}
	var env hookOutputEnvelope
	if err := json.Unmarshal([]byte(trimmed), &env); err != nil {
		return hookOutputEnvelope{}, false
	}
	return env, true
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

func appendLine(existing, next string) string {
	if strings.TrimSpace(existing) == "" {
		return next
	}
	return existing + "\n" + next
}

// --- configuration parsing -------------------------------------------------

// parseHookConfigBytes accepts both the flat array form ({"hooks":[...]}) and
// the Claude Code / Codex nested form ({"hooks":{"UserPromptSubmit":[{"hooks":
// [{"type":"command","command":"...","timeout":300}]}]}}), normalizing to argv.
func parseHookConfigBytes(b []byte) ([]HookDefinition, error) {
	var probe struct {
		Hooks json.RawMessage `json:"hooks"`
	}
	if err := json.Unmarshal(b, &probe); err != nil {
		return nil, err
	}
	raw := bytes.TrimSpace(probe.Hooks)
	if len(raw) == 0 || string(raw) == "null" {
		return nil, nil
	}
	switch raw[0] {
	case '[':
		var legacy []HookDefinition
		if err := json.Unmarshal(raw, &legacy); err != nil {
			return nil, err
		}
		for i := range legacy {
			legacy[i].Event = normalizeHookEvent(legacy[i].Event)
		}
		return legacy, nil
	case '{':
		var nested map[string][]rawHookGroup
		if err := json.Unmarshal(raw, &nested); err != nil {
			return nil, err
		}
		var defs []HookDefinition
		for event, groups := range nested {
			name := normalizeHookEvent(event)
			for _, group := range groups {
				for _, entry := range group.Hooks {
					if entry.Type != "" && entry.Type != "command" {
						return nil, fmt.Errorf("hook %s has unsupported type %q", name, entry.Type)
					}
					argv, err := parseHookCommand(entry.Command)
					if err != nil {
						return nil, fmt.Errorf("hook %s: %w", name, err)
					}
					defs = append(defs, HookDefinition{Event: name, Command: argv, TimeoutSeconds: hookTimeoutSeconds(entry.Timeout)})
				}
			}
		}
		return defs, nil
	default:
		return nil, fmt.Errorf("hooks must be an array or an object")
	}
}

type rawHookGroup struct {
	Matcher string         `json:"matcher,omitempty"`
	Hooks   []rawHookEntry `json:"hooks"`
}

type rawHookEntry struct {
	Type    string   `json:"type"`
	Command string   `json:"command"`
	Timeout *float64 `json:"timeout,omitempty"`
}

func hookTimeoutSeconds(timeout *float64) int {
	if timeout == nil || *timeout <= 0 {
		return 0
	}
	return int(*timeout)
}

func normalizeHookEvent(raw string) string {
	switch strings.ToLower(strings.TrimSpace(raw)) {
	case "after_edit", "afteredit":
		return "after_edit"
	case "before_complete", "beforecomplete":
		return "before_complete"
	case "user_prompt_submit", "userpromptsubmit":
		return "user_prompt_submit"
	default:
		return strings.ToLower(strings.TrimSpace(raw))
	}
}

func isSupportedHookEvent(event string) bool {
	switch event {
	case "after_edit", "before_complete", "user_prompt_submit":
		return true
	default:
		return false
	}
}

// parseHookCommand turns a Claude/Codex command string into an argv array. It
// honors quoting and expands a leading ~, but rejects shell metacharacters so a
// command never runs through a shell (the repo's security invariant).
func parseHookCommand(command string) ([]string, error) {
	trimmed := strings.TrimSpace(command)
	if trimmed == "" {
		return nil, fmt.Errorf("empty command")
	}
	if strings.ContainsAny(trimmed, ";|&<>`$()\n") {
		return nil, fmt.Errorf("command uses shell metacharacters; supply a plain program and arguments")
	}
	tokens, err := shellSplit(trimmed)
	if err != nil {
		return nil, err
	}
	if len(tokens) == 0 {
		return nil, fmt.Errorf("empty command")
	}
	for i := range tokens {
		tokens[i] = expandHomePath(tokens[i])
	}
	return tokens, nil
}

func expandHomePath(token string) string {
	if token == "~" || strings.HasPrefix(token, "~/") {
		if home, err := os.UserHomeDir(); err == nil && home != "" {
			if token == "~" {
				return home
			}
			return filepath.Join(home, token[2:])
		}
	}
	return token
}

// shellSplit tokenizes on unquoted whitespace, honoring single/double quotes
// and backslash escapes. It never interprets shell operators (already rejected).
func shellSplit(s string) ([]string, error) {
	var tokens []string
	var cur strings.Builder
	inSingle, inDouble, has := false, false, false
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case c == '\\' && !inSingle:
			if i+1 < len(s) {
				i++
				cur.WriteByte(s[i])
				has = true
			} else {
				return nil, fmt.Errorf("trailing backslash in command")
			}
		case c == '\'' && !inDouble:
			inSingle = !inSingle
			has = true
		case c == '"' && !inSingle:
			inDouble = !inDouble
			has = true
		case (c == ' ' || c == '\t') && !inSingle && !inDouble:
			if has {
				tokens = append(tokens, cur.String())
				cur.Reset()
				has = false
			}
		default:
			cur.WriteByte(c)
			has = true
		}
	}
	if inSingle || inDouble {
		return nil, fmt.Errorf("unbalanced quote in command")
	}
	if has {
		tokens = append(tokens, cur.String())
	}
	return tokens, nil
}
