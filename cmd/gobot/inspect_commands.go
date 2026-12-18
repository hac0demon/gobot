package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"strings"
	"time"
	"unicode/utf8"

	"gobot/pkg/agent"
	"gobot/pkg/config"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

const maxInspectOutput = 12 * 1024

// inspectCommands holds the live session state used by read-only slash commands.
// It deliberately receives snapshots/references instead of owning conversation state.
type inspectCommands struct {
	workspace  string
	sessionID  string
	model      string
	context    int
	messages   *[]types.Message
	registry   *tools.Registry
	profiles   *tools.ToolProfileState
	contexts   *agent.SessionContextState
	metrics    *agent.SessionMetrics
	task       *agent.TaskStateStore
	jobs       *tools.ShellJobTools
	sandbox    config.ShellSandboxConfig
	fusion     *fusionCommand
	syncFusion func(*agent.LoopContext)
}

// handleInspectionCommand handles /diff, /context, /status, context pins, and
// tool profile commands. The boolean reports whether the command was recognized.
func (c *inspectCommands) handle(args []string, out io.Writer) (bool, error) {
	if len(args) == 0 {
		return false, nil
	}
	switch strings.ToLower(args[0]) {
	case "/diff":
		if len(args) != 1 {
			return true, fmt.Errorf("usage: /diff")
		}
		return true, c.showDiff(out)
	case "/context":
		if len(args) != 1 {
			return true, fmt.Errorf("usage: /context")
		}
		return true, c.showContext(out)
	case "/status":
		if len(args) != 1 {
			return true, fmt.Errorf("usage: /status")
		}
		return true, c.showStatus(out)
	case "/pin", "/unpin":
		return true, c.handlePin(args, out)
	case "/pins":
		if len(args) != 1 {
			return true, fmt.Errorf("usage: /pins")
		}
		return true, c.showPins(out)
	case "/tools":
		return true, c.handleTools(args, out)
	case "/fusion":
		if c.fusion == nil {
			return true, fmt.Errorf("Fusion mode is unavailable")
		}
		return true, c.fusion.handle(args, out)
	case "/orchestrator":
		if c.fusion == nil {
			return true, fmt.Errorf("Orchestrator mode is unavailable")
		}
		if len(args) != 2 {
			return true, fmt.Errorf("usage: /orchestrator on|off|status")
		}
		return true, c.fusion.handle([]string{"/fusion", args[1]}, out)
	case "/cache":
		if len(args) != 1 {
			return true, fmt.Errorf("usage: /cache")
		}
		return true, c.showCache(out)
	default:
		return false, nil
	}
}

func (c *inspectCommands) handleInput(input string, out io.Writer) (bool, error) {
	trimmed := strings.TrimSpace(input)
	if !strings.HasPrefix(trimmed, "/") {
		return false, nil
	}
	cmd, rest, _ := strings.Cut(trimmed, " ")
	if strings.EqualFold(cmd, "/pin") || strings.EqualFold(cmd, "/unpin") {
		refText := strings.TrimSpace(rest)
		if refText == "" {
			return true, fmt.Errorf("usage: %s @path[:Lstart-Lend]", cmd)
		}
		refs, err := agent.ParseContextReferences(refText)
		if err != nil {
			return true, err
		}
		if len(refs) != 1 {
			return true, fmt.Errorf("provide exactly one @path[:Lstart-Lend] reference")
		}
		if c.contexts == nil {
			return true, fmt.Errorf("session context state is unavailable")
		}
		if strings.EqualFold(cmd, "/pin") {
			budget := c.contexts.AttachmentBudget
			if _, err := c.contexts.SelectWithBudget(context.Background(), formatContextRef(refs[0]), budget); err != nil {
				return true, fmt.Errorf("cannot pin context: %w", err)
			}
			err = c.contexts.Pin(refs[0])
		} else {
			err = c.contexts.Unpin(refs[0])
		}
		if err != nil {
			return true, err
		}
		_, err = fmt.Fprintf(out, "%s %s\n", strings.TrimPrefix(strings.ToLower(cmd), "/"), formatContextRef(refs[0]))
		return true, err
	}
	args := strings.Fields(trimmed)
	return c.handle(args, out)
}

func (c *inspectCommands) showDiff(out io.Writer) error {
	if strings.TrimSpace(c.workspace) == "" {
		return fmt.Errorf("workspace is unavailable")
	}
	var b strings.Builder
	fmt.Fprintln(&b, "Workspace changes (summary)")
	for _, item := range []struct {
		label string
		args  []string
	}{
		{"Staged", []string{"diff", "--cached", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames", "--unified=3"}},
		{"Unstaged", []string{"diff", "--no-ext-diff", "--no-textconv", "--no-color", "--no-renames", "--unified=3"}},
	} {
		fmt.Fprintf(&b, "\n%s:\n", item.label)
		text, err := gitInspect(c.workspace, item.args...)
		if err != nil {
			return err
		}
		if strings.TrimSpace(text) == "" {
			fmt.Fprintln(&b, "  none")
		} else {
			b.WriteString(text)
			if !strings.HasSuffix(text, "\n") {
				b.WriteByte('\n')
			}
		}
	}
	fmt.Fprintln(&b, "\nUntracked and working-tree entries:")
	status, err := gitInspect(c.workspace, "status", "--short", "--untracked-files=all")
	if err != nil {
		return err
	}
	if strings.TrimSpace(status) == "" {
		fmt.Fprintln(&b, "  none")
	} else {
		b.WriteString(status)
	}
	checkpoint := agent.LastWorkspaceCheckpointStatus()
	fmt.Fprintf(&b, "\nCheckpoint available: %t\n", checkpoint.Available)
	if checkpoint.Reason != "" {
		fmt.Fprintf(&b, "Checkpoint reason: %s\n", checkpoint.Reason)
	}
	if len(checkpoint.Targets) > 0 {
		fmt.Fprintf(&b, "Checkpoint targets: %s\n", strings.Join(checkpoint.Targets, ", "))
	}
	if checkpoint.Issue != "" {
		fmt.Fprintf(&b, "Checkpoint status: %s\n", checkpoint.Issue)
	}
	fmt.Fprintln(&b, "/undo checks every captured target before restoring.")
	return writeBounded(out, b.String(), maxInspectOutput)
}

func gitInspect(dir string, args ...string) (string, error) {
	ctx, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	gitArgs := append([]string{"--no-pager", "-c", "core.pager=cat"}, args...)
	cmd := exec.CommandContext(ctx, "git", gitArgs...)
	cmd.Dir = dir
	stdout := &limitedBuffer{limit: maxInspectOutput}
	stderr := &limitedBuffer{limit: 2048}
	cmd.Stdout, cmd.Stderr = stdout, stderr
	cmd.Env = append(os.Environ(), "GIT_OPTIONAL_LOCKS=0", "GIT_PAGER=cat", "GIT_COLOR=never")
	if err := cmd.Run(); err != nil {
		if strings.Contains(stderr.String(), "not a git repository") {
			return "", fmt.Errorf("workspace is not a Git repository")
		}
		return "", fmt.Errorf("git %s: %s", strings.Join(args, " "), strings.TrimSpace(stderr.String()))
	}
	text := stdout.String()
	if stdout.truncated {
		text += "\n[git output truncated]\n"
	}
	return text, nil
}

type limitedBuffer struct {
	bytes.Buffer
	limit     int
	truncated bool
}

func (b *limitedBuffer) Write(p []byte) (int, error) {
	n := len(p)
	remaining := b.limit - b.Len()
	if remaining > 0 {
		if len(p) > remaining {
			p = p[:remaining]
		}
		_, _ = b.Buffer.Write(p)
	}
	if len(p) < n {
		b.truncated = true
	}
	// Report full consumption so the child can finish even after the preview cap.
	return n, nil
}

func (c *inspectCommands) showContext(out io.Writer) error {
	var messages []types.Message
	if c.messages != nil {
		messages = append(messages, (*c.messages)...)
	}
	var definitions []tools.ToolDefinition
	var err error
	if c.profiles != nil && c.registry != nil {
		definitions, err = c.profiles.Definitions(c.registry)
	} else if c.registry != nil {
		definitions = c.registry.GetDefinitions()
	}
	if err != nil {
		return err
	}
	selection := agent.ContextSelection{}
	if c.contexts != nil {
		selection = c.contexts.LastSelection()
	}
	inspection := agent.InspectContext(messages, definitions, selection, c.context)
	return writeJSONBounded(out, inspection)
}

func (c *inspectCommands) showStatus(out io.Writer) error {
	type status struct {
		SessionID string                       `json:"session_id"`
		Model     string                       `json:"model"`
		Task      *agent.TaskState             `json:"task,omitempty"`
		TaskState string                       `json:"task_state"`
		Usage     agent.SessionMetricsSnapshot `json:"usage"`
		Jobs      struct {
			Count   int `json:"count"`
			Running int `json:"running"`
		} `json:"jobs"`
		Tools struct {
			Profile tools.ToolProfile `json:"profile"`
			Enabled []string          `json:"enabled,omitempty"`
		} `json:"tools"`
		Sandbox config.ShellSandboxConfig `json:"shell_sandbox"`
	}
	value := status{SessionID: c.sessionID, Model: c.model, Sandbox: c.sandbox}
	value.TaskState = "no_active_task"
	if c.task != nil {
		if loaded, err := c.task.Load(); err == nil {
			value.Task = &loaded
			value.TaskState = string(loaded.Status)
		} else if !errors.Is(err, os.ErrNotExist) {
			return fmt.Errorf("load durable task status: %w", err)
		}
	}
	if c.metrics != nil {
		value.Usage = c.metrics.Snapshot()
	}
	if c.profiles != nil {
		value.Tools.Profile = c.profiles.Profile()
		value.Tools.Enabled = c.profiles.EnabledNames()
	}
	if c.jobs != nil {
		list, err := c.jobs.ExecuteTool(context.Background(), "shell_job_list", json.RawMessage(`{}`))
		if err != nil {
			return fmt.Errorf("read session job status: %w", err)
		}
		var jobs []struct {
			Status string `json:"status"`
		}
		if err := json.Unmarshal([]byte(list), &jobs); err != nil {
			return fmt.Errorf("decode session job status: %w", err)
		}
		value.Jobs.Count = len(jobs)
		for _, job := range jobs {
			if job.Status == "running" {
				value.Jobs.Running++
			}
		}
	}
	return writeJSONBounded(out, value)
}

// showCache reports actual provider cache telemetry joined to the stable
// request prefix, so a cold turn is attributable instead of guessed.
func (c *inspectCommands) showCache(out io.Writer) error {
	if c.metrics == nil {
		return fmt.Errorf("session metrics are unavailable")
	}
	snapshot := c.metrics.Snapshot()
	type report struct {
		RequestCount               int                   `json:"request_count"`
		UsageRequestCount          int                   `json:"usage_request_count"`
		PromptCacheHitCount        int                   `json:"prompt_cache_hit_count"`
		PromptCacheTokens          int64                 `json:"prompt_cache_tokens"`
		PromptCacheStatusAvailable bool                  `json:"prompt_cache_status_available"`
		PrefixFingerprint          string                `json:"prefix_fingerprint,omitempty"`
		PrefixSystemBytes          int                   `json:"prefix_system_bytes"`
		PrefixToolBytes            int                   `json:"prefix_tool_bytes"`
		PrefixChangeCount          int                   `json:"prefix_change_count"`
		LatestCacheEconomics       *agent.CacheEconomics `json:"latest_cache_economics,omitempty"`
		Hint                       string                `json:"hint"`
	}
	value := report{
		RequestCount:               snapshot.RequestCount,
		UsageRequestCount:          snapshot.UsageRequestCount,
		PromptCacheHitCount:        snapshot.PromptCacheHitCount,
		PromptCacheTokens:          snapshot.PromptCacheTokens,
		PromptCacheStatusAvailable: snapshot.PromptCacheStatusAvailable,
		PrefixFingerprint:          snapshot.LatestPrefixFingerprint,
		PrefixSystemBytes:          snapshot.LatestPrefixSystemBytes,
		PrefixToolBytes:            snapshot.LatestPrefixToolBytes,
		PrefixChangeCount:          snapshot.PrefixChangeCount,
		LatestCacheEconomics:       snapshot.LatestCacheEconomics,
		Hint:                       cacheHint(snapshot),
	}
	return writeJSONBounded(out, value)
}

func cacheHint(snapshot agent.SessionMetricsSnapshot) string {
	switch {
	case snapshot.RequestCount == 0:
		return "no model requests yet"
	case snapshot.PrefixChangeCount > 0:
		return "prefix changed during this session; compaction, a prompt edit, or a tool-profile switch reset the warm cache"
	case !snapshot.PromptCacheStatusAvailable:
		return "provider reported no cache metadata; reuse cannot be proven for this endpoint"
	case snapshot.LatestPrefixFingerprint == "":
		return "prefix fingerprint unavailable"
	default:
		return "prefix stable; keep the same system prompt, tool schema, and model to reuse the warm KV cache"
	}
}

func (c *inspectCommands) showPins(out io.Writer) error {
	if c.contexts == nil {
		return fmt.Errorf("session context state is unavailable")
	}
	pins := c.contexts.Pins()
	if len(pins) == 0 {
		_, err := fmt.Fprintln(out, "No pinned context files.")
		return err
	}
	var b strings.Builder
	for _, pin := range pins {
		fmt.Fprintf(&b, "%s\n", formatContextRef(pin))
	}
	return writeBounded(out, b.String(), maxInspectOutput)
}

func (c *inspectCommands) handlePin(args []string, out io.Writer) error {
	if len(args) != 2 {
		return fmt.Errorf("usage: %s @path[:Lstart-Lend]", args[0])
	}
	refs, err := agent.ParseContextReferences(args[1])
	if err != nil {
		return err
	}
	if len(refs) != 1 {
		return fmt.Errorf("provide exactly one @path[:Lstart-Lend] reference")
	}
	if c.contexts == nil {
		return fmt.Errorf("session context state is unavailable")
	}
	if strings.EqualFold(args[0], "/pin") {
		err = c.contexts.Pin(refs[0])
	} else {
		err = c.contexts.Unpin(refs[0])
	}
	if err != nil {
		return err
	}
	_, err = fmt.Fprintf(out, "%s %s\n", strings.TrimPrefix(args[0], "/"), formatContextRef(refs[0]))
	return err
}

func (c *inspectCommands) handleTools(args []string, out io.Writer) error {
	if c.registry == nil {
		return fmt.Errorf("tool registry is unavailable")
	}
	if len(args) == 1 || strings.EqualFold(args[1], "list") {
		if len(args) > 2 {
			return fmt.Errorf("usage: /tools [list|full|compact|enable NAME]")
		}
		profile := tools.ToolProfileFull
		enabled := []string(nil)
		if c.profiles != nil {
			profile, enabled = c.profiles.Profile(), c.profiles.EnabledNames()
		}
		_, err := fmt.Fprintf(out, "Profile: %s\nRegistered tools (%d):\n%s\n", profile, len(c.registry.ListToolNames()), strings.Join(c.registry.ListToolNames(), "\n"))
		if err == nil && len(enabled) > 0 {
			_, err = fmt.Fprintf(out, "Enabled in compact mode: %s\n", strings.Join(enabled, ", "))
		}
		return err
	}
	if c.profiles == nil {
		return fmt.Errorf("tool profile state is unavailable")
	}
	switch strings.ToLower(args[1]) {
	case "full", "compact":
		if len(args) != 2 {
			return fmt.Errorf("usage: /tools full|compact")
		}
		profile := tools.ToolProfile(strings.ToLower(args[1]))
		if err := c.profiles.SetProfile(profile); err != nil {
			return err
		}
		_, err := fmt.Fprintf(out, "Tool profile set to %s.\n", profile)
		return err
	case "enable":
		if len(args) != 3 {
			return fmt.Errorf("usage: /tools enable NAME")
		}
		if err := c.profiles.Enable(c.registry, []string{args[2]}); err != nil {
			return err
		}
		_, err := fmt.Fprintf(out, "Enabled %s.\n", args[2])
		return err
	default:
		return fmt.Errorf("usage: /tools [full|compact|enable NAME|list]")
	}
}

func formatContextRef(ref agent.ContextReference) string {
	if ref.StartLine <= 0 {
		return "@" + ref.Path
	}
	end := ref.EndLine
	if end <= 0 {
		end = ref.StartLine
	}
	return fmt.Sprintf("@%s:L%d-L%d", ref.Path, ref.StartLine, end)
}

func writeJSONBounded(out io.Writer, value any) error {
	data, err := json.MarshalIndent(value, "", "  ")
	if err != nil {
		return err
	}
	return writeBounded(out, string(data)+"\n", maxInspectOutput)
}

func writeBounded(out io.Writer, text string, limit int) error {
	text = strings.ToValidUTF8(text, "�")
	if len(text) > limit {
		const marker = "\n[output truncated]\n"
		prefixLimit := max(0, limit-len(marker))
		for prefixLimit > 0 && prefixLimit < len(text) && !utf8.RuneStart(text[prefixLimit]) {
			prefixLimit--
		}
		text = text[:prefixLimit] + marker
	}
	_, err := io.WriteString(out, text)
	return err
}
