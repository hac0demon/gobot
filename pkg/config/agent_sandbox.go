package config

import (
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
)

// Agent sandbox settings wrap delegated external coding agents (ACP adapters
// such as codex-acp or claude-agent-acp) in an OS sandbox. Gobot's own tools are
// unaffected; this is only the command Gobot launches for an external agent.
const (
	AgentSandboxEnv        = "GOBOT_AGENT_SANDBOX"
	AgentSandboxCommandEnv = "GOBOT_AGENT_SANDBOX_COMMAND"
	AgentSandboxArgsEnv    = "GOBOT_AGENT_SANDBOX_ARGS"
)

// DefaultAgentSandboxCommand is https://aijail.io/ (ai-jail): bubblewrap,
// Landlock, and seccomp on Linux, sandbox-exec on macOS.
const DefaultAgentSandboxCommand = "ai-jail"

// AgentSandboxConfig keeps agent execution sandboxed by default. The trailing --
// terminates ai-jail options so an agent flag such as -p is never parsed by
// ai-jail itself. Network posture comes from ai-jail's harness policy and the
// inferred harness's filtered API hosts; forcing --network conflicts with a
// saved filtered-egress project policy.
type AgentSandboxConfig struct {
	Enabled *bool    `json:"enabled,omitempty"`
	Command string   `json:"command,omitempty"`
	Args    []string `json:"args,omitempty"`
}

func DefaultAgentSandboxConfig() AgentSandboxConfig {
	return AgentSandboxConfig{
		Command: DefaultAgentSandboxCommand,
		Args:    []string{"--exec", "--"},
	}
}

// IsEnabled treats an absent enabled field as on, so an older models.json keeps
// the default sandbox instead of silently disabling it.
func (c AgentSandboxConfig) IsEnabled() bool {
	return c.Enabled == nil || *c.Enabled
}

func (c AgentSandboxConfig) command() string {
	if strings.TrimSpace(c.Command) == "" {
		return DefaultAgentSandboxCommand
	}
	return strings.TrimSpace(c.Command)
}

// harnessForAgent maps a delegated adapter to the harness identity ai-jail
// understands. Declaring it applies the harness state mount and model API policy
// instead of treating the adapter as an unknown command.
func harnessForAgent(path string) string {
	base := strings.ToLower(strings.TrimSuffix(filepath.Base(strings.TrimSpace(path)), ".exe"))
	switch base {
	case "codex", "codex-acp":
		return "codex"
	case "claude", "claude-agent-acp":
		return "claude"
	case "gemini", "gemini-acp":
		return "gemini"
	case "grok":
		return "grok"
	case "kimi":
		return "kimi"
	case "devin":
		return "devin"
	}
	return ""
}

// harnessHosts is the model API egress each known harness needs. Filtered hosts
// are unioned with a saved project policy; they never become unrestricted network.
func harnessHosts(harness string) []string {
	switch harness {
	case "codex":
		return []string{"api.openai.com", "chatgpt.com"}
	case "claude":
		return []string{"api.anthropic.com", "console.anthropic.com"}
	case "gemini":
		return []string{"generativelanguage.googleapis.com"}
	case "grok":
		return []string{"api.x.ai"}
	case "kimi":
		return []string{"api.moonshot.cn"}
	}
	return nil
}

func hasOption(args []string, name string) bool {
	for _, arg := range args {
		if arg == name || strings.HasPrefix(arg, name+"=") {
			return true
		}
	}
	return false
}

func hasMappedDir(args []string, dir string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] != "--map" && args[i] != "--rw-map" {
			continue
		}
		mapped := args[i+1]
		if source, _, found := strings.Cut(mapped, ":"); found {
			mapped = source
		}
		if filepath.Clean(mapped) == filepath.Clean(dir) {
			return true
		}
	}
	return false
}

func hasPathEnv(args []string) bool {
	for i := 0; i+1 < len(args); i++ {
		if args[i] == "--env" && strings.HasPrefix(args[i+1], "PATH=") {
			return true
		}
	}
	return false
}

// systemVisibleDir reports directories already mounted by the jail, so a map is
// only added for adapter or interpreter locations under the host home or a
// runtime prefix.
func systemVisibleDir(dir string) bool {
	for _, prefix := range []string{"/bin", "/sbin", "/lib", "/lib64", "/usr/bin", "/usr/sbin", "/usr/lib", "/usr/local/bin", "/etc", "/proc", "/sys", "/dev"} {
		if dir == prefix || strings.HasPrefix(dir, prefix+"/") {
			return true
		}
	}
	return false
}

// scriptInterpreter returns the interpreter a script asks for. It handles the
// common "#!/usr/bin/env node" adapter form and absolute interpreters.
func scriptInterpreter(path string) string {
	file, err := os.Open(path)
	if err != nil {
		return ""
	}
	defer file.Close()
	buffer := make([]byte, 160)
	n, _ := file.Read(buffer)
	line := string(buffer[:n])
	if !strings.HasPrefix(line, "#!") {
		return ""
	}
	if index := strings.IndexByte(line, 10); index >= 0 {
		line = line[:index]
	}
	fields := strings.Fields(strings.TrimPrefix(line, "#!"))
	if len(fields) == 0 {
		return ""
	}
	if filepath.Base(fields[0]) == "env" && len(fields) > 1 {
		return fields[1]
	}
	return fields[0]
}

func containsString(values []string, target string) bool {
	for _, value := range values {
		if value == target {
			return true
		}
	}
	return false
}

// nodeModulesRoot walks up from a resolved module path to its node_modules
// directory, so a jailed JS adapter can resolve sibling packages such as
// @openai/codex that the private home would otherwise hide.
func nodeModulesRoot(path string) string {
	dir := filepath.Dir(path)
	for {
		if filepath.Base(dir) == "node_modules" {
			return dir
		}
		parent := filepath.Dir(dir)
		if parent == dir {
			return ""
		}
		dir = parent
	}
}

// nodePrefixRoot finds the toolchain root above a module's node_modules (for
// fnm this is <node-version>/installation, which holds bin and lib).
func nodePrefixRoot(path string) string {
	root := nodeModulesRoot(path)
	if root == "" {
		return ""
	}
	prefix := filepath.Dir(root)
	if filepath.Base(prefix) == "lib" {
		prefix = filepath.Dir(prefix)
	}
	if prefix == "" || prefix == "." || prefix == "/" {
		return ""
	}
	return prefix
}

func uniqueStrings(values []string) []string {
	seen := make(map[string]struct{}, len(values))
	out := make([]string, 0, len(values))
	for _, value := range values {
		if value == "" {
			continue
		}
		if _, exists := seen[value]; exists {
			continue
		}
		seen[value] = struct{}{}
		out = append(out, value)
	}
	return out
}

// insertOptions places derived ai-jail options before the trailing -- separator
// so they stay options and never become the delegated agent's positional argv.
func insertOptions(base, extra []string) []string {
	if len(extra) == 0 {
		return base
	}
	for i := len(base) - 1; i >= 0; i-- {
		if base[i] != "--" {
			continue
		}
		out := make([]string, 0, len(base)+len(extra))
		out = append(out, base[:i]...)
		out = append(out, extra...)
		out = append(out, base[i:]...)
		return out
	}
	return append(append([]string(nil), base...), extra...)
}

// WrapCommand prefixes path/args with the sandbox launcher. It also declares the
// delegated harness, grants that harness's filtered API hosts, maps the adapter
// and interpreter directories the jail's private home would hide, and disables
// mise so it cannot rewrite PATH inside the jail. It falls back to the unwrapped
// command when the launcher is not on PATH; the boolean reports the wrapper.
func (c AgentSandboxConfig) WrapCommand(path string, args []string) (string, []string, bool) {
	path = strings.TrimSpace(path)
	if !c.IsEnabled() || path == "" {
		return path, append([]string(nil), args...), false
	}
	launcher, err := exec.LookPath(c.command())
	if err != nil {
		return path, append([]string(nil), args...), false
	}
	base := append([]string(nil), c.Args...)
	var extra []string
	harness := harnessForAgent(path)
	if harness != "" && !hasOption(base, "--harness") {
		extra = append(extra, "--harness", harness)
	}
	if !hasOption(base, "--network") && !hasOption(base, "--allow-host") && !hasOption(base, "--allow-private-host") {
		for _, host := range harnessHosts(harness) {
			extra = append(extra, "--allow-host", host)
		}
	}
	var mapped []string
	var pathDirs []string
	addMap := func(dir string) {
		if dir == "" || systemVisibleDir(dir) || hasMappedDir(base, dir) || containsString(mapped, dir) {
			return
		}
		extra = append(extra, "--map", dir)
		mapped = append(mapped, dir)
	}
	resolveExecutable := func(candidate string) (string, string) {
		entry, err := exec.LookPath(candidate)
		if err != nil {
			return "", ""
		}
		evaluated := entry
		if target, evalErr := filepath.EvalSymlinks(entry); evalErr == nil {
			evaluated = target
		}
		return entry, evaluated
	}
	addExecutable := func(entry, evaluated string) {
		if prefix := nodePrefixRoot(evaluated); prefix != "" {
			// A jailed JS adapter needs its toolchain root and sibling modules.
			// Using the toolchain bin on PATH avoids dangling multishell symlinks.
			addMap(prefix)
			pathDirs = append(pathDirs, filepath.Join(prefix, "bin"))
			return
		}
		entryDir := filepath.Dir(entry)
		addMap(entryDir)
		pathDirs = append(pathDirs, entryDir)
		if targetDir := filepath.Dir(evaluated); targetDir != entryDir {
			addMap(targetDir)
		}
	}
	if entry, evaluated := resolveExecutable(path); entry != "" {
		addExecutable(entry, evaluated)
		if interpreter := scriptInterpreter(evaluated); interpreter != "" {
			if ientry, ievaluated := resolveExecutable(interpreter); ientry != "" {
				addExecutable(ientry, ievaluated)
			}
		}
	}
	if len(pathDirs) > 0 && !hasPathEnv(base) {
		if !hasOption(base, "--mise") {
			// ai-jail's mise integration rewrites PATH, which hides a mapped
			// adapter interpreter; --no-mise keeps the explicit PATH below.
			extra = append(extra, "--no-mise")
		}
		pathValue := strings.Join(uniqueStrings(pathDirs), ":")
		if existing := os.Getenv("PATH"); existing != "" {
			pathValue += ":" + existing
		}
		extra = append(extra, "--env", "PATH="+pathValue)
	}
	base = insertOptions(base, extra)
	wrapped := make([]string, 0, 1+len(base)+1+len(args))
	wrapped = append(wrapped, launcher)
	wrapped = append(wrapped, base...)
	wrapped = append(wrapped, path)
	wrapped = append(wrapped, args...)
	return wrapped[0], wrapped[1:], true
}

// Describe renders the configured launcher for startup and status output without
// claiming it is active: availability is reported separately by WrapCommand.
func (c AgentSandboxConfig) Describe() string {
	if !c.IsEnabled() {
		return "agent sandbox: off"
	}
	command := c.command()
	if _, err := exec.LookPath(command); err != nil {
		return fmt.Sprintf("agent sandbox: on (%s not found; delegated agents run unwrapped)", command)
	}
	return fmt.Sprintf("agent sandbox: on (%s)", command)
}

// resolveAgentSandbox applies environment overrides and validates them. Only
// explicit 0/1 values switch Enabled so a typo cannot silently disable the
// requested sandbox.
func resolveAgentSandbox(cfg *AgentSandboxConfig) error {
	if cfg == nil {
		return nil
	}
	if cfg.Command == "" && len(cfg.Args) == 0 && cfg.Enabled == nil {
		*cfg = DefaultAgentSandboxConfig()
	}
	if cfg.Command == "" {
		cfg.Command = DefaultAgentSandboxCommand
	}
	if value, ok := os.LookupEnv(AgentSandboxEnv); ok {
		switch strings.TrimSpace(value) {
		case "1":
			enabled := true
			cfg.Enabled = &enabled
		case "0":
			enabled := false
			cfg.Enabled = &enabled
		case "":
			return fmt.Errorf("%s must be 0 or 1", AgentSandboxEnv)
		default:
			return fmt.Errorf("%s must be 0 or 1, got %q", AgentSandboxEnv, value)
		}
	}
	if command := strings.TrimSpace(os.Getenv(AgentSandboxCommandEnv)); command != "" {
		cfg.Command = command
	}
	if raw := strings.TrimSpace(os.Getenv(AgentSandboxArgsEnv)); raw != "" {
		var args []string
		if err := json.Unmarshal([]byte(raw), &args); err != nil {
			return fmt.Errorf("%s must be a JSON string array: %w", AgentSandboxArgsEnv, err)
		}
		cfg.Args = args
	}
	return nil
}
