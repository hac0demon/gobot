package agent

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"golang.org/x/sys/unix"
	"golang.org/x/term"
)

type OperatingMode int

const (
	ModeAuto OperatingMode = iota
	ModeAcceptEdits
	ModePlan
	ModeManual
)

func (m OperatingMode) String() string {
	switch m {
	case ModeAuto:
		return "AUTO MODE"
	case ModeAcceptEdits:
		return "ACCEPT EDITS"
	case ModePlan:
		return "PLAN MODE (Read-Only)"
	case ModeManual:
		return "MANUAL MODE"
	default:
		return "UNKNOWN"
	}
}

func (m OperatingMode) Emoji() string {
	switch m {
	case ModeAuto:
		return "⚡"
	case ModeAcceptEdits:
		return "✏️"
	case ModePlan:
		return "🔍"
	case ModeManual:
		return "🛡️"
	default:
		return "🤖"
	}
}

var commandBlacklist = map[string]bool{
	"rm": true, "dd": true, "mkfs": true, "chmod": true, "chown": true,
	"shutdown": true, "reboot": true, "passwd": true, "userdel": true,
	"groupdel": true, "mv": true, "killall": true, "pkill": true,
}

var dangerousSubstrings = []string{
	"/dev/sda", "/dev/sdb", "/dev/nvme", "> /etc/", ">> /etc/", ":(){ :|:& };:",
}

type SecurityGuard struct {
	mode           OperatingMode
	sessionAllowed map[string]bool
	projectAllowed map[string]bool
	whitelistFile  string
}

func drainStdin() {
	fd := int(os.Stdin.Fd())
	if !term.IsTerminal(fd) {
		return
	}

	flags, err := unix.FcntlInt(uintptr(fd), unix.F_GETFL, 0)
	if err != nil {
		return
	}
	_, _ = unix.FcntlInt(uintptr(fd), unix.F_SETFL, flags|unix.O_NONBLOCK)

	var buf [1024]byte
	for {
		_, err := os.Stdin.Read(buf[:])
		if err != nil {
			break
		}
	}

	_, _ = unix.FcntlInt(uintptr(fd), unix.F_SETFL, flags)
}

func NewSecurityGuard() *SecurityGuard {
	mode := ModeAuto

	// Resolve .gobot/whitelist.json path
	cwd, _ := os.Getwd()
	gobotDir := filepath.Join(cwd, ".gobot")
	whitelistPath := filepath.Join(gobotDir, "whitelist.json")

	guard := &SecurityGuard{
		mode:           mode,
		sessionAllowed: make(map[string]bool),
		projectAllowed: make(map[string]bool),
		whitelistFile:  whitelistPath,
	}

	guard.loadProjectWhitelist()
	return guard
}

// loadProjectWhitelist reads project-level authorizations from .gobot/whitelist.json
func (s *SecurityGuard) loadProjectWhitelist() {
	if _, err := os.Stat(s.whitelistFile); os.IsNotExist(err) {
		return // No whitelist file exists yet
	}

	data, err := os.ReadFile(s.whitelistFile)
	if err != nil {
		fmt.Printf("\033[33m⚠️ Could not read project whitelist: %v\033[0m\n", err)
		return
	}

	var loaded map[string]bool
	if err := json.Unmarshal(data, &loaded); err == nil && loaded != nil {
		s.projectAllowed = loaded
	}
}

// saveProjectWhitelist saves project-level authorizations to .gobot/whitelist.json
func (s *SecurityGuard) saveProjectWhitelist() {
	dir := filepath.Dir(s.whitelistFile)
	if err := os.MkdirAll(dir, 0755); err != nil {
		fmt.Printf("\033[33m⚠️ Could not create .gobot directory: %v\033[0m\n", err)
		return
	}

	data, err := json.MarshalIndent(s.projectAllowed, "", "  ")
	if err != nil {
		fmt.Printf("\033[33m⚠️ Could not serialize project whitelist: %v\033[0m\n", err)
		return
	}

	if err := os.WriteFile(s.whitelistFile, data, 0644); err != nil {
		fmt.Printf("\033[33m⚠️ Could not write project whitelist: %v\033[0m\n", err)
	}
}

func (s *SecurityGuard) GetMode() OperatingMode {
	return s.mode
}

func (s *SecurityGuard) SetMode(m OperatingMode) {
	s.mode = m
}

func (s *SecurityGuard) CycleMode() OperatingMode {
	s.mode = (s.mode + 1) % 4
	return s.mode
}

func TruncateString(str string, maxLen int) string {
	cleaned := strings.ReplaceAll(str, "\n", " ")
	if len(cleaned) > maxLen {
		return cleaned[:maxLen-3] + "..."
	}
	return cleaned
}

// ExtractBaseExecutable extracts the primary binary or base command token for whitelisting
func ExtractBaseExecutable(detail string) string {
	trimmed := strings.TrimSpace(detail)
	fields := strings.Fields(trimmed)
	if len(fields) == 0 {
		return detail
	}
	return filepath.Base(fields[0])
}

// IsReadOnlyGitCommand detects read-only git operations (e.g. status, log, diff, show, branch, blame).
func IsReadOnlyGitCommand(cmd string) bool {
	trimmed := strings.TrimSpace(cmd)
	if !strings.HasPrefix(trimmed, "git ") && trimmed != "git" {
		return false
	}
	// Reject commands using output redirection or mutation operators
	if strings.Contains(trimmed, ">") || strings.Contains(trimmed, ">>") || strings.Contains(trimmed, "|") {
		return false
	}

	fields := strings.Fields(trimmed)
	if len(fields) < 2 {
		return true // 'git' or 'git '
	}

	subCmd := strings.ToLower(fields[1])
	readOnlySubCmds := map[string]bool{
		"status": true, "log": true, "diff": true, "show": true,
		"branch": true, "tag": true, "blame": true, "check-ignore": true,
		"rev-parse": true, "ls-files": true, "version": true, "help": true,
		"shortlog": true, "describe": true,
	}

	if readOnlySubCmds[subCmd] {
		return true
	}

	if subCmd == "remote" && len(fields) >= 3 {
		act := strings.ToLower(fields[2])
		if act == "add" || act == "remove" || act == "rm" || act == "set-url" || act == "rename" {
			return false
		}
		return true
	}

	return false
}

// IsSafeReadCommand detects read-only terminal commands (ls, cat, grep, pwd, etc.)
func IsSafeReadCommand(cmd string) bool {
	trimmed := strings.TrimSpace(cmd)
	if trimmed == "" {
		return false
	}

	// Reject commands using output redirection
	if strings.Contains(trimmed, ">") || strings.Contains(trimmed, ">>") {
		return false
	}

	fields := strings.Fields(trimmed)
	if len(fields) == 0 {
		return false
	}

	baseCmd := filepath.Base(fields[0])
	safeCmds := map[string]bool{
		"ls": true, "cat": true, "head": true, "tail": true, "pwd": true,
		"grep": true, "find": true, "wc": true, "which": true, "echo": true,
		"file": true, "stat": true, "du": true, "df": true,
	}

	if safeCmds[baseCmd] {
		return true
	}

	return IsReadOnlyGitCommand(trimmed)
}

func (s *SecurityGuard) ValidateCommand(cmd string) (bool, string) {
	normalized := strings.ToLower(strings.TrimSpace(cmd))
	replacer := strings.NewReplacer(";", " ", "&&", " ", "||", " ", "|", " ")
	tokens := strings.Fields(replacer.Replace(normalized))

	for _, token := range tokens {
		if commandBlacklist[token] {
			return false, fmt.Sprintf("Blocked forbidden command primitive: '%s'", token)
		}
	}

	for _, pattern := range dangerousSubstrings {
		if strings.Contains(normalized, pattern) {
			return false, fmt.Sprintf("Blocked dangerous pattern: '%s'", pattern)
		}
	}

	return true, ""
}

func (s *SecurityGuard) AuthorizeExecution(toolName string, isDangerous bool, detail string) (bool, string) {
	truncatedDetail := TruncateString(detail, 140)

	needsPrompt := false
	var safeguardReason string

	// 1. Static safeguard validation for terminal execution
	if toolName == "run_terminal_command" || toolName == "shell_exec" {
		if isSafe, reason := s.ValidateCommand(detail); !isSafe {
			safeguardReason = reason
			needsPrompt = true // Force user intervention instead of hard-blocking
		}
	}

	// 2. ALWAYS AUTO-APPROVE READ-ONLY COMMANDS (if no safeguard triggered)
	if !needsPrompt && (toolName == "run_terminal_command" || toolName == "shell_exec" || (strings.HasPrefix(toolName, "git_") && toolName != "git_commit")) && IsSafeReadCommand(detail) {
		if s.mode == ModeAuto || s.mode == ModeAcceptEdits || s.mode == ModePlan {
			fmt.Printf("\033[33m%s Auto-authorizing read-only command [%s]\033[0m\n", s.mode.Emoji(), truncatedDetail)
			return true, ""
		}
	}

	// 3. Check Whitelist Caches (Bypass prompt if previously allowed by user)
	cacheKey := fmt.Sprintf("%s:%s", toolName, detail)
	baseKey := fmt.Sprintf("%s:%s", toolName, ExtractBaseExecutable(detail))

	if s.sessionAllowed[cacheKey] || s.projectAllowed[cacheKey] ||
		s.sessionAllowed[baseKey] || s.projectAllowed[baseKey] ||
		s.sessionAllowed[toolName] || s.projectAllowed[toolName] {
		fmt.Printf("\033[33m%s Auto-authorizing '%s' [%s] (Whitelisted)\033[0m\n", s.mode.Emoji(), toolName, truncatedDetail)
		return true, ""
	}

	// 4. Mode-based prompt routing
	switch s.mode {
	case ModeAuto:
		if isDangerous || toolName == "run_terminal_command" || toolName == "shell_exec" {
			needsPrompt = true
		}

	case ModeAcceptEdits:
		if toolName == "run_terminal_command" || toolName == "shell_exec" {
			needsPrompt = true
		}

	case ModePlan:
		if isDangerous || toolName == "modify_file_regex" || toolName == "code_editor" || toolName == "shell_exec" {
			fmt.Printf("\033[31m🔍 [PLAN MODE] Mutative tool '%s' blocked in Read-Only mode.\033[0m\n", toolName)
			return false, "Blocked in Read-Only (PLAN) mode."
		}

	case ModeManual:
		needsPrompt = true
	}

	if !needsPrompt {
		return true, ""
	}

	// Flush stdin to prevent auto-selecting Choice 1 from trailing newlines
	drainStdin()

	// 5. Interactive 4-Option Prompt with Safeguard Notice
	fmt.Printf("\n\033[31m⚠️  PERMISSION REQUESTED [%s]\033[0m\n", s.mode.String())
	fmt.Printf("   Tool:   \033[1m%s\033[0m\n", toolName)
	if detail != "" {
		fmt.Printf("   Detail: \033[36m%s\033[0m\n", truncatedDetail)
	}
	if safeguardReason != "" {
		fmt.Printf("   \033[33mNotice: %s\033[0m\n", safeguardReason)
	}
	fmt.Println("   1. Allow in this session (default)")
	fmt.Println("   2. Allow for this project (remember)")
	fmt.Println("   3. Allow this time")
	fmt.Println("   4. Disallow")
	fmt.Print("\033[1;31mChoice [1-4] (default 1): \033[0m")

	reader := bufio.NewReader(os.Stdin)
	input, _ := reader.ReadString('\n')
	input = strings.TrimSpace(input)

	if input == "" || input == "1" {
		s.sessionAllowed[cacheKey] = true
		s.sessionAllowed[baseKey] = true
		return true, ""
	} else if input == "2" {
		s.projectAllowed[cacheKey] = true
		s.projectAllowed[baseKey] = true
		s.saveProjectWhitelist() // Persist to disk immediately
		return true, ""
	} else if input == "3" {
		return true, ""
	}

	return false, "User disallowed execution."
}
