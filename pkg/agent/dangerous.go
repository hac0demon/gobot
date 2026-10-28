package agent

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"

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
	modeMu         sync.RWMutex
	mode           OperatingMode
	sessionAllowed map[string]bool
	projectAllowed map[string]bool
	whitelistFile  string
	nonInteractive bool
	approval       func(ApprovalRequest) ApprovalDecision
	approvalMu     sync.RWMutex
}

// ApprovalDecision is the explicit result of an interactive execution approval.
type ApprovalDecision int

const (
	ApprovalDeny ApprovalDecision = iota
	ApprovalAllowSession
	ApprovalAllowProject
	ApprovalAllowOnce
)

// ApprovalRequest describes the operation waiting for user approval.
type ApprovalRequest struct {
	ToolName        string
	Detail          string
	SafeguardReason string
	Mode            OperatingMode
	Context         context.Context
}

func (s *SecurityGuard) SetApprovalCallback(callback func(ApprovalRequest) ApprovalDecision) {
	s.approvalMu.Lock()
	defer s.approvalMu.Unlock()
	s.approval = callback
}

// SetNonInteractive disables terminal prompts. Unapproved operations fail closed.
func (s *SecurityGuard) SetNonInteractive(nonInteractive bool) {
	s.nonInteractive = nonInteractive
}

func (s *SecurityGuard) IsNonInteractive() bool {
	return s != nil && s.nonInteractive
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
	s.modeMu.RLock()
	defer s.modeMu.RUnlock()
	return s.mode
}

func (s *SecurityGuard) SetMode(m OperatingMode) {
	s.modeMu.Lock()
	s.mode = m
	s.modeMu.Unlock()
}

func (s *SecurityGuard) CycleMode() OperatingMode {
	s.modeMu.Lock()
	defer s.modeMu.Unlock()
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

// IsReadOnlyGitCommand conservatively recognizes a small set of Git inspection commands.
func IsReadOnlyGitCommand(cmd string) bool {
	fields, ok := safeCommandFields(cmd)
	if !ok || len(fields) < 2 || fields[0] != "git" {
		return false
	}
	args := fields[2:]
	for _, arg := range args {
		lower := strings.ToLower(arg)
		if lower == "-c" || lower == "--config-env" || strings.HasPrefix(lower, "--config-env=") ||
			strings.HasPrefix(lower, "--ext-diff") || strings.HasPrefix(lower, "--textconv") || strings.HasPrefix(lower, "--exec") ||
			strings.HasPrefix(lower, "--output") || strings.HasPrefix(lower, "--pager") {
			return false
		}
	}
	subcommand := strings.ToLower(fields[1])
	switch subcommand {
	case "status", "log", "diff", "show", "blame", "check-ignore", "rev-parse", "ls-files", "version", "shortlog", "describe":
		return true
	case "branch":
		// Listing options only. A branch name or mutation option is rejected.
		for _, arg := range args {
			switch strings.ToLower(arg) {
			case "-a", "-r", "-v", "-vv", "--all", "--remotes", "--list", "--show-current", "--verbose":
			default:
				return false
			}
		}
		return true
	case "tag":
		// Tags are read-only only when listing; a positional name creates a tag.
		for _, arg := range args {
			switch strings.ToLower(arg) {
			case "-l", "--list", "-n", "--no-signature":
			default:
				return false
			}
		}
		return true
	case "remote":
		if len(args) == 0 {
			return true
		}
		switch strings.ToLower(args[0]) {
		case "-v", "--verbose":
			return len(args) == 1
		case "show", "get-url":
			return true
		default:
			return false
		}
	default:
		return false
	}
}

// safeCommandFields rejects shell syntax before tokenizing a single simple command.
func safeCommandFields(cmd string) ([]string, bool) {
	trimmed := strings.TrimSpace(cmd)
	if trimmed == "" || strings.ContainsAny(trimmed, ";|&><$`\\'\"(){}[]*?#\n\r") {
		return nil, false
	}
	return strings.Fields(trimmed), true
}

// IsSafeReadCommand only recognizes a single, simple command with a read-only shape.
func IsSafeReadCommand(cmd string) bool {
	fields, ok := safeCommandFields(cmd)
	if !ok || len(fields) == 0 {
		return false
	}
	baseCmd := fields[0]
	safeCmds := map[string]bool{
		"ls": true, "cat": true, "head": true, "tail": true, "pwd": true,
		"grep": true, "find": true, "wc": true, "which": true, "echo": true,
		"file": true, "stat": true, "du": true, "df": true,
	}

	if safeCmds[baseCmd] {
		if baseCmd == "file" {
			for _, arg := range fields[1:] {
				if strings.EqualFold(arg, "-C") || strings.EqualFold(arg, "--compile") {
					return false
				}
			}
		}
		if baseCmd == "find" {
			for _, arg := range fields[1:] {
				lower := strings.ToLower(arg)
				if lower == "-exec" || lower == "-execdir" || lower == "-ok" || lower == "-okdir" ||
					lower == "-delete" || strings.HasPrefix(lower, "-fprint") || lower == "-fls" {
					return false
				}
			}
		}
		return true
	}

	return IsReadOnlyGitCommand(cmd)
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
	return s.authorizeExecutionContext(nil, toolName, isDangerous, detail)
}

// AuthorizeExecutionContext authorizes an operation and lets a pending approval
// be canceled with the same context as the operation.
func (s *SecurityGuard) AuthorizeExecutionContext(ctx context.Context, toolName string, isDangerous bool, detail string) (bool, string) {
	return s.authorizeExecutionContext(ctx, toolName, isDangerous, detail)
}

func (s *SecurityGuard) authorizeExecutionContext(ctx context.Context, toolName string, isDangerous bool, detail string) (bool, string) {
	requestContext := ctx
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return false, fmt.Sprintf("Execution canceled before authorization: %v", err)
	}
	mode := s.GetMode()
	truncatedDetail := TruncateString(detail, 140)
	terminal := toolName == "run_terminal_command" || toolName == "shell_exec" || toolName == "shell_job_start"
	readOnlyCommand := terminal && IsSafeReadCommand(detail)
	if mode == ModePlan && ((isDangerous && !terminal) || isPlanModeMutation(toolName) || (terminal && !readOnlyCommand)) {
		return false, "Blocked in Read-Only (PLAN) mode."
	}

	needsPrompt := false
	var safeguardReason string
	if terminal {
		if isSafe, reason := s.ValidateCommand(detail); !isSafe {
			safeguardReason = reason
			needsPrompt = true
		}
	}
	if !needsPrompt && readOnlyCommand && (mode == ModeAuto || mode == ModeAcceptEdits || mode == ModePlan) {
		fmt.Printf("\033[33m%s Auto-authorizing read-only command [%s]\033[0m\n", mode.Emoji(), truncatedDetail)
		return true, ""
	}

	// Terminal grants are exact-command only. Typed tools may use a tool-wide grant.
	// Legacy executable-wide and shell-tool-wide whitelist entries are intentionally ignored.
	cacheKey := fmt.Sprintf("%s:%s", toolName, detail)
	allowed := s.sessionAllowed[cacheKey] || s.projectAllowed[cacheKey]
	if !terminal {
		allowed = allowed || s.sessionAllowed[toolName] || s.projectAllowed[toolName]
	}
	if allowed {
		if err := ctx.Err(); err != nil {
			return false, fmt.Sprintf("Execution canceled before authorization completed: %v", err)
		}
		fmt.Printf("\033[33m%s Auto-authorizing '%s' [%s] (explicitly allowed)\033[0m\n", mode.Emoji(), toolName, truncatedDetail)
		return true, ""
	}

	// 4. Mode-based prompt routing
	switch mode {
	case ModeAuto:
		if isDangerous || terminal {
			needsPrompt = true
		}

	case ModeAcceptEdits:
		if terminal || (isDangerous && !isEditTool(toolName)) {
			needsPrompt = true
		}

	case ModePlan:
		// Non-mutating typed tools may continue in plan mode.

	case ModeManual:
		needsPrompt = true
	}

	if !needsPrompt {
		if err := ctx.Err(); err != nil {
			return false, fmt.Sprintf("Execution canceled before authorization completed: %v", err)
		}
		return true, ""
	}
	s.approvalMu.RLock()
	approval := s.approval
	s.approvalMu.RUnlock()
	if approval != nil {
		decision := approval(ApprovalRequest{
			ToolName: toolName, Detail: detail, SafeguardReason: safeguardReason, Mode: mode, Context: requestContext,
		})
		if err := ctx.Err(); err != nil {
			return false, fmt.Sprintf("Execution canceled before approval completed: %v", err)
		}
		return s.applyApprovalDecision(decision, cacheKey)
	}
	if s.nonInteractive {
		return false, "Execution denied: no approval callback is available in non-interactive mode."
	}

	// Flush stdin to prevent auto-selecting a choice from a trailing newline.
	drainStdin()

	// 5. Interactive 4-Option Prompt with Safeguard Notice
	fmt.Printf("\n\033[31m⚠️  PERMISSION REQUESTED [%s]\033[0m\n", mode.String())
	fmt.Printf("   Tool:   \033[1m%s\033[0m\n", toolName)
	if detail != "" {
		fmt.Printf("   Detail: \033[36m%s\033[0m\n", truncatedDetail)
	}
	if safeguardReason != "" {
		fmt.Printf("   \033[33mNotice: %s\033[0m\n", safeguardReason)
	}
	fmt.Println("   1. Allow in this session")
	fmt.Println("   2. Allow for this project (remember)")
	fmt.Println("   3. Allow this time")
	fmt.Println("   4. Disallow")
	fmt.Print("\033[1;31mChoice [1-4] (default deny): \033[0m")

	reader := bufio.NewReader(os.Stdin)
	input, readErr := reader.ReadString('\n')
	input = strings.TrimSpace(input)
	if readErr != nil || input == "" {
		return false, "User approval was not received."
	}
	switch input {
	case "1":
		return s.applyApprovalDecision(ApprovalAllowSession, cacheKey)
	case "2":
		return s.applyApprovalDecision(ApprovalAllowProject, cacheKey)
	case "3":
		return s.applyApprovalDecision(ApprovalAllowOnce, cacheKey)
	default:
		return false, "User disallowed execution."
	}
}

func isPlanModeMutation(toolName string) bool {
	switch toolName {
	case "modify_file_regex", "code_editor", "git_commit":
		return true
	default:
		return false
	}
}

func isEditTool(toolName string) bool {
	switch toolName {
	case "write_file", "code_editor", "batch_write_files", "modify_file_regex", "apply_patch":
		return true
	default:
		return false
	}
}

func (s *SecurityGuard) applyApprovalDecision(decision ApprovalDecision, cacheKey string) (bool, string) {
	switch decision {
	case ApprovalAllowSession:
		if s.sessionAllowed == nil {
			s.sessionAllowed = make(map[string]bool)
		}
		s.sessionAllowed[cacheKey] = true
		return true, ""
	case ApprovalAllowProject:
		if s.projectAllowed == nil {
			s.projectAllowed = make(map[string]bool)
		}
		s.projectAllowed[cacheKey] = true
		s.saveProjectWhitelist()
		return true, ""
	case ApprovalAllowOnce:
		return true, ""
	default:
		return false, "User disallowed execution."
	}
}
