package agent

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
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
	"/dev/sda", "/dev/sdb", "/dev/nvme", ":(){ :|:& };:",
}

// dangerousRedirectPattern catches redirects into /etc/ regardless of spacing,
// so both "echo x > /etc/y" and "echo x>/etc/y" are detected.
var dangerousRedirectPattern = regexp.MustCompile(`>>?\s*/etc/`)

// operatingModes is the canonical mode cycle; CycleMode derives its modulus
// from this slice so adding a mode cannot silently break cycling.
var operatingModes = []OperatingMode{ModeAuto, ModeAcceptEdits, ModePlan, ModeManual}

// fileEditToolNames is the single source of truth for tools that modify
// workspace files. isEditTool, isPlanModeMutation and isPotentialFileEdit
// must all be derived from this list.
var fileEditToolNames = map[string]bool{
	"write_file": true, "code_editor": true, "batch_write_files": true,
	"modify_file_regex": true, "apply_patch": true,
}

// planModeExtraMutationToolNames covers repository-state mutations that are
// not workspace file edits but must still be blocked in PLAN mode.
var planModeExtraMutationToolNames = map[string]bool{
	"git_commit": true,
}

// planModeReadOnlyToolNames is the explicit read-only classification for
// PLAN mode. Anything not classified here (and not a read-only terminal
// command) fails closed, including unknown tools and tools whose
// IsDangerous flag cannot be trusted.
var planModeReadOnlyToolNames = map[string]bool{
	"read_local_file": true, "read_files_batch": true, "find_files": true,
	"search_grep": true, "ast_search": true, "fuzzy_find": true, "file_system": true,
	"journal": true, "process_data_query": true, "web_search": true, "open_url": true,
	"web_extract": true, "git_diff": true, "git_log": true, "git_status": true,
	"read_tool_artifact": true, "search_tool_artifact": true, "discover_tools": true,
	"ask_user": true, "report_task_status": true,
	"shell_job_poll": true, "shell_job_read": true, "shell_job_list": true,
}

type SecurityGuard struct {
	modeMu           sync.RWMutex
	mode             OperatingMode
	cacheMu          sync.RWMutex
	sessionAllowed   map[string]bool
	projectAllowed   map[string]bool
	whitelistFile    string
	nonInteractiveMu sync.Mutex
	nonInteractive   bool
	approval         func(ApprovalRequest) ApprovalDecision
	approvalMu       sync.RWMutex
	promptMu         sync.Mutex
	stdinReader      *bufio.Reader
	// bouncer is an advisory micro-model safety screen consulted just before the
	// human prompt. It is read/written under approvalMu and never authorizes on
	// its own; the guard remains the sole authority.
	bouncer *SafetyBouncer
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

// SetSafetyBouncer installs an advisory micro-model safety screen. Passing nil
// disables it. The bouncer may only let the guard skip the human prompt on a
// confident NO; it cannot approve a blocked call or change a classification.
func (s *SecurityGuard) SetSafetyBouncer(bouncer *SafetyBouncer) {
	s.approvalMu.Lock()
	defer s.approvalMu.Unlock()
	s.bouncer = bouncer
}

// SetNonInteractive disables terminal prompts. Unapproved operations fail closed.
func (s *SecurityGuard) SetNonInteractive(nonInteractive bool) {
	s.nonInteractiveMu.Lock()
	defer s.nonInteractiveMu.Unlock()
	s.nonInteractive = nonInteractive
}

func (s *SecurityGuard) IsNonInteractive() bool {
	if s == nil {
		return false
	}
	s.nonInteractiveMu.Lock()
	defer s.nonInteractiveMu.Unlock()
	return s.nonInteractive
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
		s.cacheMu.Lock()
		s.projectAllowed = loaded
		s.cacheMu.Unlock()
	}
}

// saveProjectWhitelist saves project-level authorizations to .gobot/whitelist.json
func (s *SecurityGuard) saveProjectWhitelist(snapshot map[string]bool) {
	dir := filepath.Dir(s.whitelistFile)
	if err := os.MkdirAll(dir, 0755); err != nil {
		fmt.Printf("\033[33m⚠️ Could not create .gobot directory: %v\033[0m\n", err)
		return
	}

	data, err := json.MarshalIndent(snapshot, "", "  ")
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
	index := 0
	for i, candidate := range operatingModes {
		if candidate == s.mode {
			index = i
			break
		}
	}
	s.mode = operatingModes[(index+1)%len(operatingModes)]
	return s.mode
}

func TruncateString(str string, maxLen int) string {
	cleaned := strings.ReplaceAll(str, "\n", " ")
	if maxLen <= 0 {
		return ""
	}
	runes := []rune(cleaned)
	if len(runes) <= maxLen {
		return cleaned
	}
	if maxLen < 4 {
		// No room for an ellipsis; return a rune-safe prefix instead of
		// splitting a multi-byte character or panicking.
		return string(runes[:maxLen])
	}
	return string(runes[:maxLen-3]) + "..."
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
		base := token
		if strings.ContainsRune(base, '/') {
			// Executable paths must match the blacklist by base name so
			// /bin/rm and ./bin/rm cannot bypass the token check.
			base = filepath.Base(base)
		}
		if commandBlacklist[base] {
			return false, fmt.Sprintf("Blocked forbidden command primitive: '%s'", token)
		}
	}

	for _, pattern := range dangerousSubstrings {
		if strings.Contains(normalized, pattern) {
			return false, fmt.Sprintf("Blocked dangerous pattern: '%s'", pattern)
		}
	}
	if dangerousRedirectPattern.MatchString(normalized) {
		return false, "Blocked dangerous pattern: redirect into /etc/"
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
	if mode == ModePlan {
		// PLAN mode is read-only and fails closed: terminal commands must pass
		// the read-only classifier, typed tools must carry the read-only
		// classification, and anything unclassified — including file-edit
		// tools regardless of their IsDangerous flag — is blocked.
		if terminal {
			if !readOnlyCommand {
				return false, "Blocked in Read-Only (PLAN) mode."
			}
		} else if isPlanModeMutation(toolName) || !planModeReadOnlyToolNames[toolName] {
			return false, "Blocked in Read-Only (PLAN) mode."
		}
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
	s.cacheMu.RLock()
	allowed := s.sessionAllowed[cacheKey] || s.projectAllowed[cacheKey]
	if !terminal {
		allowed = allowed || s.sessionAllowed[toolName] || s.projectAllowed[toolName]
	}
	s.cacheMu.RUnlock()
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
	bouncer := s.bouncer
	s.approvalMu.RUnlock()

	// Advisory micro-model bouncer: it may let the guard skip the human prompt
	// for a call it already classified as needing approval, but it never approves
	// a blocked call, never changes the dangerous classification, and never runs
	// in PLAN mode or in headless (non-interactive) mode, where there is no human
	// to fall back to. A confident NO is a single pass, never a persistent grant.
	if bouncer != nil && mode != ModePlan && !s.IsNonInteractive() {
		if bouncer.Evaluate(requestContext, toolName, detail) == SafetyClear {
			if err := ctx.Err(); err != nil {
				return false, fmt.Sprintf("Execution canceled before authorization completed: %v", err)
			}
			fmt.Printf("\033[36m%s Micro-model bouncer cleared [%s] — auto-executing (advisory; guard unchanged)\033[0m\n", mode.Emoji(), truncatedDetail)
			return true, ""
		}
	}
	if approval != nil {
		decision := approval(ApprovalRequest{
			ToolName: toolName, Detail: detail, SafeguardReason: safeguardReason, Mode: mode, Context: requestContext,
		})
		if err := ctx.Err(); err != nil {
			return false, fmt.Sprintf("Execution canceled before approval completed: %v", err)
		}
		return s.applyApprovalDecision(decision, cacheKey)
	}
	if s.IsNonInteractive() {
		return false, "Execution denied: no approval callback is available in non-interactive mode."
	}

	// 5. Interactive 4-Option Prompt with Safeguard Notice
	// The fallback terminal prompt keeps one persistent stdin reader across
	// prompts and never drains typed-ahead input. A leftover empty line
	// re-prompts once instead of auto-selecting or denying.
	s.promptMu.Lock()
	defer s.promptMu.Unlock()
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
	reader := s.stdinReader
	if reader == nil {
		reader = bufio.NewReader(os.Stdin)
		s.stdinReader = reader
	}
	for attempt := 0; attempt < 2; attempt++ {
		fmt.Print("\033[1;31mChoice [1-4] (default deny): \033[0m")
		input, readErr := reader.ReadString('\n')
		input = strings.TrimSpace(input)
		if input != "" {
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
		if readErr != nil {
			return false, "User approval was not received."
		}
	}
	return false, "User approval was not received."
}

func isPlanModeMutation(toolName string) bool {
	// Derived from the canonical file-edit list plus repository-state mutations.
	return fileEditToolNames[toolName] || planModeExtraMutationToolNames[toolName]
}

func isEditTool(toolName string) bool {
	return fileEditToolNames[toolName]
}

func (s *SecurityGuard) applyApprovalDecision(decision ApprovalDecision, cacheKey string) (bool, string) {
	switch decision {
	case ApprovalAllowSession:
		s.cacheMu.Lock()
		if s.sessionAllowed == nil {
			s.sessionAllowed = make(map[string]bool)
		}
		s.sessionAllowed[cacheKey] = true
		s.cacheMu.Unlock()
		return true, ""
	case ApprovalAllowProject:
		s.cacheMu.Lock()
		if s.projectAllowed == nil {
			s.projectAllowed = make(map[string]bool)
		}
		s.projectAllowed[cacheKey] = true
		snapshot := make(map[string]bool, len(s.projectAllowed))
		for key, value := range s.projectAllowed {
			snapshot[key] = value
		}
		s.cacheMu.Unlock()
		s.saveProjectWhitelist(snapshot)
		return true, ""
	case ApprovalAllowOnce:
		return true, ""
	default:
		return false, "User disallowed execution."
	}
}
