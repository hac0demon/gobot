package main

import (
	"context"
	"fmt"
	"io/fs"
	"math/rand"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"gobot/pkg/acp"
	"gobot/pkg/agent"
	"gobot/pkg/config"
	gobotCtx "gobot/pkg/context"
	"gobot/pkg/prompts"
	"gobot/pkg/tasks"
	"gobot/pkg/tools"
	"gobot/pkg/types"
)

var instructionFiles = []string{
	"AGENTS.md",
	"AGENT.md",
	".agentinstructions",
	"instructions.md",
	filepath.Join(".gobot", "prompts", "default_system.md"),
	filepath.Join(".gobot", "instructions.md"),
}

var thinkingPhrases = []string{
	"Thinking", "Bip-Boping", "Prestidigitating", "Brewing", "Cooking", "Slithering", "Symbioting",
	"Cogitating", "Reticulating Splines", "Deliberating", "Crunching Bytes", "Regurgitating",
	"Pontificating", "Noodling", "Conjuring", "Synthesizing", "Mulling It Over", "Simmering",
}

type ClaudeRule struct {
	FilePath    string
	ScopedPaths []string
	Body        string
}

func getRandomPhrase() string {
	return thinkingPhrases[rand.Intn(len(thinkingPhrases))] + "…"
}

func loadProjectInstructions() string {
	for _, filename := range instructionFiles {
		data, err := os.ReadFile(filename)
		if err == nil && len(data) > 0 {
			content := strings.TrimSpace(string(data))
			fmt.Printf("\033[35m[Context Loaded] Applied project instructions from '%s' (%d bytes)\033[0m\n", filename, len(data))
			return fmt.Sprintf("\n\n[CRITICAL PROJECT INSTRUCTIONS - FOLLOW THESE RULES ABOVE ALL ELSE]:\n%s", content)
		}
	}
	return ""
}

func parseClaudeRule(filePath string, data []byte) ClaudeRule {
	content := string(data)
	normalizedPath := filepath.ToSlash(filePath)

	baseDir := ""
	if idx := strings.Index(normalizedPath, "/.claude/rules/"); idx != -1 {
		baseDir = normalizedPath[:idx]
	}

	var scopedPaths []string
	body := content

	if strings.HasPrefix(strings.TrimSpace(content), "---") {
		parts := strings.SplitN(content, "---", 3)
		if len(parts) >= 3 {
			frontmatter := parts[1]
			body = strings.TrimSpace(parts[2])

			lines := strings.Split(frontmatter, "\n")
			inPathsBlock := false

			for _, line := range lines {
				trimmed := strings.TrimSpace(line)
				if strings.HasPrefix(trimmed, "paths:") {
					inPathsBlock = true
					continue
				}

				if inPathsBlock {
					if strings.HasPrefix(trimmed, "-") {
						rawPattern := strings.TrimPrefix(trimmed, "-")
						rawPattern = strings.TrimSpace(rawPattern)
						rawPattern = strings.Trim(rawPattern, `"'`)

						if rawPattern != "" {
							resolvedPattern := rawPattern
							if baseDir != "" {
								resolvedPattern = filepath.ToSlash(filepath.Join(baseDir, rawPattern))
							}
							scopedPaths = append(scopedPaths, resolvedPattern)
						}
					} else if trimmed != "" && !strings.HasPrefix(trimmed, "#") {
						inPathsBlock = false
					}
				}
			}
		}
	}

	return ClaudeRule{
		FilePath:    normalizedPath,
		ScopedPaths: scopedPaths,
		Body:        body,
	}
}

func loadClaudeRules() string {
	var ruleBlocks []string
	var totalBytes int

	rootDir := ".claude/rules"
	entries, err := os.ReadDir(rootDir)
	if err != nil {
		return ""
	}

	for _, entry := range entries {
		// Ignore directories and non-markdown files
		if entry.IsDir() || !strings.HasSuffix(strings.ToLower(entry.Name()), ".md") {
			continue
		}

		path := filepath.Join(rootDir, entry.Name())
		data, err := os.ReadFile(path)
		if err == nil && len(data) > 0 {
			totalBytes += len(data)
			rule := parseClaudeRule(path, data)

			var sb strings.Builder
			sb.WriteString(fmt.Sprintf("--- Root Rule: %s ---\n", rule.FilePath))
			sb.WriteString(rule.Body)

			ruleBlocks = append(ruleBlocks, sb.String())
		}
	}

	if len(ruleBlocks) > 0 {
		fmt.Printf("\033[35m[Context Loaded] Applied %d root Claude Code rule file(s) (%d bytes)\033[0m\n", len(ruleBlocks), totalBytes)
		return fmt.Sprintf("\n\n[GLOBAL PROJECT CLAUDE RULES]:\n%s", strings.Join(ruleBlocks, "\n\n"))
	}
	return ""
}

func handleExternalDelegation(
	modelsCfg *config.ModelsConfig,
	security *agent.SecurityGuard,
	promptManager *prompts.Manager,
	systemContext string,
	prompt string,
	lctx *agent.LoopContext,
) {
	claudeDirective := ""
	if promptManager != nil {
		if loaded, err := promptManager.LoadClaudePrompt(); err == nil {
			claudeDirective = loaded + "\n\n"
		}
	}

	fullPrompt := fmt.Sprintf("%s\n\n%s[USER TASK]:\n%s", systemContext, claudeDirective, prompt)
	sandbox := config.AgentSandboxConfig{}
	if modelsCfg != nil {
		sandbox = modelsCfg.AgentSandbox
	}
	_, _ = agent.PromptACPHandoffDialog(context.Background(), lctx, fullPrompt, sandbox)
}

func handleUndoCommand() {
	fmt.Println("\n\033[35m⏪ Restoring workspace to last GoBot checkpoint...\033[0m")
	if err := agent.RestoreLastCheckpoint(); err != nil {
		fmt.Printf("\033[31m❌ Undo failed: %v\033[0m\n\n", err)
	} else {
		fmt.Println("\033[32m✔ Workspace successfully reverted to prior checkpoint!\033[0m")
	}
}

func handleClaudePlanCommand(
	modelsCfg *config.ModelsConfig,
	security *agent.SecurityGuard,
	promptManager *prompts.Manager,
	systemContext string,
	featurePrompt string,
) {
	fmt.Println("\n\033[35m🤝 Delegating High-Level Architecture Planning to Claude Code (Plan Mode)...\033[0m")

	tasksDir := filepath.Join(".gobot", ".tasks")
	_ = os.MkdirAll(tasksDir, 0755)

	claudePlanDirective := ""
	if promptManager != nil {
		if loaded, err := promptManager.LoadClaudePlanPrompt(); err == nil {
			claudePlanDirective = loaded + "\n\n"
		}
	}

	fullPrompt := fmt.Sprintf("%s\n\n%s[USER FEATURE REQUEST]:\n%s", systemContext, claudePlanDirective, featurePrompt)
	acpBinary := "claude-agent-acp"
	if modelsCfg != nil {
		resolved, resolveErr := modelsCfg.ResolveAgentAdapter()
		if resolveErr != nil {
			fmt.Printf("\033[31m❌ ACP adapter unavailable: %v\033[0m\n", resolveErr)
			return
		}
		acpBinary = resolved
	}
	sandbox := config.AgentSandboxConfig{}
	if modelsCfg != nil {
		sandbox = modelsCfg.AgentSandbox
	}
	command := acp.SandboxCommand(sandbox, acpBinary)
	err := acp.DelegateTaskWithCommand(context.Background(), command, fullPrompt, nil, acp.ClientOptions{})
	if err != nil {
		fmt.Printf("\033[31m❌ ACP Claude Planning delegation failed: %v\033[0m\n", err)
		return
	}

	fmt.Printf("\033[32m✔ Claude Code planning completed! Task specification files generated in %s\033[0m\n", tasksDir)
	fmt.Println("\033[36m💡 Run '/run-tasks' to execute these specifications with local subagents.\033[0m")
}

func handleRunTasksCommand(ctx context.Context, lctx *agent.LoopContext) {
	if err := tasks.RunPendingTasks(ctx, lctx); err != nil {
		fmt.Printf("\033[31m❌ Task queue execution error: %v\033[0m\n\n", err)
	}
}

// initTreeMaxEntries / initTreeMaxBytes bound the workspace walk used to build
// the /init prompt so a huge tree cannot make the prompt unbounded.
const (
	initTreeMaxEntries = 2000
	initTreeMaxBytes   = 256 * 1024
)

// collectInitTree walks the workspace from root for the /init prompt, skipping
// heavy directories (.git, node_modules, sessions, vendor, target, dist, bin)
// and bounding the walk by the entry and byte limits. It returns the newline-
// separated tree text and whether truncation stopped the walk early.
func collectInitTree(root string) (string, bool) {
	var treeBuilder strings.Builder
	treeEntries := 0
	truncated := false
	_ = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			name := d.Name()
			if name == ".git" || name == "node_modules" || name == "sessions" ||
				name == "vendor" || name == "target" || name == "dist" || name == "bin" {
				return filepath.SkipDir
			}
		}
		if treeEntries >= initTreeMaxEntries || treeBuilder.Len() >= initTreeMaxBytes {
			truncated = true
			return filepath.SkipAll
		}
		treeEntries++
		treeBuilder.WriteString(path + "\n")
		return nil
	})
	return treeBuilder.String(), truncated
}

func handleInitCommand(
	ctx context.Context,
	llmClient types.LLMClient,
	modelID string,
	registry *tools.Registry,
	security *agent.SecurityGuard,
	ctxManager *gobotCtx.ContextManager,
	messages *[]types.Message,
	maxContextLength int,
	identity types.RequestIdentity,
	hooks *agent.HookRunner,
) {
	fmt.Println("\n\033[35m🚀 Running /init Project Analysis & AGENTS.md Generator...\033[0m")

	var toolsCatalog strings.Builder
	for _, tool := range registry.GetDefinitions() {
		toolsCatalog.WriteString(fmt.Sprintf("- **%s**: %s\n", tool.Function.Name, tool.Function.Description))
	}

	// Bound the workspace walk by entries and bytes so a huge tree cannot make
	// the prompt unbounded; report truncation instead of silently walking all.
	treeText, treeTruncated := collectInitTree(".")
	if treeTruncated {
		fmt.Printf("\033[33m⚠️ Workspace tree truncated at %d entries for the /init prompt.\033[0m\n", initTreeMaxEntries)
	}

	initPrompt := buildInitPrompt(toolsCatalog.String(), treeText)

	initMessages := []types.Message{
		{Role: "system", Content: "You are an expert software architect initializing the canonical developer instructions file (AGENTS.md)."},
		{Role: "user", Content: initPrompt},
	}

	// Calculate max output tokens safely (desired output: 4096 tokens, no tool definitions)
	maxTokens, err := agent.CalculateDynamicMaxTokens(initMessages, nil, maxContextLength, 4096)
	if err != nil {
		fmt.Printf("\033[31m❌ Context limit error: %v\033[0m\n", err)
		return
	}

	reqPayload := types.ChatRequest{
		Model:       modelID,
		Messages:    initMessages,
		Temperature: 0.2,
		MaxTokens:   maxTokens,
	}
	reqPayload = agent.PrepareRequestMetadata(reqPayload, identity)

	phrase := "Analyzing codebase & tool capabilities to generate AGENTS.md"
	stopSpinner := startSpinner(phrase, security.GetMode().Emoji(), initMessages, maxContextLength)

	chatResp, err := llmClient.CallLLM(ctx, reqPayload)
	stopSpinner()

	if err != nil || len(chatResp.Choices) == 0 {
		fmt.Printf("\033[31m❌ /init failed: %v\033[0m\n", err)
		return
	}

	content := chatResp.Choices[0].Message.Content

	// Write AGENTS.md through the security guard so the active mode authorizes
	// the write (plan mode blocks it, manual/auto prompt for approval), then run
	// the configured after_edit hooks just like a normal file-edit tool would.
	if security != nil {
		if allowed, reason := security.AuthorizeExecutionContext(ctx, "write_file", true, "AGENTS.md"); !allowed {
			fmt.Printf("\033[31m⛔ /init did not write AGENTS.md: %s\033[0m\n", reason)
			return
		}
	}
	if writeErr := os.WriteFile("AGENTS.md", []byte(content), 0644); writeErr != nil {
		fmt.Printf("\033[31m❌ Failed to write AGENTS.md: %v\033[0m\n", writeErr)
		return
	}

	if hooks != nil {
		if hookErr := hooks.Run(ctx, "after_edit"); hookErr != nil {
			fmt.Printf("\033[33m⚠️ after_edit hook reported: %v\033[0m\n", hookErr)
		}
	}

	fmt.Println("\033[32m✔ Successfully generated AGENTS.md with Tool Capabilities section!\033[0m")
}

func buildInitPrompt(toolsCatalog, workspaceTree string) string {
	return fmt.Sprintf(`Analyze this workspace structure and registered agent tools to generate a production-grade AGENTS.md file.

[REGISTERED AGENT TOOLS & CAPABILITIES]:
%s

[WORKSPACE FILE TREE]:
%s

Generate an AGENTS.md document containing:
1. **Overview & Architecture**: Key components, entry points, and design patterns.
2. **Build & Test Commands**: Standard execution, formatting, and test invocation steps.
3. **Tooling & Capabilities**: A dedicated section explaining how the agent should leverage available tools (e.g. ast-grep for code queries, file editing tools, MCP integrations).
4. **Development Conventions**: Project-specific rules and guidelines.`, toolsCatalog, workspaceTree)
}

func handleBtwCommand(
	ctx context.Context,
	llmClient types.LLMClient,
	modelID string,
	security *agent.SecurityGuard,
	history []types.Message,
	fullSystemContent string,
	query string,
	maxContextLength int,
	identity types.RequestIdentity,
) {
	fmt.Printf("\n\033[35m💬 [Side Question / BTW Mode - Ephemeral Turn (Not added to history)]\033[0m\n")

	btwMessages := make([]types.Message, len(history))
	copy(btwMessages, history)

	if len(btwMessages) == 0 {
		btwMessages = append(btwMessages, types.Message{Role: "system", Content: fullSystemContent})
	} else {
		btwMessages[0] = types.Message{Role: "system", Content: fullSystemContent}
	}

	btwMessages = append(btwMessages, types.Message{
		Role:    "user",
		Content: fmt.Sprintf("[SIDE QUESTION / BTW]: %s\n\n(Note: Answer directly using current context. No tools are available for this question.)", query),
	})

	maxTokens, err := agent.CalculateDynamicMaxTokens(btwMessages, nil, maxContextLength, 2048)
	if err != nil {
		fmt.Printf("\033[31m❌ Context limit error: %v\033[0m\n", err)
		return
	}

	reqPayload := types.ChatRequest{
		Model:       modelID,
		Messages:    btwMessages,
		Tools:       nil,
		Temperature: 0.1,
		MaxTokens:   maxTokens,
	}
	reqPayload = agent.PrepareRequestMetadata(reqPayload, identity)

	phrase := getRandomPhrase()
	stopSpinner := startSpinner(phrase, security.GetMode().Emoji(), btwMessages, maxContextLength)

	chatResp, err := llmClient.CallLLM(ctx, reqPayload)
	stopSpinner()

	if err != nil || len(chatResp.Choices) == 0 {
		fmt.Printf("\033[31m[API Endpoint Error]: %v\033[0m\n", err)
		return
	}

	assistantMsg := chatResp.Choices[0].Message
	if assistantMsg.Content != "" {
		fmt.Printf("\n%s \033[36m(Side Note):\033[0m %s\n", security.GetMode().Emoji(), assistantMsg.Content)
	}
}

func handleReviewCommand(
	ctx context.Context,
	llmClient types.LLMClient,
	modelID string,
	security *agent.SecurityGuard,
	promptManager *prompts.Manager,
	arg string,
	maxContextLength int,
	identity types.RequestIdentity,
) {
	target := strings.TrimSpace(arg)
	if target == "" {
		target = "HEAD"
	}

	fmt.Printf("\n\033[35m🔍 Running Code Review in isolated context for target: [%s]...\033[0m\n", target)

	var diffOutput []byte
	var err error

	switch {
	case target == "HEAD":
		diffOutput, err = exec.CommandContext(ctx, "git", "diff", "HEAD").CombinedOutput()
		if len(diffOutput) == 0 {
			diffOutput, err = exec.CommandContext(ctx, "git", "diff").CombinedOutput()
		}
	case strings.HasPrefix(target, "HEAD~"):
		diffOutput, err = exec.CommandContext(ctx, "git", "diff", target, "HEAD").CombinedOutput()
	default:
		diffOutput, err = exec.CommandContext(ctx, "git", "show", target, "--stat", "-p").CombinedOutput()
	}

	diffStr := strings.TrimSpace(string(diffOutput))
	if err != nil || diffStr == "" {
		fmt.Printf("\033[31m❌ Failed to retrieve git diff for target '%s': %v\033[0m\n", target, err)
		return
	}

	if len(diffStr) > 12000 {
		diffStr = diffStr[:12000] + "\n\n... [Diff truncated due to length] ..."
	}

	reviewDirective := ""
	if promptManager != nil {
		if loaded, err := promptManager.LoadReviewPrompt(); err == nil {
			reviewDirective = loaded + "\n\n"
		}
	}

	reviewPrompt := fmt.Sprintf("%s[GIT DIFF TO REVIEW]:\n%s", reviewDirective, diffStr)

	// Isolated conversation context for the review subagent turn
	reviewMessages := []types.Message{
		{Role: "system", Content: "You are an expert Go code reviewer giving direct, actionable engineering feedback."},
		{Role: "user", Content: reviewPrompt},
	}

	// Safe dynamic token budgeting against 75% input ceiling
	maxTokens, err := types.CalculateDynamicMaxTokens(reviewMessages, nil, maxContextLength, 2048)
	if err != nil {
		fmt.Printf("\033[31m❌ Context limit error: %v\033[0m\n", err)
		return
	}

	stopSpinner := startSpinner("Analyzing git diff & generating code review", security.GetMode().Emoji(), reviewMessages, maxContextLength)
	reqPayload := types.ChatRequest{
		Model:       modelID,
		Messages:    reviewMessages,
		Temperature: 0.1,
		MaxTokens:   maxTokens,
	}
	reqPayload = agent.PrepareRequestMetadata(reqPayload, identity)
	resp, err := llmClient.CallLLM(ctx, reqPayload)
	stopSpinner()

	if err != nil || len(resp.Choices) == 0 {
		fmt.Printf("\033[31m❌ Review generation failed: %v\033[0m\n", err)
		return
	}

	reviewContent := agent.CleanModelResponseContent(resp.Choices[0].Message.Content)
	fmt.Printf("\n\033[32m📝 Code Review Summary for [%s]:\033[0m\n\n%s\n\n", target, reviewContent)
}

func handlePlanCommand(
	security *agent.SecurityGuard,
	promptManager *prompts.Manager,
	arg string,
) bool {
	taskPrompt := strings.TrimSpace(arg)

	// If no prompt is provided, toggle Plan Mode without triggering planner LLM calls
	if taskPrompt == "" {
		security.SetMode(agent.ModePlan)
		fmt.Println("\033[36m🔍 Plan Mode Enabled (Read-Only). All mutative file edits require approval.\033[0m")
		return false // Do not trigger LLM execution turn
	}

	security.SetMode(agent.ModePlan)
	return true // Proceed with planner execution turn
}
