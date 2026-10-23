package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"gobot/pkg/types"
	"strings"
	"sync"
	"time"

	"gobot/pkg/events"
	"regexp"
)

type ReActLoop struct {
	MaxDepth    int
	lastToolSig string
	repeatCount int
}

func NewReActLoop(maxDepth int) *ReActLoop {
	return &ReActLoop{MaxDepth: maxDepth}
}

// Helper to generate a unique key for a tool call
func toolCallSignature(tc types.ToolCall) string {
	if tc.Function.Name == "write_file" || tc.Function.Name == "code_editor" {
		pathMatch := regexp.MustCompile(`"filepath"\s*:\s*"([^"]+)"`).FindStringSubmatch(tc.Function.Arguments)
		if len(pathMatch) == 0 {
			// write_file uses "path" instead of "filepath"
			pathMatch = regexp.MustCompile(`"path"\s*:\s*"([^"]+)"`).FindStringSubmatch(tc.Function.Arguments)
		}
		path := "unknown_path"
		if len(pathMatch) > 1 {
			path = pathMatch[1]
		}
		return fmt.Sprintf("%s:%s", tc.Function.Name, path)
	}

	// Normalize whitespace to prevent LLM formatting variations from breaking the duplicate check
	cleanArgs := strings.ReplaceAll(tc.Function.Arguments, " ", "")
	cleanArgs = strings.ReplaceAll(cleanArgs, "\n", "")
	return fmt.Sprintf("%s:%s", tc.Function.Name, cleanArgs)
}

func isDuplicateToolCall(messages []types.Message, sig string) bool {
	if len(messages) == 0 {
		return false
	}
	lastMsg := messages[len(messages)-1]
	if lastMsg.Role == "tool" {
		// Check last 2 tool responses in context history
		for i := len(messages) - 1; i >= 0 && i >= len(messages)-4; i-- {
			if messages[i].Role == "assistant" {
				for _, tc := range messages[i].ToolCalls {
					if toolCallSignature(tc) == sig {
						return true
					}
				}
			}
		}
	}
	return false
}

func (r *ReActLoop) Run(ctx context.Context, lctx *LoopContext) error {
	registerSessionArtifactTools(lctx)
	r.lastToolSig = ""
	r.repeatCount = 0

	if len(*lctx.Messages) > 0 {
		lastIdx := len(*lctx.Messages) - 1
		if (*lctx.Messages)[lastIdx].Role == "user" {
			(*lctx.Messages)[lastIdx].Content = EnrichPromptWithFileContext(ctx, lctx, (*lctx.Messages)[lastIdx].Content)
		}
	}

	if lctx.Emitter != nil {
		lctx.Emitter.Emit(events.EventTurnStart, map[string]any{
			"depth":    r.MaxDepth,
			"model":    *lctx.ModelID,
			"messages": len(*lctx.Messages),
		})
	}

	err := r.step(ctx, lctx, 0)
	if err != nil {
		if lctx.Emitter != nil {
			lctx.Emitter.Emit(events.EventError, map[string]string{
				"error": err.Error(),
			})
		}
		return err
	}

	if lctx.Emitter != nil {
		lctx.Emitter.Emit(events.EventTurnComplete, map[string]string{
			"status": "success",
		})
	}
	r.persist(lctx)
	fmt.Println()

	return err
}

func (r *ReActLoop) step(ctx context.Context, lctx *LoopContext, depth int) error {
	escalationThreshold := r.MaxDepth / 2
	if escalationThreshold < 2 {
		escalationThreshold = 2
	}

	lastUserPrompt := ExtractLastUserPrompt(*lctx.Messages)

	// Escalate model tier if turn depth threshold is reached OR prompt length exceeds fast probe token limit
	if !lctx.DisableEscalation &&
		(depth >= escalationThreshold || ShouldEscalateTier(lastUserPrompt, 1500)) &&
		lctx.ModelsConfig != nil &&
		lctx.ModelsConfig.ComplexLocalModel != "" &&
		*lctx.ModelID == lctx.ModelsConfig.DefaultLocalModel {

		SwitchModel(lctx, lctx.ModelsConfig.ComplexLocalModel)
		lctx.HTTPClient.Timeout = 1200 * time.Second

		fmt.Printf("\033[33m🔄 [Threshold Exceeded] Escalated model to [%s] (Max Context: %d tokens)\033[0m\n", *lctx.ModelID, lctx.MaxContextLength)
	}
	if depth >= r.MaxDepth {
		if r.MaxDepth <= 4 {
			return fmt.Errorf("fast probe depth limit reached (%d/%d)", depth, r.MaxDepth)
		}

		lastUserMsg := "Task stalled in local loop. Complete remaining steps."
		for i := len(*lctx.Messages) - 1; i >= 0; i-- {
			if (*lctx.Messages)[i].Role == "user" && !strings.HasPrefix((*lctx.Messages)[i].Content, "[SYSTEM") {
				lastUserMsg = (*lctx.Messages)[i].Content
				break
			}
		}
		fullPrompt := fmt.Sprintf("%s\n\n%s", (*lctx.Messages)[0].Content, lastUserMsg)

		// Trigger interactive 4-option dialog
		shouldResume, err := PromptACPHandoffDialog(ctx, lctx, fullPrompt)
		if err != nil {
			return err
		}

		if shouldResume {
			// User provided custom instructions (Option 3).
			// Recursively restart the step loop with depth 0 to give the agent a fresh budget of turns.
			return r.step(ctx, lctx, 0)
		}

		// For Options 1, 2, and 4, gracefully exit the step loop without crashing the app
		return nil
	}

	DeduplicateContextAttachments(lctx.Messages)
	PruneContextIfNecessary(lctx)

	var toolsDef interface{}
	if lctx.Registry != nil {
		toolsDef = lctx.Registry.GetDefinitions()
	}

	// --- ADAPTER INITIALIZATION ---
	adapter := GetToolAdapter(*lctx.ModelID)
	InjectAdapterInstructions(lctx.Messages, adapter)
	// ------------------------------

	maxTokens, err := CalculateDynamicMaxTokens(*lctx.Messages, toolsDef, lctx.MaxContextLength, 4096)
	if err != nil {
		return fmt.Errorf("context allocation error: %w", err)
	}

	reqPayload := types.ChatRequest{
		Model:       *lctx.ModelID,
		Messages:    adapter.PrepareMessagesForRequest(*lctx.Messages),
		Tools:       lctx.Registry.GetDefinitions(),
		Temperature: 0.1,
		MaxTokens:   maxTokens,
	}

	chatResp, err := lctx.LLMClient.CallLLM(ctx, reqPayload)
	if err != nil {
		return err
	}

	// 1. Calculate prompt context tokens directly using EstimateMessageTokens
	usedTokens := EstimateMessageTokens(*lctx.Messages, toolsDef)
	usageTag := formatContextUsage(usedTokens, lctx.MaxContextLength)

	assistantMsg := chatResp.Choices[0].Message

	// --- USE THE DYNAMIC ADAPTER TO PARSE TOOLS ---
	if len(assistantMsg.ToolCalls) == 0 {
		extractedCalls, cleanedContent := adapter.ParseToolCalls(assistantMsg.Content)
		if len(extractedCalls) > 0 {
			assistantMsg.ToolCalls = extractedCalls
			assistantMsg.Content = cleanedContent
		}
	}
	// ----------------------------------------------

	// 3. Now clean whatever is left (e.g., stripping the <|channel>thought tags)
	assistantMsg.Content = CleanModelResponseContent(assistantMsg.Content)

	// --- NEW: MLX / LM STUDIO TRUNCATION RECOVERY ---
	// If MLX split the payload at an internal Bash brace '}', it dumps the missing tail into Content
	if len(assistantMsg.ToolCalls) > 0 && assistantMsg.Content != "" {
		for i := range assistantMsg.ToolCalls {
			tc := &assistantMsg.ToolCalls[i]
			var testObj map[string]any

			// If JSON is broken, it was sliced early by the MLX server
			if err := json.Unmarshal([]byte(tc.Function.Arguments), &testObj); err != nil {
				tail := assistantMsg.Content

				// Strip lingering channel/thought tags MLX leaked into the tail
				tail = strings.ReplaceAll(tail, "<|channel>thought", "")
				tail = strings.ReplaceAll(tail, "<channel|>", "")

				// Stitch the payload back together
				tc.Function.Arguments += tail

				// Clear content to stop terminal spam
				assistantMsg.Content = ""
				break
			}
		}
	}
	// ------------------------------------------------

	// 2. Output turn header with context usage stats
	if assistantMsg.Content != "" {
		fmt.Printf("\n%s \033[1mGoBot [%s]\033[0m %s: %s\n",
			lctx.Security.GetMode().Emoji(), *lctx.ModelID, usageTag, assistantMsg.Content)
	} else if len(assistantMsg.ToolCalls) > 0 {
		fmt.Printf("\n%s \033[1mGoBot [%s]\033[0m %s\n",
			lctx.Security.GetMode().Emoji(), *lctx.ModelID, usageTag)
	}

	*lctx.Messages = append(*lctx.Messages, assistantMsg)
	r.persist(lctx)

	if len(assistantMsg.ToolCalls) > 0 {
		sig := ""
		for _, tc := range assistantMsg.ToolCalls {
			sig += toolCallSignature(tc) + "|"
		}

		if r.lastToolSig == sig {
			r.repeatCount++
		} else {
			r.lastToolSig = sig
			r.repeatCount = 1
		}

		if r.repeatCount >= 3 {
			// HARD BREAKER: Satisfy Jinja schema by providing a 'tool' response for every tool call
			fmt.Println("\033[31m⛔ Hard Loop Breaker: Blocking repeated tool call.\033[0m")

			for _, tc := range assistantMsg.ToolCalls {
				*lctx.Messages = append(*lctx.Messages, types.Message{
					Role:       "tool",
					Name:       tc.Function.Name,
					ToolCallID: tc.ID,
					Content: "[SYSTEM INTERVENTION]: Tool execution BLOCKED. You have called this exact tool with these exact arguments 3 times in a row, resulting in an infinite loop. " +
						"If a file is too large and being truncated, DO NOT keep reading it. Use 'search_grep' to find the specific lines you need. " +
						"You MUST change your approach now.",
				})
			}

			// Reset the counters so the next (different) tool call is allowed to execute normally
			r.repeatCount = 0
			r.lastToolSig = ""

			r.persist(lctx)
			return r.step(ctx, lctx, depth+1)

		} else if r.repeatCount == 2 {
			fmt.Printf("\033[33m⚠️ Loop detected. Injecting reflection nudge into tool results.\033[0m\n")
			// Do not append a 'user' role message here — we will attach the warning directly into tool responses below
		}

		type toolResult struct {
			id      string
			content string
		}

		resultsChan := make(chan toolResult, len(assistantMsg.ToolCalls))
		var wg sync.WaitGroup

		for _, tc := range assistantMsg.ToolCalls {
			sig := toolCallSignature(tc)

			if isDuplicateToolCall(*lctx.Messages, sig) {
				duplicateErr := fmt.Sprintf(
					"SYSTEM ERROR: Duplicate call to '%s' with parameters '%s' blocked. "+
						"This operation previously failed or produced no new information. "+
						"DO NOT repeat this tool call. Use directory listing or pattern search to discover the correct parameters.",
					tc.Function.Name, tc.Function.Arguments,
				)
				*lctx.Messages = append(*lctx.Messages, types.Message{
					Role:       "tool",
					Name:       tc.Function.Name,
					Content:    duplicateErr,
					ToolCallID: tc.ID,
				})
				continue
			}

			toolResult := ExecuteToolCall(ctx, lctx, tc)

			// If repeat count was 2, append the reflection warning directly to the tool output
			if r.repeatCount == 2 {
				toolResult += fmt.Sprintf("\n\n[SYSTEM WARNING]: Do not repeat call to '%s'. Try a different tool or approach.", tc.Function.Name)
			}

			*lctx.Messages = append(*lctx.Messages, types.Message{
				Role:       "tool",
				Name:       tc.Function.Name,
				Content:    toolResult,
				ToolCallID: tc.ID,
			})
		}

		wg.Wait()
		close(resultsChan)

		for res := range resultsChan {
			*lctx.Messages = append(*lctx.Messages, types.Message{
				Role:       "tool",
				ToolCallID: res.id,
				Content:    res.content,
			})
		}

		r.persist(lctx)

		return r.step(ctx, lctx, depth+1)
	}
	return nil
}

func (r *ReActLoop) persist(lctx *LoopContext) {
	if lctx.SessionDir != "" {
		SaveSessionHistory(lctx.SessionDir, *lctx.Messages)
	}
}
