package agent

import (
	"context"
	"fmt"
	"gobot/pkg/types"
	"regexp"
	"strings"
	"sync"
	"time"

	"gobot/pkg/acp"
)

type ReActLoop struct {
	MaxDepth    int
	lastToolSig string
	repeatCount int
}

func NewReActLoop(maxDepth int) *ReActLoop {
	return &ReActLoop{MaxDepth: maxDepth}
}

func (r *ReActLoop) Run(ctx context.Context, lctx *LoopContext) error {
	r.lastToolSig = ""
	r.repeatCount = 0

	if len(*lctx.Messages) > 0 {
		lastIdx := len(*lctx.Messages) - 1
		if (*lctx.Messages)[lastIdx].Role == "user" {
			(*lctx.Messages)[lastIdx].Content = EnrichPromptWithFileContext((*lctx.Messages)[lastIdx].Content)
		}
	}

	err := r.step(ctx, lctx, 0)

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
	if (depth >= escalationThreshold || ShouldEscalateTier(lastUserPrompt, 1500)) &&
		lctx.ModelsConfig != nil &&
		lctx.ModelsConfig.ComplexLocalModel != "" &&
		*lctx.ModelID == lctx.ModelsConfig.DefaultLocalModel {

		*lctx.ModelID = lctx.ModelsConfig.ComplexLocalModel
		lctx.HTTPClient.Timeout = 1200 * time.Second

		fmt.Printf("\033[33m🔄 [Threshold Exceeded at depth %d] Escalating model tier -> [%s]\033[0m\n", depth, *lctx.ModelID)
		*lctx.Messages = append(*lctx.Messages, types.Message{
			Role:    "user",
			Content: "[SYSTEM REFLECTION DIRECTIVE]: Step back, re-evaluate previous errors, and execute a refined strategy.",
		})
	}

	if depth >= r.MaxDepth {
		if r.MaxDepth <= 4 {
			return fmt.Errorf("fast probe depth limit reached (%d/%d)", depth, r.MaxDepth)
		}

		fmt.Println("\033[31m⚠️ Max depth reached. Delegating via ACP...\033[0m")
		lastUserMsg := "Task stalled in local loop. Complete remaining steps."
		for i := len(*lctx.Messages) - 1; i >= 0; i-- {
			if (*lctx.Messages)[i].Role == "user" && !strings.HasPrefix((*lctx.Messages)[i].Content, "[SYSTEM") {
				lastUserMsg = (*lctx.Messages)[i].Content
				break
			}
		}
		return acp.DelegateTask(ctx, "claude-agent-acp", fmt.Sprintf("%s\n\n%s", (*lctx.Messages)[0].Content, lastUserMsg))
	}

	PruneContextIfNecessary(lctx)

	var toolsDef interface{}
	if lctx.Registry != nil {
		toolsDef = lctx.Registry.GetDefinitions()
	}

	maxTokens, err := CalculateDynamicMaxTokens(*lctx.Messages, toolsDef, lctx.MaxContextLength, 4096)
	if err != nil {
		return fmt.Errorf("context allocation error: %w", err)
	}

	reqPayload := types.ChatRequest{
		Model:       *lctx.ModelID,
		Messages:    *lctx.Messages,
		Tools:       lctx.Registry.GetDefinitions(),
		Temperature: 0.1,
		MaxTokens:   maxTokens,
	}

	chatResp, err := lctx.LLMClient.CallLLM(ctx, reqPayload)
	if err != nil {
		return err
	}

	assistantMsg := chatResp.Choices[0].Message
	assistantMsg.Content = strings.TrimSpace(regexp.MustCompile(`(?s)<think>.*?</think>`).ReplaceAllString(assistantMsg.Content, ""))

	if len(assistantMsg.ToolCalls) == 0 && strings.Contains(assistantMsg.Content, "<|tool_call|>") {
		ParseFallbackToolCalls(&assistantMsg)
	}

	if assistantMsg.Content != "" {
		fmt.Printf("\n%s \033[1mGoBot [%s]:\033[0m %s\n", lctx.Security.GetMode().Emoji(), *lctx.ModelID, assistantMsg.Content)
	}

	*lctx.Messages = append(*lctx.Messages, assistantMsg)
	r.persist(lctx)

	if len(assistantMsg.ToolCalls) > 0 {
		sig := GetToolCallSignature(assistantMsg.ToolCalls)
		if r.lastToolSig == sig {
			r.repeatCount++
		} else {
			r.lastToolSig = sig
			r.repeatCount = 1
		}

		if r.repeatCount >= 2 {
			fmt.Printf("\033[33m⚠️ Loop detected. Injecting reflection nudge.\033[0m\n")
			*lctx.Messages = append(*lctx.Messages, types.Message{
				Role:    "user",
				Content: fmt.Sprintf("[SYSTEM WARNING]: Do not repeat call to '%s'. Try a different tool.", assistantMsg.ToolCalls[0].Function.Name),
			})
			r.repeatCount = 0
		}

		type toolResult struct {
			id      string
			content string
		}

		resultsChan := make(chan toolResult, len(assistantMsg.ToolCalls))
		var wg sync.WaitGroup

		for _, toolCall := range assistantMsg.ToolCalls {
			wg.Add(1)
			go func(tc types.ToolCall) {
				defer wg.Done()
				res := ExecuteToolCall(ctx, lctx, tc)
				resultsChan <- toolResult{id: tc.ID, content: res}
			}(toolCall)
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
