package main

import (
	"context"
	"errors"
	"fmt"
	"io"
	"strings"
	"sync"
	"unicode/utf8"

	"gobot/pkg/agent"
	"gobot/pkg/types"
)

const maxQueuedTurnInputs = 16
const maxQueuedTurnBytes = 1 << 20

// turnController owns input submitted while a model turn is running. The loop
// consumes it only through AtSafePoint, after the previous tool batch is paired
// and persisted. The active loop remains the only writer of canonical history.
type turnController struct {
	mu                   sync.Mutex
	queued               []string
	queuedBytes          int
	draft                string
	inspect              *inspectCommands
	output               io.Writer
	fusionTransitionLoop *agent.LoopContext
}

func newTurnController(inspect *inspectCommands, output io.Writer) *turnController {
	if output == nil {
		output = io.Discard
	}
	return &turnController{inspect: inspect, output: output}
}

func (c *turnController) QueueInput(input string) error {
	if strings.TrimSpace(input) == "" {
		return nil
	}
	if len(input) > maxQueuedTurnBytes {
		return fmt.Errorf("input exceeds the %d-byte queue limit", maxQueuedTurnBytes)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.queued) >= maxQueuedTurnInputs {
		return fmt.Errorf("input queue is full (%d items)", maxQueuedTurnInputs)
	}
	if c.queuedBytes+len(input) > maxQueuedTurnBytes {
		return fmt.Errorf("input queue is full (%d-byte limit)", maxQueuedTurnBytes)
	}
	c.queued = append(c.queued, input)
	c.queuedBytes += len(input)
	return nil
}

func (c *turnController) QueueLength() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.queued)
}

func (c *turnController) SetDraft(draft string) {
	// Bound the draft to the queue's 1 MiB limit so an unbounded editor buffer
	// cannot grow without limit. Truncate on a rune boundary, never mid-rune.
	if len(draft) > maxQueuedTurnBytes {
		cutoff := maxQueuedTurnBytes
		for cutoff > 0 && !utf8.RuneStart(draft[cutoff]) {
			cutoff--
		}
		draft = draft[:cutoff]
	}
	c.mu.Lock()
	c.draft = draft
	c.mu.Unlock()
}

func (c *turnController) TakeDraft() string {
	c.mu.Lock()
	defer c.mu.Unlock()
	draft := c.draft
	c.draft = ""
	return draft
}

// Pending returns the FIFO inputs that did not reach a safe point before the
// active turn ended. The caller must route slash commands as commands and user
// text as the next turn's prompt.
func (c *turnController) Pending() []string {
	c.mu.Lock()
	defer c.mu.Unlock()
	result := append([]string(nil), c.queued...)
	c.queued = nil
	c.queuedBytes = 0
	return result
}

func (c *turnController) AtSafePoint(ctx context.Context, lctx *agent.LoopContext) error {
	if c == nil || lctx == nil {
		return nil
	}
	if c.fusionTransitionLoop == lctx {
		return nil
	}
	for {
		c.mu.Lock()
		if len(c.queued) == 0 {
			c.mu.Unlock()
			return nil
		}
		input := c.queued[0]
		c.mu.Unlock()
		if err := ctx.Err(); err != nil {
			return err
		}
		if strings.HasPrefix(strings.TrimSpace(input), "/") {
			if c.inspect != nil {
				// Command handlers receive only the input text and the output
				// writer, never the loop context, so a queued slash command can
				// never append to or persist canonical history from the safe
				// point; the active loop stays the sole history writer.
				fusionTransition := queuedFusionTransition(input, c.inspect.fusion)
				handled, err := c.inspect.handleInput(input, c.output)
				if err != nil {
					fmt.Fprintf(c.output, "Command error: %v\n", err)
				} else if !handled {
					fmt.Fprintf(c.output, "Unknown command: %s\n", strings.Fields(input)[0])
				} else if fusionTransition && c.inspect.fusion.enabled != nil {
					c.mu.Lock()
					c.fusionTransitionLoop = lctx
					c.mu.Unlock()
					c.dropHead(input)
					return nil
				}
			}
			c.dropHead(input)
			continue
		}
		if lctx.Messages == nil {
			return errors.New("session history is unavailable")
		}
		enriched, _, err := agent.EnrichPromptWithFileContextChecked(ctx, lctx, input)
		if err != nil {
			fmt.Fprintf(c.output, "Queued input retained for retry: context selection failed: %v\n", err)
			return nil
		}
		proposed := append(append([]types.Message(nil), (*lctx.Messages)...), types.Message{Role: "user", Content: enriched})
		definitions, err := lctx.ToolDefinitions()
		if err != nil {
			fmt.Fprintf(c.output, "Queued input retained for retry: %v\n", err)
			return nil
		}
		reserve := min(4096, lctx.MaxContextLength/3)
		if lctx.MaxContextLength <= 0 {
			reserve = 4096
		}
		if reserve < 1 {
			reserve = 1
		}
		if _, err := agent.CalculateDynamicMaxTokens(proposed, definitions, lctx.MaxContextLength, reserve); err != nil {
			fmt.Fprintf(c.output, "Queued input retained for retry: context budget exceeded: %v\n", err)
			return nil
		}
		*lctx.Messages = proposed
		if lctx.SessionDir != "" {
			if err := agent.SaveSessionHistory(lctx.SessionDir, *lctx.Messages); err != nil {
				*lctx.Messages = (*lctx.Messages)[:len(*lctx.Messages)-1]
				fmt.Fprintf(c.output, "Queued input retained for retry: could not persist history: %v\n", err)
				return nil
			}
		}
		c.dropHead(input)
	}
}

func queuedFusionTransition(input string, command *fusionCommand) bool {
	if command == nil || command.enabled == nil {
		return false
	}
	parts := strings.Fields(input)
	if len(parts) != 2 || !strings.EqualFold(parts[0], "/fusion") {
		return false
	}
	wasEnabled := command.enabled()
	switch strings.ToLower(parts[1]) {
	case "on":
		return !wasEnabled
	case "off":
		return wasEnabled
	default:
		return false
	}
}

func (c *turnController) dropHead(expected string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if len(c.queued) == 0 || c.queued[0] != expected {
		return
	}
	c.queued = append([]string(nil), c.queued[1:]...)
	c.queuedBytes -= len(expected)
}
