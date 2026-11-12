package agent

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"regexp"
	"strings"
	"time"

	"gobot/pkg/config"
	"gobot/pkg/prompts"
	"gobot/pkg/types"
)

const (
	// buildTestLogBytes is the archive threshold specifically for build/test logs,
	// distinct from the general bulky cap: these logs are the ones the reducer
	// extracts error lines from, so they archive earlier.
	buildTestLogBytes = 4096
	// reducerTimeoutSec / reducerTimeout bound the auxiliary reduction call.
	reducerTimeoutSec = 30
	reducerTimeout    = 30 * time.Second
	// reducerMaxTokens keeps the extraction tiny (verbatim error lines only).
	reducerMaxTokens = 512
	// maxReducerInputBytes bounds what is sent to the micro reducer. A log larger
	// than this is not reduced (the preview is kept) rather than overflowing the
	// micro window.
	maxReducerInputBytes = 128 << 10
	// maxVerifiedQuotes caps the receipt size.
	maxVerifiedQuotes = 40
)

var buildTestPattern = regexp.MustCompile(`(?i)\b(go\s+(build|test|vet)|cargo\s+(build|test)|make\b|npm\s+(test|run|ci)|pytest|bazel\s+(build|test)|tsc\b|gradle|mvn\b)`)

// isBuildTestLog classifies a bulky command result as a build/test log from the
// tool name and its command argument. Only these get the 4 KiB threshold and the
// error-line reduction.
func isBuildTestLog(toolName, rawArgs string) bool {
	switch toolName {
	case "run_terminal_command", "shell_exec", "edit_and_verify":
	default:
		return false
	}
	var args struct {
		Command string `json:"command"`
	}
	if json.Unmarshal([]byte(rawArgs), &args) != nil {
		return false
	}
	return buildTestPattern.MatchString(args.Command)
}

// reduceArchivedLog reduces an archived build/test log from its saved bytes (never
// the truncated preview) using the micro reducer route, and returns a receipt of
// only the lines the deterministic verifier confirmed are verbatim substrings of
// the artifact. ok=false means "keep the preview": no cheaper route exists, the
// log is too large for the reducer window, the call failed, or nothing verified.
// It never deletes data and never makes a model call when there is no separate
// (cheaper) route.
func reduceArchivedLog(ctx context.Context, lctx *LoopContext, store *ArtifactStore, artifactID, handle string) (string, []string, bool) {
	if lctx == nil || lctx.ModelsConfig == nil || lctx.LLMClient == nil || lctx.ModelID == nil || store == nil {
		return "", nil, false
	}
	route, err := ResolveAuxRoute(lctx.ModelsConfig, config.AuxReducer, lctx.LLMClient, *lctx.ModelID, nil, reducerTimeoutSec)
	if err != nil || !route.SeparateRoute || route.Client == nil {
		return "", nil, false // no cheaper route: make no model call, keep the preview
	}
	return reduceWithRoute(ctx, route, lctx, store, artifactID, handle)
}

// reduceWithRoute runs the reduction over an already-resolved separate reducer
// route. It is split out so tests can inject a fake reducer client.
func reduceWithRoute(ctx context.Context, route AuxRoute, lctx *LoopContext, store *ArtifactStore, artifactID, handle string) (string, []string, bool) {
	file, info, err := store.Open(artifactID)
	if err != nil || info.Size() > maxReducerInputBytes {
		return "", nil, false
	}
	data, readErr := io.ReadAll(io.LimitReader(file, maxReducerInputBytes+1))
	_ = file.Close()
	if readErr != nil || len(data) > maxReducerInputBytes {
		return "", nil, false
	}

	req := types.ChatRequest{
		Model: route.ModelID,
		Messages: []types.Message{
			{Role: "system", Content: prompts.ReducerSingleShotPrompt()},
			{Role: "user", Content: string(data)},
		},
		Temperature:    0,
		TemperatureSet: true,
		MaxTokens:      reducerMaxTokens,
	}
	req = PrepareRequestMetadata(req, types.RequestIdentity{SessionID: loopSessionID(lctx)})

	callCtx, cancel := context.WithTimeout(ctx, reducerTimeout)
	defer cancel()
	resp, err := route.Client.CallLLM(callCtx, req)
	if err != nil || resp == nil || len(resp.Choices) == 0 || len(resp.Choices[0].Message.ToolCalls) > 0 {
		return "", nil, false
	}
	out := CleanModelResponseContent(resp.Choices[0].Message.Content)
	if strings.TrimSpace(out) == "" || strings.TrimSpace(out) == "NO_ERROR" {
		return "", nil, false
	}
	verified := verifyQuotedLines(out, data)
	if len(verified) == 0 {
		return "", nil, false // nothing verified: degrade to the preview, never drop data
	}
	receipt := fmt.Sprintf("=== Reduced build/test log (artifact %s) ===\n%s\n[%d verified error lines from a %d-byte log; page the full log with read_tool_artifact id=%s]",
		handle, strings.Join(verified, "\n"), len(verified), info.Size(), handle)
	return receipt, verified, true
}

// verifyQuotedLines keeps only model-output lines that are verbatim substrings of
// the archived bytes. Fabricated or paraphrased lines (absent from the artifact)
// are dropped, so a receipt can never introduce text that was not in the log.
func verifyQuotedLines(modelOut string, source []byte) []string {
	src := string(source)
	seen := map[string]bool{}
	var kept []string
	for _, line := range strings.Split(modelOut, "\n") {
		trimmed := strings.TrimSpace(line)
		if trimmed == "" || seen[trimmed] {
			continue
		}
		if strings.Contains(src, trimmed) {
			seen[trimmed] = true
			kept = append(kept, trimmed)
			if len(kept) >= maxVerifiedQuotes {
				break
			}
		}
	}
	return kept
}
