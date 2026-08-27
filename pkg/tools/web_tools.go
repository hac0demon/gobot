package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"os/exec"
	"regexp"
	"strings"
)

// --- Helper HTML text stripper ---
func stripHTML(html string) string {
	re := regexp.MustCompile(`<[^>]*>`)
	text := re.ReplaceAllString(html, " ")
	spaces := regexp.MustCompile(`\s+`)
	return strings.TrimSpace(spaces.ReplaceAllString(text, " "))
}

// --- 1. Web Search Tool ---
type WebSearchTool struct{}

func (t *WebSearchTool) Name() string      { return "web_search" }
func (t *WebSearchTool) IsDangerous() bool { return false }

func (t *WebSearchTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Search the web via DuckDuckGo using 'lynx' or fallback HTTP fetcher.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"query": map[string]any{"type": "string", "description": "Search query terms."},
				},
				"required": []string{"query"},
			},
		},
	}
}

func (t *WebSearchTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		Query string `json:"query"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", err
	}

	searchURL := fmt.Sprintf("https://html.duckduckgo.com/html/?q=%s", url.QueryEscape(args.Query))

	if _, err := exec.LookPath("lynx"); err == nil {
		cmd := exec.CommandContext(ctx, "lynx", "-dump", "-nolist", searchURL)
		out, err := cmd.CombinedOutput()
		if err == nil && len(out) > 0 {
			return strings.TrimSpace(string(out)), nil
		}
	}

	// Fallback HTTP Fetch
	req, _ := http.NewRequestWithContext(ctx, "GET", searchURL, nil)
	req.Header.Set("User-Agent", "Mozilla/5.0 (X11; Linux x86_64) GoBot/1.0")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Sprintf("Web search HTTP request failed: %v", err), nil
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	text := stripHTML(string(body))
	if len(text) > 3000 {
		text = text[:3000] + "\n... [truncated]"
	}
	return text, nil
}

// --- 2. Open URL Tool ---
type OpenURLTool struct{}

func (t *OpenURLTool) Name() string      { return "open_url" }
func (t *OpenURLTool) IsDangerous() bool { return false }

func (t *OpenURLTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Extract text content from a web page using 'lynx' or HTTP reader.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"url": map[string]any{"type": "string", "description": "Complete HTTP/HTTPS URL."},
				},
				"required": []string{"url"},
			},
		},
	}
}

func (t *OpenURLTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		URL string `json:"url"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", err
	}

	if _, err := exec.LookPath("lynx"); err == nil {
		cmd := exec.CommandContext(ctx, "lynx", "-dump", args.URL)
		out, err := cmd.CombinedOutput()
		if err == nil && len(out) > 0 {
			res := string(out)
			if len(res) > 5000 {
				res = res[:5000] + "\n... [content truncated]"
			}
			return res, nil
		}
	}

	req, _ := http.NewRequestWithContext(ctx, "GET", args.URL, nil)
	req.Header.Set("User-Agent", "GoBot-Agent/1.0")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Sprintf("Failed opening URL: %v", err), nil
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	text := stripHTML(string(body))
	if len(text) > 4000 {
		text = text[:4000] + "\n... [truncated]"
	}
	return text, nil
}

// --- 3 & 4. Web Extract & Web Extractor Tools ---
type WebExtractTool struct {
	aliasName string
}

func NewWebExtractTool(name string) *WebExtractTool {
	if name == "" {
		name = "web_extract"
	}
	return &WebExtractTool{aliasName: name}
}

func (t *WebExtractTool) Name() string      { return t.aliasName }
func (t *WebExtractTool) IsDangerous() bool { return false }

func (t *WebExtractTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Extract structured components (links, images, or tables) from an HTML page.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"url": map[string]any{"type": "string", "description": "Target webpage URL."},
					"element_type": map[string]any{
						"type":        "string",
						"description": "Target node type: 'links', 'images', or 'tables'.",
						"enum":        []string{"links", "images", "tables"},
					},
				},
				"required": []string{"url", "element_type"},
			},
		},
	}
}

func (t *WebExtractTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		URL         string `json:"url"`
		ElementType string `json:"element_type"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", err
	}

	req, _ := http.NewRequestWithContext(ctx, "GET", args.URL, nil)
	req.Header.Set("User-Agent", "GoBot-Agent/1.0")
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Sprintf("Failed fetching URL: %v", err), nil
	}
	defer resp.Body.Close()

	body, _ := io.ReadAll(resp.Body)
	htmlStr := string(body)

	var matches []string
	switch strings.ToLower(args.ElementType) {
	case "links":
		re := regexp.MustCompile(`(?i)<a\s+[^>]*href=["']([^"']+)["'][^>]*>(.*?)</a>`)
		sub := re.FindAllStringSubmatch(htmlStr, 100)
		for _, m := range sub {
			matches = append(matches, fmt.Sprintf("Link: %s (%s)", stripHTML(m[2]), m[1]))
		}
	case "images":
		re := regexp.MustCompile(`(?i)<img\s+[^>]*src=["']([^"']+)["'][^>]*>`)
		sub := re.FindAllStringSubmatch(htmlStr, 100)
		for _, m := range sub {
			matches = append(matches, fmt.Sprintf("Image Src: %s", m[1]))
		}
	case "tables":
		re := regexp.MustCompile(`(?is)<table[^>]*>(.*?)</table>`)
		sub := re.FindAllStringSubmatch(htmlStr, 10)
		for idx, m := range sub {
			matches = append(matches, fmt.Sprintf("--- Table #%d ---\n%s", idx+1, stripHTML(m[1])))
		}
	}

	if len(matches) == 0 {
		return fmt.Sprintf("No elements found matching type '%s'.", args.ElementType), nil
	}
	return strings.Join(matches, "\n"), nil
}

// --- 5. Curl Tool ---
type CurlTool struct{}

func (t *CurlTool) Name() string      { return "curl" }
func (t *CurlTool) IsDangerous() bool { return false }

func (t *CurlTool) Definition() ToolDefinition {
	return ToolDefinition{
		Type: "function",
		Function: FunctionDef{
			Name:        t.Name(),
			Description: "Issue HTTP requests or download remote files to disk.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"url":     map[string]any{"type": "string", "description": "HTTP request endpoint URL."},
					"method":  map[string]any{"type": "string", "description": "HTTP Method (GET, POST, PUT, DELETE).", "default": "GET"},
					"output":  map[string]any{"type": "string", "description": "Local file path to save output to (optional)."},
					"payload": map[string]any{"type": "string", "description": "Request body string (optional)."},
				},
				"required": []string{"url"},
			},
		},
	}
}

func (t *CurlTool) Execute(ctx context.Context, rawArgs json.RawMessage) (string, error) {
	var args struct {
		URL     string `json:"url"`
		Method  string `json:"method"`
		Output  string `json:"output"`
		Payload string `json:"payload"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", err
	}

	if args.Method == "" {
		args.Method = "GET"
	}

	var reqBody io.Reader
	if args.Payload != "" {
		reqBody = bytes.NewBufferString(args.Payload)
	}

	req, err := http.NewRequestWithContext(ctx, strings.ToUpper(args.Method), args.URL, reqBody)
	if err != nil {
		return fmt.Sprintf("Error crafting request: %v", err), nil
	}

	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return fmt.Sprintf("HTTP Execution Error: %v", err), nil
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return fmt.Sprintf("Failed reading response: %v", err), nil
	}

	if args.Output != "" {
		if err := os.WriteFile(args.Output, data, 0644); err != nil {
			return fmt.Sprintf("Failed writing output file '%s': %v", args.Output, err), nil
		}
		return fmt.Sprintf("Successfully saved %d bytes from '%s' to '%s'.", len(data), args.URL, args.Output), nil
	}

	outStr := string(data)
	if len(outStr) > 4000 {
		outStr = outStr[:4000] + "\n... [response body truncated]"
	}
	return fmt.Sprintf("HTTP %d:\n%s", resp.StatusCode, outStr), nil
}
