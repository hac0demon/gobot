package tools

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os/exec"
	"regexp"
	"strings"
)

const (
	maxFetchBytes     = 1 << 20 // 1 MiB response-body cap per fetch
	maxFetchRedirects = 5
)

// --- Helper HTML text stripper ---
func stripHTML(html string) string {
	re := regexp.MustCompile(`<[^>]*>`)
	text := re.ReplaceAllString(html, " ")
	spaces := regexp.MustCompile(`\s+`)
	return strings.TrimSpace(spaces.ReplaceAllString(text, " "))
}

// validateFetchURL rejects anything but http/https so a tool cannot be pointed at
// file:// or other local schemes.
func validateFetchURL(raw string) (*url.URL, error) {
	u, err := url.Parse(raw)
	if err != nil {
		return nil, fmt.Errorf("invalid URL %q: %w", raw, err)
	}
	if u.Scheme != "http" && u.Scheme != "https" {
		return nil, fmt.Errorf("unsupported URL scheme %q; only http and https are allowed", u.Scheme)
	}
	if u.Host == "" {
		return nil, fmt.Errorf("URL %q has no host", raw)
	}
	return u, nil
}

// newFetchClient limits redirect hops and re-validates the scheme on every hop so
// a redirect cannot downgrade to a local scheme (SSRF).
func newFetchClient() *http.Client {
	return &http.Client{
		CheckRedirect: func(req *http.Request, via []*http.Request) error {
			if len(via) > maxFetchRedirects {
				return http.ErrUseLastResponse
			}
			if req.URL.Scheme != "http" && req.URL.Scheme != "https" {
				return fmt.Errorf("refusing redirect to unsupported scheme %q", req.URL.Scheme)
			}
			return nil
		},
	}
}

// fetchBounded performs a GET/POST with a bounded body read so an unbounded
// response cannot exhaust memory. It returns the body, status, and final URL.
func fetchBounded(ctx context.Context, client *http.Client, rawURL, method string, payload io.Reader) ([]byte, int, string, error) {
	u, err := validateFetchURL(rawURL)
	if err != nil {
		return nil, 0, "", err
	}
	if method == "" {
		method = "GET"
	}
	req, err := http.NewRequestWithContext(ctx, strings.ToUpper(method), u.String(), payload)
	if err != nil {
		return nil, 0, "", fmt.Errorf("error crafting request: %w", err)
	}
	req.Header.Set("User-Agent", "GoBot-Agent/1.0")
	resp, err := client.Do(req)
	if err != nil {
		return nil, 0, "", fmt.Errorf("HTTP request failed: %w", err)
	}
	defer resp.Body.Close()
	data, readErr := io.ReadAll(io.LimitReader(resp.Body, int64(maxFetchBytes)+1))
	if readErr != nil {
		return nil, resp.StatusCode, resp.Request.URL.String(), fmt.Errorf("failed reading response: %w", readErr)
	}
	return data, resp.StatusCode, resp.Request.URL.String(), nil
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

	body, _, _, err := fetchBounded(ctx, newFetchClient(), searchURL, "GET", nil)
	if err != nil {
		return "", err
	}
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

	body, _, _, err := fetchBounded(ctx, newFetchClient(), args.URL, "GET", nil)
	if err != nil {
		return "", err
	}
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
					"url": map[string]any{"type": "string", "description": "HTTP/HTTPS URL to read."},
					"element_type": map[string]any{
						"type":        "string",
						"description": "node type: 'links', 'images', or 'tables'.",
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

	body, _, _, err := fetchBounded(ctx, newFetchClient(), args.URL, "GET", nil)
	if err != nil {
		return "", err
	}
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
// CurlTool downloads to disk inside the workspace. An empty WorkspaceRoot
// resolves to the process working directory, matching the apply_patch root.
type CurlTool struct {
	WorkspaceRoot string
}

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
	if err := ctx.Err(); err != nil {
		return "", err
	}
	var args struct {
		URL     string `json:"url"`
		Method  string `json:"method"`
		Output  string `json:"output"`
		Payload string `json:"payload"`
	}
	if err := json.Unmarshal(rawArgs, &args); err != nil {
		return "", err
	}

	var reqBody io.Reader
	if args.Payload != "" {
		reqBody = bytes.NewBufferString(args.Payload)
	}

	data, status, finalURL, err := fetchBounded(ctx, newFetchClient(), args.URL, args.Method, reqBody)
	if err != nil {
		return "", err
	}

	if args.Output != "" {
		target, err := containWriteTarget(t.WorkspaceRoot, args.Output)
		if err != nil {
			return "", err
		}
		if err := ensureWritableParent(target); err != nil {
			return "", fmt.Errorf("error preparing directory: %w", err)
		}
		if err := atomicPatchWrite(target, data, fileModeForWrite(target)); err != nil {
			return "", fmt.Errorf("failed to write output file '%s': %w", args.Output, err)
		}
		return fmt.Sprintf("Successfully saved %d bytes from '%s' to '%s'.", len(data), finalURL, args.Output), nil
	}

	outStr := string(data)
	if len(outStr) > 4000 {
		outStr = outStr[:4000] + "\n... [response body truncated]"
	}
	return fmt.Sprintf("HTTP %d:\n%s", status, outStr), nil
}
