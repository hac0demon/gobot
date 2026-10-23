package agent

import (
	"bytes"
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"sync/atomic"
	"time"

	"gobot/pkg/types"
)

const gemmaStringMarker = `<|"|>`

var toolCallSequence atomic.Uint64

// ParseGemmaToolCalls reads only explicit native tool markers. Argument strings
// remain JSON text so the tool execution layer can own decoding and validation.
func ParseGemmaToolCalls(content string) ([]types.ToolCall, string) {
	var calls []types.ToolCall
	var opaqueCalls [][2]int
	var visible strings.Builder
	for pos := 0; pos < len(content); {
		start, openLen := findGemmaCallStart(content, pos)
		if start < 0 {
			visible.WriteString(content[pos:])
			break
		}
		visible.WriteString(content[pos:start])
		scanContent := maskQwenRanges(content, opaqueCalls)
		if protocolExampleAt(scanContent, start) {
			visible.WriteString(content[start : start+openLen])
			pos = start + openLen
			continue
		}
		bodyStart := start + openLen
		i := bodyStart
		for i < len(content) && isSpace(content[i]) {
			i++
		}
		if !strings.HasPrefix(content[i:], "call:") {
			visible.WriteString(content[start:bodyStart])
			pos = bodyStart
			continue
		}
		nameStart := i + len("call:")
		i = nameStart
		for i < len(content) && (isNameChar(content[i])) {
			i++
		}
		if i == nameStart || i >= len(content) || content[i] != '{' {
			visible.WriteString(content[start:bodyStart])
			pos = bodyStart
			continue
		}
		name := content[nameStart:i]
		parser := gemmaValueParser{s: content, i: i}
		value, err := parser.parseValue()
		object, ok := value.(map[string]any)
		if err != nil || !ok {
			// Keep malformed explicit markup visible, and never make it executable.
			visible.WriteString(content[start:bodyStart])
			pos = bodyStart
			continue
		}
		end := parser.i
		for end < len(content) && isSpace(content[end]) {
			end++
		}
		closeLen := findGemmaCallEnd(content, end)
		if closeLen == 0 {
			visible.WriteString(content[start:parser.i])
			pos = parser.i
			continue
		}
		args, err := json.Marshal(object)
		if err != nil {
			visible.WriteString(content[start:parser.i])
			pos = parser.i
			continue
		}
		calls = append(calls, types.ToolCall{ID: newProtocolToolCallID(), Type: "function", Function: types.ToolCallFunction{Name: name, Arguments: string(args)}})
		opaqueCalls = append(opaqueCalls, [2]int{start, end + closeLen})
		pos = end + closeLen
	}
	return calls, strings.TrimSpace(visible.String())
}

func findGemmaCallStart(content string, from int) (int, int) {
	actual := strings.Index(content[from:], "<|tool_call>")
	legacy := strings.Index(content[from:], "<|tool_call|>")
	if actual < 0 && legacy < 0 {
		return -1, 0
	}
	if actual >= 0 && (legacy < 0 || actual <= legacy) {
		return from + actual, len("<|tool_call>")
	}
	return from + legacy, len("<|tool_call|>")
}

func findGemmaCallEnd(content string, from int) int {
	actual := "<tool_call|>"
	legacy := "<|tool_call|>"
	if strings.HasPrefix(content[from:], actual) {
		return len(actual)
	}
	if strings.HasPrefix(content[from:], legacy) {
		return len(legacy)
	}
	return 0
}

// ParseHermesToolCalls parses Mellum's explicit XML-like tool-call envelope.
func ParseHermesToolCalls(content string) ([]types.ToolCall, string) {
	const open, close = "<tool_call>", "</tool_call>"
	var calls []types.ToolCall
	var opaqueCalls [][2]int
	var visible strings.Builder
	for pos := 0; pos < len(content); {
		start := strings.Index(content[pos:], open)
		if start < 0 {
			visible.WriteString(content[pos:])
			break
		}
		start += pos
		visible.WriteString(content[pos:start])
		scanContent := maskQwenRanges(content, opaqueCalls)
		if protocolExampleAt(scanContent, start) {
			visible.WriteString(open)
			pos = start + len(open)
			continue
		}
		bodyStart := start + len(open)
		decoder := json.NewDecoder(strings.NewReader(content[bodyStart:]))
		var raw json.RawMessage
		if decoder.Decode(&raw) != nil {
			visible.WriteString(content[start:])
			break
		}
		end := bodyStart + int(decoder.InputOffset())
		for end < len(content) && isSpace(content[end]) {
			end++
		}
		if !strings.HasPrefix(content[end:], close) {
			visible.WriteString(content[start:end])
			pos = end
			continue
		}
		var data struct {
			Name      string          `json:"name"`
			Arguments json.RawMessage `json:"arguments"`
		}
		body := strings.TrimSpace(string(raw))
		parseErr := json.Unmarshal([]byte(body), &data)
		args := bytes.TrimSpace(data.Arguments)
		if parseErr != nil || data.Name == "" || len(args) == 0 || !json.Valid(args) || args[0] != '{' {
			visible.WriteString(content[start : end+len(close)])
			pos = end + len(close)
			continue
		}
		calls = append(calls, types.ToolCall{ID: newProtocolToolCallID(), Type: "function", Function: types.ToolCallFunction{Name: data.Name, Arguments: string(args)}})
		opaqueCalls = append(opaqueCalls, [2]int{start, end + len(close)})
		pos = end + len(close)
	}
	return calls, strings.TrimSpace(visible.String())
}

func newProtocolToolCallID() string {
	return fmt.Sprintf("call_%d_%d", time.Now().UnixNano(), toolCallSequence.Add(1))
}

// protocolExampleAt avoids interpreting protocol-looking snippets in fenced
// code or a model's explicit reasoning channel as executable calls.
func protocolExampleAt(content string, pos int) bool {
	prefix := content[:pos]
	if isInsideMarkdownCode(content, pos) {
		return true
	}
	thinkOpen := strings.LastIndex(prefix, "<think>")
	thinkClose := strings.LastIndex(prefix, "</think>")
	if thinkOpen > thinkClose {
		return true
	}
	open := lastReasoningMarker(prefix, "<|channel|>thought")
	for _, channel := range []string{"analysis", "reasoning"} {
		if candidate := lastReasoningMarker(prefix, "<|channel|>"+channel); candidate > open {
			open = candidate
		}
	}
	close := strings.LastIndex(prefix, "<|channel|>")
	if open >= 0 && open >= close {
		return true
	}
	open = lastReasoningMarker(prefix, "<|channel>thought")
	for _, channel := range []string{"analysis", "reasoning"} {
		if candidate := lastReasoningMarker(prefix, "<|channel>"+channel); candidate > open {
			open = candidate
		}
	}
	close = strings.LastIndex(prefix, "<channel|>")
	return open >= 0 && open >= close
}

func lastReasoningMarker(text, marker string) int {
	start := strings.LastIndex(text, marker)
	if start < 0 || !strings.HasSuffix(marker, "thought") {
		return start
	}
	if start+len(marker) == len(text) {
		return -1
	}
	next := text[start+len(marker)]
	if isSpace(next) {
		return start
	}
	return -1
}

func isInsideMarkdownCode(text string, pos int) bool {
	_, inside := markdownCodeSpanAt(text, pos)
	return inside
}

type gemmaValueParser struct {
	s     string
	i     int
	depth int
}

func (p *gemmaValueParser) parseValue() (any, error) {
	p.space()
	if p.depth > 64 {
		return nil, fmt.Errorf("maximum argument nesting exceeded")
	}
	if p.i >= len(p.s) {
		return nil, fmt.Errorf("missing value")
	}
	switch p.s[p.i] {
	case '{':
		return p.parseObject()
	case '[':
		return p.parseArray()
	}
	if strings.HasPrefix(p.s[p.i:], gemmaStringMarker) {
		return p.parseMarkedString()
	}
	if strings.HasPrefix(p.s[p.i:], "`") {
		return p.parseBacktickString()
	}
	start := p.i
	for p.i < len(p.s) && p.s[p.i] != ',' && p.s[p.i] != '}' && p.s[p.i] != ']' {
		p.i++
	}
	atom := strings.TrimSpace(p.s[start:p.i])
	if atom == "" {
		return nil, fmt.Errorf("empty value")
	}
	decoder := json.NewDecoder(strings.NewReader(atom))
	decoder.UseNumber()
	var decoded any
	if decoder.Decode(&decoded) == nil {
		var extra any
		if err := decoder.Decode(&extra); err == io.EOF {
			return decoded, nil
		}
	}
	return nil, fmt.Errorf("invalid unquoted literal %q", atom)
}

func (p *gemmaValueParser) parseMarkedString() (any, error) {
	p.i += len(gemmaStringMarker)
	end := strings.Index(p.s[p.i:], gemmaStringMarker)
	if end < 0 {
		return nil, fmt.Errorf("unterminated string")
	}
	value := p.s[p.i : p.i+end]
	p.i += end + len(gemmaStringMarker)
	return value, nil
}

func (p *gemmaValueParser) parseBacktickString() (any, error) {
	p.i++
	end := strings.IndexByte(p.s[p.i:], '`')
	if end < 0 {
		return nil, fmt.Errorf("unterminated backtick string")
	}
	value := p.s[p.i : p.i+end]
	p.i += end + 1
	return value, nil
}

func (p *gemmaValueParser) parseObject() (any, error) {
	p.depth++
	defer func() { p.depth-- }()
	p.i++
	out := make(map[string]any)
	p.space()
	if p.consume('}') {
		return out, nil
	}
	for {
		p.space()
		key, err := p.parseKey()
		if err != nil {
			return nil, err
		}
		if key == "" {
			return nil, fmt.Errorf("empty object key")
		}
		if _, exists := out[key]; exists {
			return nil, fmt.Errorf("duplicate object key %q", key)
		}
		p.space()
		if !p.consume(':') {
			return nil, fmt.Errorf("expected colon after key")
		}
		value, err := p.parseValue()
		if err != nil {
			return nil, err
		}
		out[key] = value
		p.space()
		if p.consume('}') {
			return out, nil
		}
		if !p.consume(',') {
			return nil, fmt.Errorf("expected comma or object end")
		}
	}
}

func (p *gemmaValueParser) parseArray() (any, error) {
	p.depth++
	defer func() { p.depth-- }()
	p.i++
	out := []any{}
	p.space()
	if p.consume(']') {
		return out, nil
	}
	for {
		value, err := p.parseValue()
		if err != nil {
			return nil, err
		}
		out = append(out, value)
		p.space()
		if p.consume(']') {
			return out, nil
		}
		if !p.consume(',') {
			return nil, fmt.Errorf("expected comma or array end")
		}
	}
}

func (p *gemmaValueParser) parseKey() (string, error) {
	if p.i >= len(p.s) {
		return "", fmt.Errorf("missing key")
	}
	if strings.HasPrefix(p.s[p.i:], gemmaStringMarker) {
		value, err := p.parseMarkedString()
		if err != nil {
			return "", err
		}
		return value.(string), nil
	}
	start := p.i
	for p.i < len(p.s) && p.s[p.i] != ':' {
		p.i++
	}
	if p.i >= len(p.s) {
		return "", fmt.Errorf("unterminated key")
	}
	key := strings.TrimSpace(p.s[start:p.i])
	for i, c := range key {
		valid := c == '_' || c == '-' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || (i > 0 && c >= '0' && c <= '9')
		if !valid {
			return "", fmt.Errorf("invalid object key %q", key)
		}
	}
	return key, nil
}

func (p *gemmaValueParser) space() {
	for p.i < len(p.s) && isSpace(p.s[p.i]) {
		p.i++
	}
}
func (p *gemmaValueParser) consume(c byte) bool {
	if p.i < len(p.s) && p.s[p.i] == c {
		p.i++
		return true
	}
	return false
}
func isSpace(c byte) bool { return c == ' ' || c == '\n' || c == '\r' || c == '\t' }
func isNameChar(c byte) bool {
	return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-'
}
