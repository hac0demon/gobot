package agent

import (
	"encoding/json"
	"fmt"
	"io"
	"strings"
	"unicode"

	"gobot/pkg/types"
)

const (
	qwenToolCallOpen   = "<tool_call>"
	qwenToolCallClose  = "</tool_call>"
	qwenFunctionClose  = "</function>"
	qwenParameterClose = "</parameter>"
)

// ParseQwenToolCalls parses explicit Qwen native tool-call blocks. Without a
// schema, scalar parameter values remain strings; valid JSON objects and arrays
// are retained as structured arguments because their shape is unambiguous.
func ParseQwenToolCalls(content string) ([]types.ToolCall, string) {
	return ParseQwenToolCallsWithSchemas(content, nil)
}

// ParseQwenToolCallsWithSchemas parses Qwen XML-like calls using JSON Schema
// parameter types where available. schemas maps function names to either their
// parameters schema or a complete OpenAI function/tool definition.
func ParseQwenToolCallsWithSchemas(content string, schemas map[string]json.RawMessage) ([]types.ToolCall, string) {
	var calls []types.ToolCall
	var visible strings.Builder
	var opaqueCalls [][2]int
	for pos := 0; pos < len(content); {
		relative := strings.Index(content[pos:], qwenToolCallOpen)
		if relative < 0 {
			visible.WriteString(content[pos:])
			break
		}
		start := pos + relative
		scanContent := maskQwenRanges(content, opaqueCalls)
		if protocolExampleAt(scanContent, start) || qwenInsideThink(scanContent, start) || qwenExamplePrefix(scanContent, start) {
			visible.WriteString(content[pos : start+len(qwenToolCallOpen)])
			pos = start + len(qwenToolCallOpen)
			continue
		}
		visible.WriteString(content[pos:start])
		bodyStart := start + len(qwenToolCallOpen)
		closeRelative := strings.Index(content[bodyStart:], qwenToolCallClose)
		if closeRelative < 0 {
			visible.WriteString(content[start:])
			break
		}
		blockEnd := bodyStart + closeRelative + len(qwenToolCallClose)
		body := content[bodyStart : bodyStart+closeRelative]
		call, ok := parseQwenFunction(body, schemas)
		if !ok {
			// Keep malformed, duplicate-key, and incomplete blocks visible and inert.
			visible.WriteString(content[start:blockEnd])
			pos = blockEnd
			continue
		}
		calls = append(calls, call)
		opaqueCalls = append(opaqueCalls, [2]int{start, blockEnd})
		pos = blockEnd
	}
	return calls, strings.TrimSpace(visible.String())
}

// maskQwenRanges removes already parsed calls from contextual safety scans.
// Literal marker text inside a successful argument must not open a reasoning
// or Markdown region that suppresses later calls.
func maskQwenRanges(content string, ranges [][2]int) string {
	if len(ranges) == 0 {
		return content
	}
	masked := []byte(content)
	for _, bounds := range ranges {
		start, end := bounds[0], bounds[1]
		if start < 0 || end > len(masked) || start > end {
			continue
		}
		for i := start; i < end; i++ {
			if masked[i] != '\n' && masked[i] != '\r' {
				masked[i] = ' '
			}
		}
	}
	return string(masked)
}

func parseQwenFunction(body string, schemas map[string]json.RawMessage) (types.ToolCall, bool) {
	i := skipQwenWhitespace(body, 0)
	const functionPrefix = "<function="
	if !strings.HasPrefix(body[i:], functionPrefix) {
		return types.ToolCall{}, false
	}
	i += len(functionPrefix)
	nameEnd := strings.IndexByte(body[i:], '>')
	if nameEnd <= 0 {
		return types.ToolCall{}, false
	}
	nameEnd += i
	name := body[i:nameEnd]
	if !validQwenName(name) {
		return types.ToolCall{}, false
	}
	i = nameEnd + 1
	var lineOK bool
	if i, lineOK = consumeQwenLineBreak(body, i); !lineOK {
		return types.ToolCall{}, false
	}

	properties := qwenSchemaProperties(schemas[name])
	args := make(map[string]json.RawMessage)
	seen := make(map[string]bool)
	for {
		i = skipQwenWhitespace(body, i)
		if strings.HasPrefix(body[i:], qwenFunctionClose) {
			i += len(qwenFunctionClose)
			if skipQwenWhitespace(body, i) != len(body) {
				return types.ToolCall{}, false
			}
			encoded, err := json.Marshal(args)
			if err != nil {
				return types.ToolCall{}, false
			}
			return types.ToolCall{
				ID: newProtocolToolCallID(), Type: "function",
				Function: types.ToolCallFunction{Name: name, Arguments: string(encoded)},
			}, true
		}

		const parameterPrefix = "<parameter="
		if !strings.HasPrefix(body[i:], parameterPrefix) {
			return types.ToolCall{}, false
		}
		i += len(parameterPrefix)
		parameterEnd := strings.IndexByte(body[i:], '>')
		if parameterEnd <= 0 {
			return types.ToolCall{}, false
		}
		parameterEnd += i
		parameterName := body[i:parameterEnd]
		if !validQwenName(parameterName) || seen[parameterName] {
			return types.ToolCall{}, false
		}
		seen[parameterName] = true
		i = parameterEnd + 1
		var ok bool
		i, ok = consumeQwenLineBreak(body, i)
		if !ok {
			return types.ToolCall{}, false
		}
		valueEndRelative := strings.Index(body[i:], qwenParameterClose)
		if valueEndRelative < 0 {
			return types.ToolCall{}, false
		}
		valueEnd := i + valueEndRelative
		valueText := body[i:valueEnd]
		if strings.Contains(valueText, "<parameter=") || strings.Contains(valueText, "<function=") || strings.Contains(valueText, "</function>") || strings.Contains(valueText, qwenToolCallOpen) {
			return types.ToolCall{}, false
		}
		value := removeQwenFramingLineBreak(valueText)
		typed, ok := qwenValueJSON(value, qwenSchemaTypes(properties[parameterName]))
		if !ok {
			return types.ToolCall{}, false
		}
		args[parameterName] = typed
		i = valueEnd + len(qwenParameterClose)
		if i < len(body) && !isQwenWhitespace(body[i]) && !strings.HasPrefix(body[i:], qwenFunctionClose) && !strings.HasPrefix(body[i:], "<parameter=") {
			return types.ToolCall{}, false
		}
	}
}

func qwenSchemaProperties(raw json.RawMessage) map[string]json.RawMessage {
	if len(raw) == 0 {
		return nil
	}
	var root map[string]json.RawMessage
	if json.Unmarshal(raw, &root) != nil {
		return nil
	}
	if function, ok := root["function"]; ok {
		var functionObject map[string]json.RawMessage
		if json.Unmarshal(function, &functionObject) != nil {
			return nil
		}
		root = functionObject
	}
	if parameters, ok := root["parameters"]; ok {
		if json.Unmarshal(parameters, &root) != nil {
			return nil
		}
	}
	var properties map[string]json.RawMessage
	if json.Unmarshal(root["properties"], &properties) != nil {
		return nil
	}
	return properties
}

func qwenSchemaTypes(raw json.RawMessage) []string {
	var schema struct {
		Type  json.RawMessage   `json:"type"`
		OneOf []json.RawMessage `json:"oneOf"`
		AnyOf []json.RawMessage `json:"anyOf"`
	}
	if json.Unmarshal(raw, &schema) != nil {
		return nil
	}
	var names []string
	if len(schema.Type) > 0 {
		var name string
		if json.Unmarshal(schema.Type, &name) == nil {
			names = append(names, name)
		} else {
			_ = json.Unmarshal(schema.Type, &names)
		}
	}
	for _, alternatives := range [][]json.RawMessage{schema.OneOf, schema.AnyOf} {
		for _, alternative := range alternatives {
			names = append(names, qwenSchemaTypes(alternative)...)
		}
	}
	seen := make(map[string]bool, len(names))
	unique := make([]string, 0, len(names))
	for _, name := range names {
		if name != "" && !seen[name] {
			seen[name] = true
			unique = append(unique, name)
		}
	}
	return unique
}

func qwenValueJSON(value string, schemaTypes []string) (json.RawMessage, bool) {
	trimmed := strings.TrimSpace(value)
	hasType := func(want string) bool {
		for _, schemaType := range schemaTypes {
			if schemaType == want {
				return true
			}
		}
		return false
	}
	// Keep values textual whenever the schema permits strings, unless null is
	// explicitly allowed and the value is the JSON null literal.
	if hasType("string") && !(trimmed == "null" && hasType("null")) || len(schemaTypes) == 1 && schemaTypes[0] == "string" {
		encoded, err := json.Marshal(value)
		return encoded, err == nil
	}
	if len(schemaTypes) == 0 && !strings.HasPrefix(trimmed, "{") && !strings.HasPrefix(trimmed, "[") {
		encoded, err := json.Marshal(value)
		return encoded, err == nil
	}
	if trimmed == "" || !qwenValidJSONNoDuplicateKeys(trimmed) {
		return nil, false
	}
	first := trimmed[0]
	if len(schemaTypes) == 0 {
		return json.RawMessage(trimmed), first == '{' || first == '['
	}
	for _, schemaType := range schemaTypes {
		if qwenJSONMatchesType(trimmed, first, schemaType) {
			return json.RawMessage(trimmed), true
		}
	}
	return nil, false
}

func qwenJSONMatchesType(trimmed string, first byte, schemaType string) bool {
	switch schemaType {
	case "object":
		return first == '{'
	case "array":
		return first == '['
	case "integer":
		return (first == '-' || first >= '0' && first <= '9') && !strings.ContainsAny(trimmed, ".eE")
	case "number":
		return first == '-' || first >= '0' && first <= '9'
	case "boolean":
		return trimmed == "true" || trimmed == "false"
	case "null":
		return trimmed == "null"
	default:
		return false
	}
}

func qwenValidJSONNoDuplicateKeys(raw string) bool {
	decoder := json.NewDecoder(strings.NewReader(raw))
	decoder.UseNumber()
	if err := qwenReadJSONValue(decoder, 0); err != nil {
		return false
	}
	_, err := decoder.Token()
	return err == io.EOF
}

func qwenReadJSONValue(decoder *json.Decoder, depth int) error {
	if depth > 128 {
		return fmt.Errorf("JSON nesting exceeds 128 levels")
	}
	token, err := decoder.Token()
	if err != nil {
		return err
	}
	delimiter, ok := token.(json.Delim)
	if !ok {
		return nil
	}
	switch delimiter {
	case '{':
		seen := make(map[string]bool)
		for decoder.More() {
			keyToken, err := decoder.Token()
			if err != nil {
				return err
			}
			key, ok := keyToken.(string)
			if !ok || seen[key] {
				return io.ErrUnexpectedEOF
			}
			seen[key] = true
			if err := qwenReadJSONValue(decoder, depth+1); err != nil {
				return err
			}
		}
		closing, err := decoder.Token()
		if err != nil || closing != json.Delim('}') {
			return io.ErrUnexpectedEOF
		}
	case '[':
		for decoder.More() {
			if err := qwenReadJSONValue(decoder, depth+1); err != nil {
				return err
			}
		}
		closing, err := decoder.Token()
		if err != nil || closing != json.Delim(']') {
			return io.ErrUnexpectedEOF
		}
	default:
		return io.ErrUnexpectedEOF
	}
	return nil
}

func qwenInsideThink(content string, pos int) bool {
	prefix := content[:pos]
	return strings.LastIndex(prefix, "<think>") > strings.LastIndex(prefix, "</think>")
}

func qwenExamplePrefix(content string, pos int) bool {
	prefix := content[:pos]
	lineStart := strings.LastIndex(prefix, "\n") + 1
	line := strings.ToLower(prefix[lineStart:])
	if strings.Contains(line, "example") || strings.Contains(line, "for instance") {
		return true
	}
	previousEnd := lineStart - 1
	if previousEnd < 0 {
		return false
	}
	previousStart := strings.LastIndex(prefix[:previousEnd], "\n") + 1
	previousLine := strings.ToLower(prefix[previousStart:previousEnd])
	return strings.Contains(previousLine, "example") || strings.Contains(previousLine, "for instance")
}

func validQwenName(name string) bool {
	if name == "" {
		return false
	}
	for i, r := range name {
		if i == 0 {
			if !(r == '_' || unicode.IsLetter(r)) {
				return false
			}
			continue
		}
		if !(r == '_' || r == '-' || r == '.' || r == ':' || unicode.IsLetter(r) || unicode.IsDigit(r)) {
			return false
		}
	}
	return true
}

func skipQwenWhitespace(value string, index int) int {
	for index < len(value) && isQwenWhitespace(value[index]) {
		index++
	}
	return index
}

func isQwenWhitespace(value byte) bool {
	return value == ' ' || value == '\t' || value == '\r' || value == '\n'
}

func consumeQwenLineBreak(value string, index int) (int, bool) {
	if index+1 < len(value) && value[index] == '\r' && value[index+1] == '\n' {
		return index + 2, true
	}
	if index < len(value) && (value[index] == '\n' || value[index] == '\r') {
		return index + 1, true
	}
	return index, false
}

func removeQwenFramingLineBreak(value string) string {
	if strings.HasSuffix(value, "\r\n") {
		return value[:len(value)-2]
	}
	if strings.HasSuffix(value, "\n") || strings.HasSuffix(value, "\r") {
		return value[:len(value)-1]
	}
	return value
}
