package agent

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	gobotTools "gobot/pkg/tools"
	"gobot/pkg/types"
)

func TestQwenParserRegressionCorpus(t *testing.T) {
	path := filepath.Join("..", "..", "testdata", "qwen_protocol.json")
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var cases []struct {
		Name            string `json:"name"`
		Input           string `json:"input"`
		ExpectedContent string `json:"expected_content"`
		ExpectedCalls   []struct {
			Name      string         `json:"name"`
			Arguments map[string]any `json:"arguments"`
		} `json:"expected_calls"`
	}
	if err := json.Unmarshal(data, &cases); err != nil {
		t.Fatal(err)
	}
	for _, test := range cases {
		t.Run(test.Name, func(t *testing.T) {
			calls, content := ParseQwenToolCalls(test.Input)
			if content != test.ExpectedContent {
				t.Fatalf("content=%q, want %q", content, test.ExpectedContent)
			}
			if len(calls) != len(test.ExpectedCalls) {
				t.Fatalf("got %d calls, want %d", len(calls), len(test.ExpectedCalls))
			}
			for i, call := range calls {
				if call.Function.Name != test.ExpectedCalls[i].Name {
					t.Errorf("call %d name=%q, want %q", i, call.Function.Name, test.ExpectedCalls[i].Name)
				}
				var args map[string]any
				if err := json.Unmarshal([]byte(call.Function.Arguments), &args); err != nil {
					t.Fatalf("call %d arguments are invalid JSON: %v", i, err)
				}
				if !reflect.DeepEqual(args, test.ExpectedCalls[i].Arguments) {
					t.Errorf("call %d arguments=%#v, want %#v", i, args, test.ExpectedCalls[i].Arguments)
				}
				if call.ID == "" || call.Type != "function" {
					t.Errorf("call %d has incomplete metadata: %+v", i, call)
				}
			}
		})
	}
}

func TestQwenSchemaTypingKeepsNumericLookingStrings(t *testing.T) {
	content := `<tool_call>
<function=submit>
<parameter=text>
123
</parameter>
<parameter=count>
123
</parameter>
<parameter=enabled>
true
</parameter>
<parameter=unknown>
456
</parameter>
<parameter=payload>
{"items":[1,2]}
</parameter>
</function>
</tool_call>`
	schemas := map[string]json.RawMessage{"submit": json.RawMessage(`{"type":"object","properties":{"text":{"type":"string"},"count":{"type":"integer"},"enabled":{"type":"boolean"},"payload":{"type":"object"},"unknown":{}}}`)}
	calls, cleaned := ParseQwenToolCallsWithSchemas(content, schemas)
	if cleaned != "" || len(calls) != 1 {
		t.Fatalf("cleaned=%q calls=%d", cleaned, len(calls))
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &args); err != nil {
		t.Fatal(err)
	}
	if args["text"] != "123" || args["count"] != float64(123) || args["enabled"] != true || args["unknown"] != "456" {
		t.Fatalf("schema-aware argument types/values=%#v", args)
	}
	if !reflect.DeepEqual(args["payload"], map[string]any{"items": []any{float64(1), float64(2)}}) {
		t.Fatalf("payload=%#v", args["payload"])
	}
}

func TestQwenSchemaUnionTypesAndIntegerValidation(t *testing.T) {
	tests := []struct {
		value  string
		types  []string
		valid  bool
		result string
	}{
		{"-12", []string{"integer"}, true, `-12`},
		{"-1.5", []string{"integer"}, false, ""},
		{"-1e2", []string{"integer"}, false, ""},
		{"null", []string{"integer", "null"}, true, `null`},
		{"null", []string{"string"}, true, `"null"`},
		{"false", []string{"boolean", "null"}, true, `false`},
		{"[1,2]", []string{"array", "null"}, true, `[1,2]`},
		{"12", []string{"string", "integer"}, true, `"12"`},
	}
	for _, test := range tests {
		got, ok := qwenValueJSON(test.value, test.types)
		if ok != test.valid || string(got) != test.result {
			t.Errorf("qwenValueJSON(%q, %v) = (%s, %v), want (%s, %v)", test.value, test.types, got, ok, test.result, test.valid)
		}
	}

	for _, schema := range []string{
		`{"type":["integer","null"]}`,
		`{"oneOf":[{"type":"integer"},{"type":"null"}]}`,
		`{"anyOf":[{"type":"boolean"},{"type":"null"}]}`,
	} {
		types := qwenSchemaTypes(json.RawMessage(schema))
		if len(types) < 2 {
			t.Errorf("schema alternatives %s produced types %v", schema, types)
		}
	}
}

func TestQwenJSONValidationBoundsNesting(t *testing.T) {
	tooDeep := strings.Repeat("[", 130) + "0" + strings.Repeat("]", 130)
	if qwenValidJSONNoDuplicateKeys(tooDeep) {
		t.Fatal("accepted JSON nested beyond the parser limit")
	}
	if !qwenValidJSONNoDuplicateKeys(strings.Repeat("[", 128) + "0" + strings.Repeat("]", 128)) {
		t.Fatal("rejected JSON at the configured nesting limit")
	}
}

func TestQwenParserLeavesMalformedDuplicateAndReasoningCallsInert(t *testing.T) {
	malformed := []string{
		`<tool_call><function=lookup><parameter=x>1</function></tool_call>`,
		`<tool_call><function=lookup><parameter=x>
1
</parameter><parameter=x>
2
</parameter></function></tool_call>`,
		`<tool_call><function=lookup><parameter=x>
{"v":1,"v":2}
</parameter></function></tool_call>`,
		`<tool_call><function=lookup><parameter=x>
true
</parameter>`,
		`<tool_call><function=lookup><parameter=x>
<parameter=y>
</parameter></function></tool_call>`,
	}
	for _, input := range malformed {
		calls, cleaned := ParseQwenToolCalls(input)
		if len(calls) != 0 || cleaned != input {
			t.Errorf("malformed input became executable or changed: calls=%v content=%q", calls, cleaned)
		}
	}

	input := "<think>not a call: <tool_call><function=delete><parameter=path>\nx\n</parameter></function></tool_call></think>\n```xml\n<tool_call><function=delete></function></tool_call>\n```"
	calls, cleaned := ParseQwenToolCalls(input)
	if len(calls) != 0 || cleaned != input {
		t.Fatalf("reasoning/fenced protocol examples parsed: calls=%v content=%q", calls, cleaned)
	}
}

func TestQwenAdapterFactoryAndRequestSchemas(t *testing.T) {
	adapter, ok := GetToolAdapter("Qwen/Qwen3.8-27B-A3B").(*QwenAdapter)
	if !ok {
		t.Fatalf("Qwen adapter factory returned %T", GetToolAdapter("Qwen/Qwen3.8-27B-A3B"))
	}
	definitions := []gobotTools.ToolDefinition{{Function: gobotTools.FunctionDef{
		Name: "lookup", Parameters: map[string]any{"type": "object", "properties": map[string]any{"count": map[string]any{"type": "integer"}}},
	}}}
	calls, _ := ParseToolCallsForRequest(adapter, `<tool_call><function=lookup>
<parameter=count>
12
</parameter></function></tool_call>`, definitions)
	if len(calls) != 1 || calls[0].Function.Arguments != `{"count":12}` {
		t.Fatalf("schema-aware request parse=%+v", calls)
	}

	history := []types.Message{{Role: "assistant", ReasoningContent: "thinking", ToolCalls: []types.ToolCall{{ID: "call-7", Type: "function", Function: types.ToolCallFunction{Name: "lookup", Arguments: `{"count":12}`}}}}, {Role: "tool", ToolCallID: "call-7", Name: "lookup", Content: "found"}}
	prepared := adapter.PrepareMessagesForRequest(history)
	if !reflect.DeepEqual(prepared, history) {
		t.Fatalf("Qwen adapter modified canonical structured history: %#v", prepared)
	}
}
