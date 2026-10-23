package agent

import (
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"gobot/pkg/types"
)

func TestParseGemmaToolCalls(t *testing.T) {
	tests := []struct {
		name, input string
		wantCalls   int
		wantVisible string
	}{
		{"nested literals and multiline code", "before <|tool_call>call:write_file{path:<|\"|>main.go<|\"|>, count:2, enabled:true, absent:null, tags:[<|\"|>a<|\"|>, 3], meta:{ok:false}, content:<|\"|>func main() {\n  println(\"brace } and { literal\")\n}<|\"|>}<tool_call|> after", 1, "before  after"},
		{"unmarked json is text", `{"command":"echo unsafe"}`, 0, `{"command":"echo unsafe"}`},
		{"malformed call not executable", `<|tool_call|>call:run{command:<|"|>unterminated}`, 0, `<|tool_call|>call:run{command:<|"|>unterminated}`},
		{"closed object without call terminator", `<|tool_call>call:run{command:<|"|>unsafe<|"|>}`, 0, `<|tool_call>call:run{command:<|"|>unsafe<|"|>}`},
		{"invalid literal", `<|tool_call>call:run{command:unquoted value}<tool_call|>`, 0, `<|tool_call>call:run{command:unquoted value}<tool_call|>`},
		{"fenced protocol example", "```text\n<|tool_call>call:run{command:<|\"|>unsafe<|\"|>}<tool_call|>\n```", 0, "```text\n<|tool_call>call:run{command:<|\"|>unsafe<|\"|>}<tool_call|>\n```"},
		{"reasoning protocol example", `<|channel|>analysis<|tool_call>call:run{command:<|"|>unsafe<|"|>}<tool_call|><|channel|>done`, 0, `<|channel|>analysis<|tool_call>call:run{command:<|"|>unsafe<|"|>}<tool_call|><|channel|>done`},
		{"legacy backticks", "<|tool_call|>call:read{path:`file.txt`}<|tool_call|>", 1, ""},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			calls, visible := ParseGemmaToolCalls(tt.input)
			if len(calls) != tt.wantCalls || visible != tt.wantVisible {
				t.Fatalf("calls=%d visible=%q", len(calls), visible)
			}
			if len(calls) > 0 {
				var got map[string]any
				if err := json.Unmarshal([]byte(calls[0].Function.Arguments), &got); err != nil {
					t.Fatal(err)
				}
				if tt.name == "nested literals and multiline code" {
					if got["count"] != float64(2) || got["enabled"] != true || got["absent"] != nil {
						t.Fatalf("scalar types lost: %#v", got)
					}
					if got["content"] != "func main() {\n  println(\"brace } and { literal\")\n}" {
						t.Fatalf("multiline code changed: %#v", got["content"])
					}
					if !reflect.DeepEqual(got["meta"], map[string]any{"ok": false}) {
						t.Fatalf("nested object lost: %#v", got["meta"])
					}
				}
			}
		})
	}
}

func TestProtocolToolCallIDsAreUnique(t *testing.T) {
	input := `<|tool_call>call:read{path:<|"|>x<|"|>}<tool_call|>`
	first, _ := ParseGemmaToolCalls(input)
	second, _ := ParseGemmaToolCalls(input)
	if first[0].ID == second[0].ID {
		t.Fatalf("tool call IDs collided: %q", first[0].ID)
	}
}

func TestGemmaNumbersPreserveIntegerPrecision(t *testing.T) {
	input := `<|tool_call>call:record{positive:9007199254740993, negative:-9007199254740993}<tool_call|>`
	calls, visible := ParseGemmaToolCalls(input)
	if len(calls) != 1 || visible != "" {
		t.Fatalf("calls=%d visible=%q", len(calls), visible)
	}
	var args map[string]any
	decoder := json.NewDecoder(strings.NewReader(calls[0].Function.Arguments))
	decoder.UseNumber()
	if err := decoder.Decode(&args); err != nil {
		t.Fatal(err)
	}
	if got := args["positive"].(json.Number).String(); got != "9007199254740993" {
		t.Errorf("positive integer changed: %s", got)
	}
	if got := args["negative"].(json.Number).String(); got != "-9007199254740993" {
		t.Errorf("negative integer changed: %s", got)
	}
}

func TestGemmaRejectsDuplicateObjectKeys(t *testing.T) {
	for _, input := range []string{
		`<|tool_call>call:record{count:1, count:2}<tool_call|>`,
		`<|tool_call>call:record{nested:{name:<|"|>first<|"|>, name:<|"|>second<|"|>}}<tool_call|>`,
	} {
		calls, visible := ParseGemmaToolCalls(input)
		if len(calls) != 0 || visible != input {
			t.Errorf("duplicate-key call became executable or changed: calls=%+v visible=%q", calls, visible)
		}
	}
}

func TestConsumedToolPayloadDoesNotAffectFollowingCalls(t *testing.T) {
	tests := []struct {
		name  string
		parse func(string) ([]types.ToolCall, string)
		input string
	}{
		{
			name:  "Gemma literal fence and channel marker",
			parse: ParseGemmaToolCalls,
			input: "<|tool_call>call:write{content:<|\"|>literal ``` and <|channel|>analysis<|\"|>}<tool_call|><|tool_call>call:read{path:<|\"|>x<|\"|>}<tool_call|>",
		},
		{
			name:  "Hermes literal fence and channel marker",
			parse: ParseHermesToolCalls,
			input: "<tool_call>{\"name\":\"write\",\"arguments\":{\"content\":\"literal ``` and <|channel|>analysis\"}}</tool_call><tool_call>{\"name\":\"read\",\"arguments\":{\"path\":\"x\"}}</tool_call>",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			calls, visible := tt.parse(tt.input)
			if len(calls) != 2 || visible != "" {
				t.Fatalf("calls=%d visible=%q", len(calls), visible)
			}
			if calls[0].Function.Name != "write" || calls[1].Function.Name != "read" {
				t.Fatalf("call order/names changed: %+v", calls)
			}
		})
	}
}

func TestSharedModelProtocolCorpus(t *testing.T) {
	type expectedCall struct {
		Name      string         `json:"name"`
		Arguments map[string]any `json:"arguments"`
	}
	type fixture struct {
		Name      string         `json:"name"`
		Family    string         `json:"family"`
		Input     string         `json:"input"`
		Content   string         `json:"expected_content"`
		Reasoning string         `json:"expected_reasoning"`
		Calls     []expectedCall `json:"expected_calls"`
	}
	data, err := os.ReadFile(filepath.Join("..", "..", "testdata", "model_protocol.json"))
	if err != nil {
		t.Fatal(err)
	}
	var fixtures []fixture
	if err := json.Unmarshal(data, &fixtures); err != nil {
		t.Fatal(err)
	}
	for _, fixture := range fixtures {
		t.Run(fixture.Name, func(t *testing.T) {
			calls, content := GetToolAdapter(fixture.Family).ParseToolCalls(fixture.Input)
			visible, reasoning := ExtractModelReasoningContent(content)
			if visible != fixture.Content || reasoning != fixture.Reasoning {
				t.Fatalf("content=%q reasoning=%q", visible, reasoning)
			}
			if len(calls) != len(fixture.Calls) {
				t.Fatalf("got %d calls, want %d", len(calls), len(fixture.Calls))
			}
			for i, want := range fixture.Calls {
				if calls[i].Function.Name != want.Name {
					t.Errorf("call %d name=%q want=%q", i, calls[i].Function.Name, want.Name)
				}
				var got map[string]any
				if err := json.Unmarshal([]byte(calls[i].Function.Arguments), &got); err != nil {
					t.Fatal(err)
				}
				if !reflect.DeepEqual(got, want.Arguments) {
					t.Errorf("call %d args=%#v want=%#v", i, got, want.Arguments)
				}
			}
		})
	}
}

func TestReasoningChannelRequiresExactLabelBoundary(t *testing.T) {
	input := "<|channel>thoughtful is plain text"
	display, reasoning := ExtractModelReasoningContent(input)
	if display != input || reasoning != "" {
		t.Fatalf("display=%q reasoning=%q", display, reasoning)
	}
}

func TestParseHermesToolCallsRequiresExplicitEnvelope(t *testing.T) {
	const raw = `reason <tool_call>{"name":"shell_exec","arguments":{"command":"echo hi"}}</tool_call> done`
	calls, visible := ParseHermesToolCalls(raw)
	if len(calls) != 1 || calls[0].Function.Name != "shell_exec" || visible != "reason  done" {
		t.Fatalf("calls=%+v visible=%q", calls, visible)
	}
	for _, text := range []string{`{"name":"shell_exec","arguments":{"command":"echo hi"}}`, "```bash\necho hi\n```"} {
		calls, output := (&HermesAdapter{}).ParseToolCalls(text)
		if len(calls) != 0 || output != text {
			t.Fatalf("plain text became tool call: %q => %+v", text, calls)
		}
	}
}

func TestToolAdaptersPreserveCanonicalHistory(t *testing.T) {
	messages := []types.Message{{Role: "assistant", Content: "", ReasoningContent: "private", ToolCalls: []types.ToolCall{{ID: "tc1", Type: "function", Function: types.ToolCallFunction{Name: "read", Arguments: `{"path":"x"}`}}}}, {Role: "tool", ToolCallID: "tc1", Name: "read", Content: "file data"}}
	for _, adapter := range []ToolAdapter{&GemmaAdapter{}, &HermesAdapter{}, &Oss20bAdapter{}, &OpenAIAdapter{}} {
		got := adapter.PrepareMessagesForRequest(messages)
		if !reflect.DeepEqual(got, messages) {
			t.Fatalf("%T changed canonical history: %#v", adapter, got)
		}
	}
}
