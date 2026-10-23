import json
import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from qwen_protocol import parse_qwen_output


class QwenProtocolTests(unittest.TestCase):
    def test_shared_qwen_corpus(self):
        corpus_path = pathlib.Path(__file__).resolve().parents[2] / "testdata" / "qwen_protocol.json"
        with corpus_path.open(encoding="utf-8") as corpus_file:
            cases = json.load(corpus_file)
        all_ids = []
        for case in cases:
            with self.subTest(case=case["name"]):
                parsed = parse_qwen_output(case["input"])
                self.assertEqual(parsed.content, case["expected_content"])
                actual = []
                for call in parsed.tool_calls:
                    self.assertEqual(call["type"], "function")
                    self.assertTrue(call["id"].startswith("call_"))
                    all_ids.append(call["id"])
                    actual.append({
                        "name": call["function"]["name"],
                        "arguments": json.loads(call["function"]["arguments"]),
                    })
                self.assertEqual(actual, case["expected_calls"])
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_schema_types_unions_and_numeric_looking_strings(self):
        text = """<tool_call>
<function=submit>
<parameter=label>
00123
</parameter>
<parameter=count>
-42
</parameter>
<parameter=enabled>
false
</parameter>
<parameter=nullable>
null
</parameter>
<parameter=choice>
null
</parameter>
<parameter=payload>
{"items":[1,2]}
</parameter>
<parameter=unknown>
456
</parameter>
</function>
</tool_call>"""
        schemas = {
            "submit": {
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "count": {"type": "integer"},
                    "enabled": {"type": "boolean"},
                    "nullable": {"type": ["integer", "null"]},
                    "choice": {"oneOf": [{"type": "integer"}, {"type": "null"}]},
                    "payload": {"type": "object"},
                    "unknown": {},
                },
            }
        }
        parsed = parse_qwen_output(text, schemas)
        self.assertEqual(parsed.content, "")
        self.assertEqual(len(parsed.tool_calls), 1)
        arguments = json.loads(parsed.tool_calls[0]["function"]["arguments"])
        self.assertEqual(arguments, {
            "label": "00123", "count": -42, "enabled": False,
            "nullable": None, "choice": None,
            "payload": {"items": [1, 2]}, "unknown": "456",
        })

    def test_any_of_and_explicit_string_null(self):
        text = """<tool_call>
<function=submit>
<parameter=optional>
true
</parameter>
<parameter=literal>
null
</parameter>
</function>
</tool_call>"""
        parsed = parse_qwen_output(text, {"submit": {"properties": {
            "optional": {"anyOf": [{"type": "boolean"}, {"type": "null"}]},
            "literal": {"type": "string"},
        }}})
        self.assertEqual(json.loads(parsed.tool_calls[0]["function"]["arguments"]), {
            "optional": True, "literal": "null",
        })

    def test_malformed_duplicate_and_nested_delimiters_stay_visible(self):
        malformed = [
            "<tool_call><function=lookup><parameter=x>1</function></tool_call>",
            "<tool_call><function=lookup><parameter=x>\n1\n</parameter><parameter=x>\n2\n</parameter></function></tool_call>",
            '<tool_call><function=lookup><parameter=x>\n{"v":1,"v":2}\n</parameter></function></tool_call>',
            "<tool_call><function=lookup><parameter=x>\n<parameter=y>\n</parameter></function></tool_call>",
            "<tool_call><function=lookup><parameter=x>\ntrue\n</parameter>",
        ]
        for text in malformed:
            with self.subTest(text=text):
                parsed = parse_qwen_output(text)
                self.assertEqual(parsed.tool_calls, [])
                self.assertEqual(parsed.content, text)
                self.assertTrue(parsed.errors)

    def test_duplicate_json_keys_and_excessive_nesting_fail_closed(self):
        duplicate = '<tool_call><function=lookup>\n<parameter=query>\n{"x":1,"x":2}\n</parameter></function></tool_call>'
        nested_value = "[" * 130 + "0" + "]" * 130
        too_deep = f"<tool_call><function=lookup>\n<parameter=query>\n{nested_value}\n</parameter></function></tool_call>"
        for text in (duplicate, too_deep):
            with self.subTest(text=text[:40]):
                parsed = parse_qwen_output(text)
                self.assertEqual(parsed.tool_calls, [])
                self.assertEqual(parsed.content, text)

    def test_non_finite_numbers_fail_closed(self):
        cases = (("1e400", {"type": "number"}), ('{"nested":[1e400]}', {}))
        for value, query_schema in cases:
            text = (
                "<tool_call><function=lookup>\n<parameter=query>\n"
                + value
                + "\n</parameter></function></tool_call>"
            )
            with self.subTest(value=value):
                parsed = parse_qwen_output(text, {"lookup": {"properties": {"query": query_schema}}})
                self.assertEqual(parsed.tool_calls, [])
                self.assertEqual(parsed.content, text)
                self.assertTrue(parsed.errors)

    def test_markdown_thinking_and_example_calls_are_inert(self):
        text = (
            "Example follows:\n```xml\n<tool_call>\n<function=delete>\n"
            "<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>\n```\n"
            "<think><tool_call><function=delete></function></tool_call></think>\n"
            "Here is an example: <tool_call><function=delete></function></tool_call>"
        )
        parsed = parse_qwen_output(text)
        self.assertEqual(parsed.tool_calls, [])
        self.assertEqual(parsed.content, text)


if __name__ == "__main__":
    unittest.main()
