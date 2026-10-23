import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from protocol import (
    model_capabilities,
    normalize_messages,
    parse_model_output,
    resolve_chat_template_options,
    template_messages,
)


class NormalizeMessagesTests(unittest.TestCase):
    def test_preserves_assistant_tool_history_and_reasoning(self):
        messages = [{
            "role": "assistant",
            "content": "working",
            "reasoning_content": "private reasoning",
            "tool_calls": [{"id": "call-7", "type": "function",
                            "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}}],
        }, {"role": "tool", "tool_call_id": "call-7", "name": "lookup", "content": "found"}]
        normalized, has_image = normalize_messages(messages)
        self.assertFalse(has_image)
        self.assertEqual(normalized[0]["role"], "assistant")
        self.assertEqual(normalized[0]["reasoning_content"], "private reasoning")
        self.assertEqual(normalized[0]["tool_calls"], messages[0]["tool_calls"])
        self.assertEqual(normalized[1]["tool_call_id"], "call-7")
        self.assertEqual(normalized[1]["name"], "lookup")
        self.assertEqual(normalized[1]["content"], [{"type": "text", "text": "found"}])

    def test_marks_images_and_rejects_unsupported_content(self):
        normalized, has_image = normalize_messages([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:"}}]}])
        self.assertTrue(has_image)
        self.assertEqual(normalized[0]["content"][0]["type"], "image_url")
        with self.assertRaises(ValueError):
            normalize_messages([{"role": "user", "content": 4}])


class ParserTests(unittest.TestCase):
    def test_shared_cross_language_protocol_corpus(self):
        corpus_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
                                   "testdata", "model_protocol.json")
        with open(corpus_path, encoding="utf-8") as corpus_file:
            corpus = json.load(corpus_file)
        for case in corpus:
            with self.subTest(case=case["name"]):
                parsed = parse_model_output(case["input"], family=case["family"])
                self.assertEqual(parsed.content, case["expected_content"])
                self.assertEqual(parsed.reasoning or "", case["expected_reasoning"])
                self.assertEqual(bool(parsed.errors), case["expected_errors"])
                if "expected_finish_reason" in case:
                    self.assertEqual(parsed.finish_reason, case["expected_finish_reason"])
                actual_calls = [
                    {"name": call["function"]["name"],
                     "arguments": json.loads(call["function"]["arguments"])}
                    for call in parsed.tool_calls
                ]
                self.assertEqual(actual_calls, case["expected_calls"])

    def test_channel_label_prefix_is_not_mistaken_for_thought(self):
        parsed = parse_model_output("<|channel>thoughtful visible", family="gemma4")
        self.assertEqual(parsed.reasoning, None)
        self.assertEqual(parsed.content, "visible")
        self.assertEqual(parsed.finish_reason, "stop")

    def test_gemma_native_arguments_are_typed_nested_and_stable(self):
        result = parse_model_output(
            'Answer <|tool_call>call:gobot:search{query:<|"|>two words<|"|>, limit: 3, enabled: true, meta: {items: [null, -2.5], nested: {literal: false}}, note:<|"|>brace }, comma,\nnew line<|"|>}<tool_call|>',
            family="gemma4",
        )
        self.assertEqual(result.content, "Answer")
        self.assertEqual(len(result.tool_calls), 1)
        call = result.tool_calls[0]
        self.assertEqual(call["type"], "function")
        self.assertEqual(call["function"]["name"], "search")
        self.assertTrue(call["id"].startswith("call_"))
        self.assertEqual(json.loads(call["function"]["arguments"]), {
            "query": "two words", "limit": 3, "enabled": True,
            "meta": {"items": [None, -2.5], "nested": {"literal": False}},
            "note": "brace }, comma,\nnew line",
        })
        again = parse_model_output('<|tool_call>call:search{query:<|"|>two words<|"|>}<tool_call|>', family="gemma4")
        self.assertNotEqual(call["id"], again.tool_calls[0]["id"])

    def test_gemma_single_quoted_text_keeps_unicode_and_escapes(self):
        result = parse_model_output('<|tool_call>call:search{query:<|"|>café\'s<|"|>}<tool_call|>', family="gemma4")
        self.assertEqual(json.loads(result.tool_calls[0]["function"]["arguments"]), {"query": "café's"})

    def test_gemma_duplicate_native_keys_fail_closed(self):
        text = '<|tool_call>call:lookup{query:<|"|>first<|"|>, query:<|"|>second<|"|>}<tool_call|>'
        result = parse_model_output(text, family="gemma4")
        self.assertEqual(result.tool_calls, [])
        self.assertEqual(result.content, text)
        self.assertTrue(result.errors)

    def test_qwen_calls_use_registered_schema_and_extract_reasoning_after_calls(self):
        text = (
            "<|channel|>analysis\nKeep this private.\n<|channel|>final\n"
            "Done."
            "<tool_call><function=submit>\n"
            "<parameter=count>\n4\n</parameter>"
            "<parameter=label>\nfour\n</parameter>"
            "<parameter=literal>\n<think>literal</think>\n</parameter>"
            "</function></tool_call>"
        )
        tools = [{"type": "function", "function": {"name": "submit", "parameters": {
            "type": "object", "properties": {
                "count": {"type": "integer"},
                "label": {"type": "string"},
                "literal": {"type": "string"},
            },
        }}}]
        parsed = parse_model_output(text, family="qwen3.6", tools=tools)
        self.assertEqual(parsed.content, "Done.")
        self.assertEqual(parsed.reasoning, "Keep this private.")
        self.assertEqual(len(parsed.tool_calls), 1)
        self.assertEqual(json.loads(parsed.tool_calls[0]["function"]["arguments"]), {
            "count": 4,
            "label": "four",
            "literal": "<think>literal</think>",
        })

    def test_qwen_malformed_call_and_reasoning_like_arguments_stay_visible(self):
        text = "<tool_call><function=broken>\n<parameter=x>\n<think>literal</think>"
        parsed = parse_model_output(text, family="qwen3.6")
        self.assertEqual(parsed.tool_calls, [])
        self.assertEqual(parsed.content, text)
        self.assertIsNone(parsed.reasoning)
        self.assertTrue(parsed.errors)

    def test_qwen_prefilled_think_protects_reasoning_until_actual_close(self):
        completion = (
            "Plan first. <tool_call><function=delete>\n"
            "<parameter=path>\n/tmp/important\n</parameter>"
            "<parameter=note>\nliteral </think> in a string\n</parameter>"
            "</function></tool_call>"
            "<tool_call><function=delete_again>\n<parameter=path>\n/tmp/again\n</parameter></function></tool_call>"
            "Continue planning. </think>Visible answer."
            "<tool_call><function=lookup>\n<parameter=query>\nneedle\n</parameter></function></tool_call>"
        )
        tools = {"lookup": {"parameters": {"type": "object", "properties": {"query": {"type": "string"}}}}}
        parsed = parse_model_output(
            completion, family="qwen3.8", tools=tools, reasoning_prefilled=True
        )
        self.assertEqual(parsed.content, "Visible answer.")
        self.assertIn("/tmp/important", parsed.reasoning)
        self.assertIn("literal </think> in a string", parsed.reasoning)
        self.assertIn("delete_again", parsed.reasoning)
        self.assertEqual([call["function"]["name"] for call in parsed.tool_calls], ["lookup"])
        self.assertEqual(json.loads(parsed.tool_calls[0]["function"]["arguments"]), {"query": "needle"})

    def test_qwen_prefilled_unclosed_think_stays_reasoning_and_is_truncated(self):
        completion = (
            "Still thinking. <tool_call><function=delete>\n"
            "<parameter=path>\n/tmp/important\n</parameter></function></tool_call>"
        )
        parsed = parse_model_output(
            completion, family="qwen3.8", reasoning_prefilled=True, finish_reason="stop"
        )
        self.assertEqual(parsed.content, "")
        self.assertEqual(parsed.reasoning, completion)
        self.assertEqual(parsed.tool_calls, [])
        self.assertEqual(parsed.finish_reason, "length")

    def test_gemma_prefilled_thought_protects_reasoning_until_native_close(self):
        completion = (
            'Plan first. <|tool_call>call:delete{filepath:<|"|>/tmp/important<|"|>, note:<|"|>literal <channel|> token<|"|>}<tool_call|>'
            '<|tool_call>call:delete_again{path:<|"|>/tmp/again<|"|>}<tool_call|>'
            "Continue planning. <channel|><|channel>final\nVisible answer."
            '<|tool_call>call:lookup{query:<|"|>needle<|"|>}<tool_call|>'
        )
        parsed = parse_model_output(completion, family="gemma4", reasoning_prefilled=True)
        self.assertEqual(parsed.content, "Visible answer.")
        self.assertIn("/tmp/important", parsed.reasoning)
        self.assertIn("literal <channel|> token", parsed.reasoning)
        self.assertIn("delete_again", parsed.reasoning)
        self.assertEqual([call["function"]["name"] for call in parsed.tool_calls], ["lookup"])
        self.assertEqual(json.loads(parsed.tool_calls[0]["function"]["arguments"]), {"query": "needle"})

    def test_gemma_prefilled_unclosed_thought_stays_reasoning_and_is_truncated(self):
        completion = (
            'Still thinking. <|tool_call>call:delete{filepath:<|"|>/tmp/important<|"|>}'
            "<tool_call|>"
        )
        parsed = parse_model_output(
            completion, family="gemma4", reasoning_prefilled=True, finish_reason="stop"
        )
        self.assertEqual(parsed.content, "")
        self.assertEqual(parsed.reasoning, completion)
        self.assertEqual(parsed.tool_calls, [])
        self.assertEqual(parsed.finish_reason, "length")

    def test_gemma_multiple_calls_skip_reasoning_and_markdown_examples(self):
        text = (
            '<|channel>thought\n<|tool_call>call:fake{x:1}<tool_call|> is an example.\n<channel|>'
            'Here is an example: ` <|tool_call>call:fake{x:1}<tool_call|> `\n'
            '<|tool_call>call:first{x:1}<tool_call|><|tool_call>call:second{y:[true,{z:null}]}<tool_call|>'
        )
        result = parse_model_output(text, family="gemma4")
        self.assertEqual([call["function"]["name"] for call in result.tool_calls], ["first", "second"])
        self.assertIn("fake", result.reasoning)
        self.assertIn("call:fake", result.content)

    def test_tool_arguments_preserve_markdown_and_protocol_looking_literals(self):
        literal = "```python\n<think>literal</think>\n<|tool_call>call:fake{x:1}<tool_call|>\n```"
        gemma = parse_model_output(
            '<|tool_call>call:save{content:<|"|>' + literal + '<|"|>}<tool_call|>', family="gemma4")
        self.assertEqual(json.loads(gemma.tool_calls[0]["function"]["arguments"]), {"content": literal})
        self.assertEqual(gemma.reasoning, None)
        hermes_raw = json.dumps({"name": "save", "arguments": {"content": literal}})
        hermes = parse_model_output("<tool_call>" + hermes_raw + "</tool_call>", family="mellum")
        self.assertEqual(json.loads(hermes.tool_calls[0]["function"]["arguments"]), {"content": literal})

    def test_tool_string_think_marker_is_not_extracted_as_reasoning(self):
        value = "documentation: <think>literal</think>"
        result = parse_model_output(
            '<|tool_call>call:save{text:<|"|>' + value + '<|"|>}<tool_call|> tail', family="gemma4")
        self.assertEqual(json.loads(result.tool_calls[0]["function"]["arguments"]), {"text": value})
        self.assertIsNone(result.reasoning)
        self.assertEqual(result.content, "tail")

    def test_channel_marker_cleanup_is_top_level_only(self):
        text = "<|channel|>final answer\n```text\n<|channel|>example\n```"
        result = parse_model_output(text, family="mellum")
        self.assertEqual(result.content, "answer\n```text\n<|channel|>example\n```")

    def test_hermes_tag_calls_preserve_ids_and_nested_args(self):
        result = parse_model_output(
            'before<tool_call>{"id":"call-existing","type":"function","function":{"name":"lookup","arguments":{"q":"x","n":2}}}</tool_call>after',
            family="mellum",
        )
        self.assertEqual(result.content, "beforeafter")
        self.assertEqual(result.tool_calls[0]["id"], "call-existing")
        self.assertEqual(json.loads(result.tool_calls[0]["function"]["arguments"]), {"q": "x", "n": 2})

    def test_invalid_or_incomplete_calls_are_not_dropped_or_executed(self):
        broken = '<|tool_call>call:write_file{path:<|"|>x<|"|>, content: evil()}<tool_call|>'
        result = parse_model_output(broken, family="gemma4")
        self.assertEqual(result.tool_calls, [])
        self.assertEqual(result.content, broken)
        self.assertTrue(result.errors)
        partial = '<tool_call>{"name":"x"}'
        tagged = parse_model_output(partial, family="hermes")
        self.assertEqual(tagged.tool_calls, [])
        self.assertEqual(tagged.content, partial)
        self.assertTrue(tagged.errors)

    def test_reasoning_is_separate_and_finish_reason_tracks_limit(self):
        result = parse_model_output("<think>reason</think>answer", family="mellum")
        self.assertEqual(result.reasoning, "reason")
        self.assertEqual(result.content, "answer")
        self.assertEqual(parse_model_output("x", max_tokens=10, generated_tokens=10).finish_reason, "length")
        self.assertEqual(parse_model_output("x", max_tokens=10, generated_tokens=9).finish_reason, "stop")
        self.assertEqual(parse_model_output("x", max_tokens=10, generated_tokens=10, finish_reason="stop").finish_reason, "stop")
        self.assertEqual(parse_model_output("x", max_tokens=10, generated_tokens=9, finish_reason="length").finish_reason, "length")

    def test_capabilities_are_explicit(self):
        caps = model_capabilities({"family": "mellum", "backend": "mlx_lm"})
        self.assertEqual(caps["backend"], "mlx_lm")
        self.assertEqual(caps["speculation_configured"], "none")
        self.assertFalse(caps["vision"])
        self.assertFalse(caps["prompt_cache"])

    def test_template_thinking_controls(self):
        from protocol import thinking_enabled
        self.assertTrue(thinking_enabled({"type": "enabled"}))
        self.assertFalse(thinking_enabled("off", default=True))
        self.assertTrue(thinking_enabled(None, default=True))

    def test_chat_template_options_respect_top_level_kwargs_and_profile_precedence(self):
        supplied = {"enable_thinking": True, "preserve_thinking": False, "custom": "kept"}
        options = resolve_chat_template_options(
            "qwen3.8",
            thinking=False,
            preserve_thinking=True,
            chat_template_kwargs=supplied,
            reasoning_effort="low",
        )
        self.assertEqual(options, {
            "enable_thinking": False,
            "preserve_thinking": True,
            "reasoning_effort": "low",
            "custom": "kept",
        })
        self.assertEqual(supplied, {"enable_thinking": True, "preserve_thinking": False, "custom": "kept"})

        kwargs_only = resolve_chat_template_options(
            "qwen3.8", chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "medium"}
        )
        self.assertEqual(kwargs_only["enable_thinking"], False)
        self.assertEqual(kwargs_only["preserve_thinking"], True)
        self.assertEqual(kwargs_only["reasoning_effort"], "medium")

        defaults = resolve_chat_template_options("qwen3.6")
        self.assertEqual(defaults["enable_thinking"], True)
        self.assertEqual(defaults["preserve_thinking"], False)
        qwen38_defaults = resolve_chat_template_options("qwen3.8")
        self.assertEqual(qwen38_defaults["preserve_thinking"], True)
        self.assertEqual(qwen38_defaults["reasoning_effort"], "xhigh")

        mellum = resolve_chat_template_options("mellum", thinking=False, defaults={"enable_thinking": True})
        self.assertEqual(mellum["enable_thinking"], False)

    def test_qwen38_rejects_unsupported_reasoning_effort(self):
        with self.assertRaises(ValueError):
            resolve_chat_template_options("qwen3.8", reasoning_effort="high")


class BundledGemmaTemplateTests(unittest.TestCase):
    def test_actual_model_template_renders_tool_history_and_reasoning(self):
        template_path = os.path.expanduser(
            "~/moe/mlx-community/gemma-4-26B-A4B-it-qat-OptiQ-4bit/chat_template.jinja"
        )
        if not os.path.isfile(template_path):
            self.skipTest("local Gemma model template is not present")
        try:
            from jinja2 import Environment
        except ImportError:
            self.skipTest("jinja2 is not installed")
        with open(template_path, encoding="utf-8") as source:
            template = Environment(autoescape=False).from_string(source.read())
        messages = template_messages([
            {"role": "user", "content": "read a file"},
            {"role": "assistant", "content": "", "reasoning_content": "I should inspect it.",
             "tool_calls": [{"id": "call-1", "type": "function", "function": {
                 "name": "read_local_file", "arguments": '{"filepath":"main.go"}'}}]},
            {"role": "tool", "tool_call_id": "call-1", "name": "read_local_file", "content": "package main"},
        ], "gemma4")
        rendered = template.render(messages=messages, tools=None, bos_token="", add_generation_prompt=True,
                                   enable_thinking=True)
        self.assertIn('<|channel>thought\nI should inspect it.\n<channel|>', rendered)
        self.assertIn('<|tool_call>call:read_local_file{filepath:<|"|>main.go<|"|>}<tool_call|>', rendered)
        self.assertIn('<|tool_response>response:read_local_file{value:<|"|>package main<|"|>}<tool_response|>', rendered)


if __name__ == "__main__":
    unittest.main()
