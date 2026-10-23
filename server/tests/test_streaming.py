import asyncio
import json
import queue
import pathlib
import threading
import unittest

from server.streaming import BoundedTokenChannel, ChannelClosed, IncrementalProtocolFilter
from server.protocol import parse_model_output


class StreamingPrimitiveTests(unittest.TestCase):
    def test_shared_protocol_fixtures_match_streaming_filter_at_split_boundaries(self):
        root = pathlib.Path(__file__).resolve().parents[2]
        corpora = (
            (root / "testdata" / "model_protocol.json", None),
            (root / "testdata" / "qwen_protocol.json", "qwen3.8"),
        )
        for corpus_path, forced_family in corpora:
            cases = json.loads(corpus_path.read_text(encoding="utf-8"))
            for case in cases:
                text = case["input"]
                family = forced_family or case["family"]
                canonical = parse_model_output(text, family=family)
                widths = sorted({1, 2, 3, 7, max(1, len(text))})
                for width in widths:
                    with self.subTest(corpus=corpus_path.name, case=case["name"], width=width):
                        gate = IncrementalProtocolFilter(family)
                        content, reasoning = [], []
                        for offset in range(0, len(text), width):
                            delta = gate.push(text[offset:offset + width])
                            content.append(delta["content"])
                            reasoning.append(delta["reasoning"])
                        suffix = gate.finish(canonical.content, canonical.reasoning or "")
                        content.append(suffix["content"])
                        reasoning.append(suffix["reasoning"])
                        self.assertEqual("".join(content), canonical.content)
                        self.assertEqual("\n".join(part for part in reasoning if part), canonical.reasoning or "")

    def test_qwen_inline_fenced_and_tilde_examples_keep_reasoning_markers_literal(self):
        examples = (
            "Example: `<think>literal</think>` is code.",
            "Example: ``<think>literal</think>`` is code.",
            "Example:\n```text\n<think>literal</think>\n```\nDone.",
            "Example:\n````text\n<think>literal</think>\n````\nDone.",
            "Example:\n~~~text\n<|channel>thought private<channel|>\n~~~\nDone.",
        )
        for text in examples:
            canonical = parse_model_output(text, family="qwen3.8")
            for width in (1, 2, 3, 7, len(text)):
                with self.subTest(text=text, width=width):
                    gate = IncrementalProtocolFilter("qwen3.8")
                    deltas = [gate.push(text[i:i + width]) for i in range(0, len(text), width)]
                    suffix = gate.finish(canonical.content, canonical.reasoning or "")
                    emitted_content = "".join(item["content"] for item in deltas) + suffix["content"]
                    emitted_reasoning = "\n".join(item["reasoning"] for item in deltas if item["reasoning"])
                    if suffix["reasoning"]:
                        emitted_reasoning = "\n".join(filter(None, (emitted_reasoning, suffix["reasoning"])))
                    self.assertEqual(emitted_content, canonical.content)
                    self.assertEqual(emitted_reasoning, canonical.reasoning or "")
                    self.assertEqual(canonical.reasoning or "", "")

    def test_qwen_reasoning_marker_families_match_canonical_parser(self):
        examples = (
            "<think>private thought</think>Visible answer",
            "<|channel>thought private thought<channel|>Visible answer",
            "<|channel|>analysis private thought<|channel|>Visible answer",
            "<|channel|>reasoning private thought<|channel|>Visible answer",
        )
        for text in examples:
            canonical = parse_model_output(text, family="qwen3.8")
            for width in (1, 2, 3, 7, len(text)):
                with self.subTest(text=text, width=width):
                    gate = IncrementalProtocolFilter("qwen3.8")
                    deltas = [gate.push(text[i:i + width]) for i in range(0, len(text), width)]
                    suffix = gate.finish(canonical.content, canonical.reasoning or "")
                    self.assertEqual(
                        "".join(item["content"] for item in deltas) + suffix["content"],
                        canonical.content,
                    )
                    emitted_reasoning = "\n".join(item["reasoning"] for item in deltas if item["reasoning"])
                    if suffix["reasoning"]:
                        emitted_reasoning = "\n".join(filter(None, (emitted_reasoning, suffix["reasoning"])))
                    self.assertEqual(emitted_reasoning, canonical.reasoning or "")

    def test_gemma_reasoning_then_visible_answer_streams_before_completion(self):
        gate = IncrementalProtocolFilter("gemma4")
        self.assertEqual(gate.push("<|channel>tho"), {"content": "", "reasoning": ""})
        self.assertEqual(gate.push("ught\nprivate thought"), {"content": "", "reasoning": ""})
        self.assertEqual(gate.push("<channel|>"), {"content": "", "reasoning": "private thought"})
        answer = gate.push("The visible answer")
        self.assertEqual(answer["content"], "The visible answer")
        self.assertEqual(gate.finish("The visible answer", "private thought"), {"content": "", "reasoning": ""})

    def test_prefilled_gemma_reasoning_releases_answer_before_generation_finishes(self):
        gate = IncrementalProtocolFilter("gemma4", reasoning_prefilled=True)
        self.assertEqual(gate.push("continued thought<chan"), {"content": "", "reasoning": ""})
        self.assertEqual(gate.push("nel|>The answer"), {"content": "The answer", "reasoning": "continued thought"})
        self.assertEqual(gate.finish("The answer", "continued thought"), {"content": "", "reasoning": ""})

    def test_prefilled_gemma_reasoning_without_close_remains_reasoning(self):
        gate = IncrementalProtocolFilter("gemma4", reasoning_prefilled=True)
        self.assertEqual(gate.push("unfinished private thought"), {"content": "", "reasoning": ""})
        self.assertEqual(
            gate.finish("", "unfinished private thought"),
            {"content": "", "reasoning": "unfinished private thought"},
        )

    def test_qwen_split_reasoning_and_tool_openers_stay_separate(self):
        gate = IncrementalProtocolFilter("qwen3.8")
        self.assertEqual(gate.push("before<th"), {"content": "before", "reasoning": ""})
        self.assertEqual(gate.push("ink>private</thi"), {"content": "", "reasoning": ""})
        self.assertEqual(gate.push("nk>answer"), {"content": "answer", "reasoning": "private"})
        self.assertEqual(gate.finish("beforeanswer", "private"), {"content": "", "reasoning": ""})
        tool = gate.push("<tool_call>{malformed")
        self.assertEqual(tool, {"content": "", "reasoning": ""})

    def test_markdown_examples_remain_literal(self):
        gate = IncrementalProtocolFilter("gemma4")
        first = gate.push("```text\n<think>literal")
        second = gate.push("</think>\n```\nanswer")
        self.assertIn("<think>literal</think>", first["content"] + second["content"])
        canonical = "```text\n<think>literal</think>\n```\nanswer"
        self.assertEqual(gate.finish(canonical), {"content": "", "reasoning": ""})

    def test_final_parser_can_release_only_canonical_suffix(self):
        gate = IncrementalProtocolFilter("generic")
        self.assertEqual(gate.push("safe ")["content"], "safe")
        self.assertEqual(gate.push("tail")["content"], " tail")
        self.assertEqual(gate.finish("safe tail!"), {"content": "!", "reasoning": ""})

    def test_bounded_channel_producer_stops_when_native_request_is_cancelled(self):
        channel = BoundedTokenChannel(capacity=1)
        self.assertTrue(channel.put("first"))
        cancelled = threading.Event()
        result = []
        producer = threading.Thread(target=lambda: result.append(channel.put("second", cancelled.is_set)))
        producer.start()
        cancelled.set()
        producer.join(timeout=1)
        self.assertFalse(producer.is_alive(), "producer remained blocked on a full client queue")
        self.assertEqual(result, [False])
        self.assertEqual(channel.get_nowait(), "first")
        with self.assertRaises(queue.Empty):
            channel.get_nowait()

    def test_async_channel_close_wakes_waiter_promptly(self):
        async def exercise():
            channel = BoundedTokenChannel()
            channel.bind_asyncio(asyncio.get_running_loop())
            waiter = asyncio.create_task(channel.get_async())
            await asyncio.sleep(0)
            channel.close()
            with self.assertRaises(ChannelClosed):
                await asyncio.wait_for(waiter, timeout=0.05)

        asyncio.run(exercise())

    def test_async_channel_drains_full_fifo_tail_before_close(self):
        async def exercise():
            channel = BoundedTokenChannel(capacity=2)
            channel.bind_asyncio(asyncio.get_running_loop())

            def produce():
                for value in range(5):
                    if not channel.put(value):
                        return
                channel.close()

            producer = threading.Thread(target=produce)
            producer.start()
            received = []
            while True:
                try:
                    received.append(await asyncio.wait_for(channel.get_async(), timeout=1))
                except ChannelClosed:
                    break
            await asyncio.to_thread(producer.join, 1)
            self.assertFalse(producer.is_alive())
            self.assertEqual(received, list(range(5)))

        asyncio.run(exercise())


class LiveGenerationStreamTests(unittest.TestCase):
    def test_completed_generation_wakes_stream_without_poll_delay(self):
        from server import dflash_server

        async def exercise():
            async def fake_execute(**kwargs):
                kwargs["_on_delta"]({"content": "last token"}, lambda: False)
                return "last token", [], 1, 2, "", "stop", {}

            original = dflash_server._execute_generation
            dflash_server._execute_generation = fake_execute
            try:
                stream = dflash_server.live_generation_stream(None, "openai", "test/model", "r0", {})
                await anext(stream)  # role chunk

                async def collect():
                    return [item async for item in stream]

                tail = await asyncio.wait_for(collect(), timeout=0.075)
                joined = "".join(tail)
                self.assertIn('"content": "last token"', joined)
                self.assertIn("[DONE]", joined)
            finally:
                dflash_server._execute_generation = original

        asyncio.run(exercise())

    def test_first_content_arrives_before_fake_generation_finishes(self):
        from server import dflash_server

        async def exercise():
            release = asyncio.Event()

            async def fake_execute(**kwargs):
                kwargs["_on_delta"]({"content": "early token"}, lambda: False)
                await release.wait()
                return "early token final", [], 4, 2, "private thought", "stop", {
                    "cached_tokens": 1, "cache_hit": True,
                    "timings": {"prompt_n": 4, "predicted_n": 2, "prompt_ms": 3.0},
                }

            original = dflash_server._execute_generation
            dflash_server._execute_generation = fake_execute
            try:
                stream = dflash_server.live_generation_stream(None, "openai", "test/model", "r1", {})
                start = await anext(stream)
                self.assertIn('"role": "assistant"', start)
                first = asyncio.create_task(anext(stream))
                # The producer emits the token before waiting on release, while
                # the HTTP stream is still open.
                content = await asyncio.wait_for(first, timeout=1)
                self.assertIn('"content": "early token"', content)
                release.set()
                remaining = []
                async for item in stream:
                    remaining.append(item)
                combined = "".join(remaining)
                self.assertIn('"reasoning_content": "private thought"', combined)
                self.assertIn('"prompt_tokens": 4', combined)
                self.assertIn("[DONE]", combined)
                self.assertNotIn("final", combined)
            finally:
                dflash_server._execute_generation = original

        asyncio.run(exercise())

    def test_completed_producer_queue_is_drained_before_final_metadata(self):
        from server import dflash_server

        async def exercise():
            fragments = ["one ", "two ", "three"]

            async def fake_execute(**kwargs):
                for fragment in fragments:
                    kwargs["_on_delta"]({"content": fragment}, lambda: False)
                return "one two three", [], 2, 3, "", "stop", {}

            original = dflash_server._execute_generation
            dflash_server._execute_generation = fake_execute
            try:
                stream = dflash_server.live_generation_stream(None, "openai", "test/model", "r2", {})
                await anext(stream)  # role chunk
                output = [item async for item in stream]
                joined = "".join(output)
                self.assertIn('"content": "one "', joined)
                self.assertIn('"content": "two "', joined)
                self.assertIn('"content": "three"', joined)
                self.assertIn('"prompt_tokens": 2', joined)
                self.assertIn("[DONE]", joined)
            finally:
                dflash_server._execute_generation = original

        asyncio.run(exercise())

    def test_anthropic_reasoning_and_content_use_distinct_block_indices(self):
        from server import dflash_server

        async def exercise():
            async def fake_execute(**kwargs):
                kwargs["_on_delta"]({"reasoning": "thinking", "content": "answer"}, lambda: False)
                return "answer", [], 4, 2, "thinking", "stop", {}

            original = dflash_server._execute_generation
            dflash_server._execute_generation = fake_execute
            try:
                stream = dflash_server.live_generation_stream(None, "anthropic", "test/model", "r3", {})
                await anext(stream)  # message_start
                events = [item async for item in stream]
                blocks = [
                    __import__("json").loads(line[6:])
                    for item in events
                    for line in item.splitlines()
                    if line.startswith("data: {") and '"content_block_' in line
                ]
                starts = [event for event in blocks if event["type"] == "content_block_start"]
                self.assertEqual([event["index"] for event in starts], [0, 1])
                stops = [event["index"] for event in blocks if event["type"] == "content_block_stop"]
                self.assertEqual(stops, [0, 1])
            finally:
                dflash_server._execute_generation = original

        asyncio.run(exercise())

    def test_disconnect_closes_full_token_channel_and_releases_producer(self):
        from server import dflash_server

        async def exercise():
            producer_done = threading.Event()
            producer_started = threading.Event()

            class Disconnected:
                calls = 0

                async def is_disconnected(self):
                    self.calls += 1
                    return self.calls > 1

            async def fake_execute(**kwargs):
                def produce():
                    producer_started.set()
                    try:
                        for i in range(100):
                            if not kwargs["_on_delta"]({"content": str(i)}, lambda: False):
                                return
                    finally:
                        producer_done.set()
                await asyncio.to_thread(produce)
                return "", [], 0, 0, "", "stop", {}

            original = dflash_server._execute_generation
            dflash_server._execute_generation = fake_execute
            try:
                stream = dflash_server.live_generation_stream(Disconnected(), "openai", "test/model", "r4", {})
                await anext(stream)  # role chunk
                await anext(stream)  # one content delta; producer can now fill the bounded queue
                await asyncio.wait_for(asyncio.to_thread(producer_started.wait), timeout=1)
                await asyncio.sleep(0.05)  # let the bounded producer reach the full-queue wait
                with self.assertRaises(StopAsyncIteration):
                    await anext(stream)
                self.assertTrue(await asyncio.to_thread(producer_done.wait, 1))
            finally:
                dflash_server._execute_generation = original

        asyncio.run(exercise())


if __name__ == "__main__":
    unittest.main()
