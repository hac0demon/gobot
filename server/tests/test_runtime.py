import asyncio
from dataclasses import dataclass
import threading
import unittest

from server.runtime import (
    ExactPrefixCache,
    NativeWorker,
    cache_offsets,
    configured_prefill_step,
    effective_token_budget,
    supports_exact_prefix_cache,
    truncate_exact_cache,
)


@dataclass
class FakeArray:
    nbytes: int


class KVCache:
    def __init__(self, offset=0, resident_bytes=128):
        self.offset = offset
        self.keys = FakeArray(resident_bytes // 2)
        self.values = FakeArray(resident_bytes - resident_bytes // 2)

    def trim(self, count):
        count = min(count, self.offset)
        self.offset -= count
        return count

    def is_trimmable(self):
        return True


class RotatingKVCache(KVCache):
    def __init__(self, offset=0, resident_bytes=128):
        super().__init__(offset, resident_bytes)
        self.max_size = 4096


class ExactPrefixCacheTests(unittest.TestCase):
    def test_hit_passes_only_uncached_suffix_and_preserves_offsets(self):
        store = ExactPrefixCache(byte_budget=1024)
        cache = [KVCache(offset=3), KVCache(offset=3)]
        self.assertTrue(store.put("model-identity", "session-a", [10, 11, 12], cache))

        plan = store.take("model-identity", "session-a", [10, 11, 12, 13, 14])

        self.assertEqual(plan.prompt_suffix, (13, 14))
        self.assertEqual(plan.hit_tokens, 3)
        self.assertEqual(plan.status, "hit")
        self.assertEqual(cache_offsets(plan.cache), (3, 3))

    def test_divergent_prefix_invalidates_entry_without_reuse(self):
        store = ExactPrefixCache(byte_budget=1024)
        store.put("model-identity", "session-a", [10, 11, 12], [KVCache(offset=3)])

        self.assertIsNone(store.take("model-identity", "session-a", [10, 99, 12, 13]))
        self.assertEqual(store.resident_bytes, 0)
        self.assertEqual(len(store.entries), 0)

    def test_identity_and_session_are_isolated(self):
        store = ExactPrefixCache(byte_budget=2048)
        store.put("weights-a", "session-a", [1, 2], [KVCache(offset=2)])

        self.assertIsNone(store.take("weights-b", "session-a", [1, 2, 3]))
        self.assertIsNone(store.take("weights-a", "session-b", [1, 2, 3]))
        self.assertIsNotNone(store.take("weights-a", "session-a", [1, 2, 3]))

    def test_layer_offsets_must_match_consumed_prefix(self):
        self.assertFalse(ExactPrefixCache().put("m", "s", [1, 2], [KVCache(offset=1)]))
        self.assertTrue(ExactPrefixCache().put("m", "s", [1, 2], [KVCache(offset=2), KVCache(offset=2)]))

    def test_mixed_rotating_cache_is_explicitly_unsupported(self):
        mixed = [KVCache(offset=12), RotatingKVCache(offset=12)]
        store = ExactPrefixCache(byte_budget=2048)

        self.assertFalse(supports_exact_prefix_cache(mixed))
        self.assertFalse(store.put("m", "s", list(range(12)), mixed))

    def test_truncation_never_crops_rotating_cache(self):
        full = [KVCache(offset=8), KVCache(offset=8)]
        rotating = [RotatingKVCache(offset=8)]

        self.assertTrue(truncate_exact_cache(full, 5))
        self.assertEqual(cache_offsets(full), (5, 5))
        self.assertFalse(truncate_exact_cache(rotating, 5))
        self.assertEqual(cache_offsets(rotating), (8,))

    def test_byte_budget_evicts_lru_and_skips_oversized_entry(self):
        store = ExactPrefixCache(byte_budget=330)
        store.put("m", "s1", [1], [KVCache(offset=1, resident_bytes=120)])
        store.put("m", "s2", [2], [KVCache(offset=1, resident_bytes=120)])
        # Touch s1, so s2 is now least recently used.
        store.take("m", "s1", [1, 9])
        store.put("m", "s1", [1], [KVCache(offset=1, resident_bytes=120)])

        store.put("m", "s3", [3], [KVCache(offset=1, resident_bytes=240)])
        self.assertNotIn(("m", "s2"), store.entries)
        self.assertLessEqual(store.resident_bytes, store.byte_budget)
        self.assertFalse(store.put("m", "too-big", [1], [KVCache(offset=1, resident_bytes=500)]))

    def test_prefill_and_context_limits_are_bounded(self):
        self.assertEqual(configured_prefill_step({"prefill_step_size": 16384}), 8192)
        self.assertEqual(configured_prefill_step({"prefill_step_size": 0}), 1)
        self.assertEqual(effective_token_budget(128, 100, 28), 28)
        with self.assertRaises(ValueError):
            effective_token_budget(128, 100, 29)


class NativeExecutorLeaseTests(unittest.TestCase):
    def test_cancellation_does_not_release_shared_native_worker_early(self):
        worker = NativeWorker("test-native-cancel")
        entered = threading.Event()
        release = threading.Event()
        second_started = threading.Event()
        cancellation_observed = threading.Event()

        def slow_native():
            entered.set()
            release.wait(2)
            return "first"

        def queued_native():
            second_started.set()
            return "second"

        async def exercise():
            first = asyncio.create_task(worker.run(slow_native, on_cancel=cancellation_observed.set))
            await asyncio.to_thread(entered.wait, 1)
            first.cancel()
            await asyncio.sleep(0)
            self.assertTrue(cancellation_observed.is_set())
            second = asyncio.create_task(worker.run(queued_native))
            await asyncio.sleep(0.05)
            self.assertFalse(second_started.is_set())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await first
            return await second

        try:
            self.assertEqual(asyncio.run(exercise()), "second")
        finally:
            worker.shutdown()
        self.assertTrue(second_started.is_set())

    def test_generation_and_embedding_style_jobs_share_single_worker(self):
        worker = NativeWorker("test-native-serial")
        active = 0
        overlap = []
        lock = threading.Lock()

        def job(name):
            nonlocal active
            with lock:
                active += 1
                overlap.append(active)
            threading.Event().wait(0.03)
            with lock:
                active -= 1
            return name

        async def exercise():
            return await asyncio.gather(
                worker.run(job, "generation"),
                worker.run(job, "embedding"),
            )

        try:
            self.assertEqual(asyncio.run(exercise()), ["generation", "embedding"])
        finally:
            worker.shutdown()
        self.assertEqual(max(overlap), 1)


if __name__ == "__main__":
    unittest.main()
