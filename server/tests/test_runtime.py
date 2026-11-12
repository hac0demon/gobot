import asyncio
from dataclasses import dataclass
import threading
import unittest

from server.runtime import (
    ExactPrefixCache,
    NativeWorker,
    SlotPrefixCache,
    StateSnapshotPrefixCache,
    cache_offsets,
    clone_state_snapshot_cache,
    configured_prefill_step,
    effective_token_budget,
    supports_exact_prefix_cache,
    supports_state_snapshot_cache,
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


class SnapshotArray:
    def __init__(self, nbytes, value):
        self.nbytes = nbytes
        self.value = value
        self.shape = (value,)


class SnapshotKVCache:
    __module__ = "mlx_lm.models.cache"

    def __init__(self, offset=0, keys=None, values=None):
        self.offset = offset
        self.keys = keys or SnapshotArray(64, offset)
        self.values = values or SnapshotArray(64, offset)

    @property
    def state(self):
        return self.keys, self.values, self.offset

    @state.setter
    def state(self, state):
        self.keys, self.values, self.offset = state

    @classmethod
    def from_state(cls, state):
        return cls.__new_from_state(state)

    @classmethod
    def __new_from_state(cls, state):
        obj = cls.__new__(cls)
        obj.state = state
        return obj


class SnapshotRotatingKVCache(SnapshotKVCache):
    __module__ = "mlx_lm.models.cache"

    def __init__(self, offset=0, max_size=8, keys=None, values=None):
        super().__init__(offset, keys, values)
        self.max_size = max_size

    @property
    def state(self):
        return self.keys, self.values, self.offset, self.max_size

    @state.setter
    def state(self, state):
        self.keys, self.values, self.offset, self.max_size = state

    @classmethod
    def from_state(cls, state):
        obj = cls.__new__(cls)
        obj.state = state
        return obj


SnapshotKVCache.__name__ = "KVCache"
SnapshotRotatingKVCache.__name__ = "RotatingKVCache"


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

    def test_rotating_snapshot_reuses_only_exact_extension_without_trimming(self):
        def copy_array(value):
            return SnapshotArray(value.nbytes, value.value)

        store = StateSnapshotPrefixCache(2048, array_copy=copy_array)
        live_cache = [SnapshotKVCache(offset=3), SnapshotRotatingKVCache(offset=3)]
        self.assertTrue(store.put("m", "session", [10, 11, 12], live_cache))
        # Mutating the live layers cannot alter the saved snapshot.
        live_cache[0].offset = 99
        live_cache[1].offset = 99
        plan = store.take("m", "session", [10, 11, 12, 13, 14])
        self.assertEqual(plan.prompt_suffix, (13, 14))
        self.assertEqual(plan.hit_tokens, 3)
        self.assertEqual(cache_offsets(plan.cache), (3, 3))
        self.assertEqual(plan.cache[1].max_size, 8)

    def test_canonical_tool_history_mismatch_discards_generated_turn_snapshot(self):
        def copy_array(value):
            return SnapshotArray(value.nbytes, value.value)

        store = StateSnapshotPrefixCache(2048, array_copy=copy_array)
        generated_turn_tokens = (11, 12, 80, 81, 82)
        self.assertTrue(store.put("m", "session", generated_turn_tokens,
                                  [SnapshotKVCache(offset=len(generated_turn_tokens))]))

        # The next request re-renders the same tool call with canonical JSON,
        # producing a different token sequence. It must start cold.
        canonicalized_history = (11, 12, 80, 91, 92, 93)
        self.assertIsNone(store.take("m", "session", canonicalized_history))
        self.assertEqual(store.resident_bytes, 0)

    def test_snapshot_rejects_divergence_and_offset_mismatch(self):
        def copy_array(value):
            return SnapshotArray(value.nbytes, value.value)

        store = StateSnapshotPrefixCache(2048, array_copy=copy_array)
        cache = [SnapshotKVCache(offset=2), SnapshotRotatingKVCache(offset=2)]
        self.assertTrue(store.put("m", "s", [1, 2], cache))
        self.assertIsNone(store.take("m", "s", [1, 9, 3]))
        self.assertEqual(store.resident_bytes, 0)
        cache[1].offset = 1
        self.assertFalse(store.put("m", "s", [1, 2], cache))

    def test_snapshot_rejects_wrapped_layers_and_checks_budget_before_copy(self):
        class Wrapped:
            def __init__(self, caches):
                self.caches = caches

        cache = [SnapshotKVCache(offset=1)]
        self.assertFalse(supports_state_snapshot_cache([Wrapped(cache)]))
        copied = []
        store = StateSnapshotPrefixCache(
            100, array_copy=lambda array: copied.append(array) or array
        )
        self.assertFalse(store.put("m", "s", [1], cache))
        self.assertEqual(copied, [])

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


class SlotPrefixCacheTests(unittest.TestCase):
    def test_slot_hit_reuses_common_prefix(self):
        store = SlotPrefixCache()
        self.assertTrue(store.put("model-identity", "reducer", [10, 11, 12], [KVCache(offset=3)]))

        plan = store.get("model-identity", "reducer", [10, 11, 12, 13, 14])

        self.assertEqual(plan.prompt_suffix, (13, 14))
        self.assertEqual(plan.hit_tokens, 3)
        self.assertEqual(plan.status, "hit")
        self.assertEqual(plan.session_id, "slot:reducer")
        self.assertEqual(cache_offsets(plan.cache), (3,))

    def test_slot_isolation_between_roles(self):
        store = SlotPrefixCache()
        store.put("model-identity", "reducer", [1, 2], [KVCache(offset=2)])

        # A different role slot must not reuse another role's warmed cache.
        self.assertIsNone(store.get("model-identity", "safety", [1, 2, 3]))
        self.assertIsNotNone(store.get("model-identity", "reducer", [1, 2, 3]))

    def test_slot_truncates_cache_to_common_prefix(self):
        store = SlotPrefixCache()
        cache = [KVCache(offset=4)]
        store.put("model-identity", "compactor", [10, 11, 12, 13], cache)

        # The next request shares only the first three tokens, so the cache is
        # rolled back to the common prefix instead of replaying divergent tokens.
        plan = store.get("model-identity", "compactor", [10, 11, 12, 99, 100])

        self.assertEqual(plan.hit_tokens, 3)
        self.assertEqual(plan.prompt_suffix, (99, 100))
        self.assertEqual(cache_offsets(plan.cache), (3,))

    def test_slot_rejects_cache_shorter_than_common_prefix(self):
        store = SlotPrefixCache()
        cache = [KVCache(offset=3)]
        store.put("model-identity", "reducer", [10, 11, 12], cache)
        cache[0].offset = 2

        self.assertIsNone(store.get("model-identity", "reducer", [10, 11, 12, 13]))

    def test_clear_specific_slot_only(self):
        store = SlotPrefixCache()
        store.put("model-identity", "reducer", [1], [KVCache(offset=1)])
        store.put("model-identity", "safety", [2], [KVCache(offset=1)])

        store.clear("reducer")

        self.assertIsNone(store.get("model-identity", "reducer", [1, 9]))
        self.assertIsNotNone(store.get("model-identity", "safety", [2, 9]))
        self.assertGreater(store.resident_bytes, 0)

    def test_put_rejects_offset_mismatch_and_rotating_cache(self):
        self.assertFalse(SlotPrefixCache().put("m", "reducer", [1, 2], [KVCache(offset=1)]))
        self.assertFalse(SlotPrefixCache().put("m", "reducer", [1, 2], [RotatingKVCache(offset=2)]))


if __name__ == "__main__":
    unittest.main()
