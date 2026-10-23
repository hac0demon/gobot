"""Tiny real MLX cache snapshot checks; no model weights are loaded."""
import importlib.util
import unittest

from server.runtime import clone_state_snapshot_cache, supports_state_snapshot_cache


@unittest.skipUnless(importlib.util.find_spec("mlx") and importlib.util.find_spec("mlx_lm"),
                     "requires the server's MLX runtime")
class MLXCacheSnapshotSmokeTests(unittest.TestCase):
    def test_full_and_rotating_cache_snapshots_match_cold_append(self):
        import os
        if os.environ.get("GOBOT_TEST_MLX") != "1":
            self.skipTest("set GOBOT_TEST_MLX=1 for the opt-in, weight-free device smoke test")
        try:
            import mlx.core as mx
            from mlx_lm.models.cache import KVCache, RotatingKVCache
        except ImportError as exc:
            self.skipTest(f"MLX device is unavailable: {exc}")

        def append(cache, tokens):
            for token in tokens:
                key = mx.array([[[[float(token), float(token + 1)]]]])
                value = mx.array([[[[float(token + 2), float(token + 3)]]]])
                cache.update_and_fetch(key, value)
            mx.eval(*cache.state[:2])

        def detached_copy(value):
            copied = value + mx.zeros_like(value)
            mx.eval(copied)
            return copied

        for make_cache in (KVCache, lambda: RotatingKVCache(max_size=3, keep=1)):
            prefix, suffix = (1, 2, 3, 4), (5, 6, 7)
            original = make_cache()
            append(original, prefix)
            snapshot = clone_state_snapshot_cache([original], detached_copy)
            self.assertIsNotNone(snapshot)
            self.assertTrue(supports_state_snapshot_cache(snapshot))
            initial_keys, initial_values = snapshot[0].keys_and_values()
            baseline_keys = detached_copy(initial_keys)
            baseline_values = detached_copy(initial_values)

            # Mutating the live cache cannot mutate the detached checkpoint.
            append(original, suffix)
            self.assertEqual(snapshot[0].offset, len(prefix))
            self.assertEqual(original.offset, len(prefix) + len(suffix))
            saved_keys, saved_values = snapshot[0].keys_and_values()
            self.assertTrue(bool(mx.all(saved_keys == baseline_keys).item()))
            self.assertTrue(bool(mx.all(saved_values == baseline_values).item()))
            live_keys, _ = original.keys_and_values()
            if saved_keys.shape == live_keys.shape:
                self.assertFalse(bool(mx.all(saved_keys == live_keys).item()))
            resumed = snapshot[0]
            append(resumed, suffix)
            cold = make_cache()
            append(cold, prefix + suffix)

            self.assertEqual(resumed.offset, cold.offset)
            if isinstance(resumed, RotatingKVCache):
                self.assertEqual(resumed._idx, cold._idx)
            resumed_keys, resumed_values = resumed.keys_and_values()
            cold_keys, cold_values = cold.keys_and_values()
            self.assertTrue(bool(mx.all(resumed_keys == cold_keys).item()))
            self.assertTrue(bool(mx.all(resumed_values == cold_values).item()))


if __name__ == "__main__":
    unittest.main()
