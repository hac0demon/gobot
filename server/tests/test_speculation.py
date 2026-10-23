import unittest
import importlib
from unittest.mock import patch

from server import speculation


class DraftBlockSizeTests(unittest.TestCase):
    def test_default_and_valid_bounds(self):
        self.assertEqual(speculation.resolve_draft_block_size(), 4)
        self.assertEqual(speculation.resolve_draft_block_size(None, default=2), 2)
        for value in (2, 4, 8):
            with self.subTest(value=value):
                self.assertEqual(speculation.resolve_draft_block_size(value), value)

    def test_invalid_explicit_values_fail_instead_of_clamping(self):
        for value in (0, 1, 9, -1, 1.0, True, "4"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    speculation.resolve_draft_block_size(value)

    def test_invalid_registry_default_fails(self):
        for value in (0, 1, 9, False):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    speculation.resolve_draft_block_size(default=value)


class SpeculationStatsTests(unittest.TestCase):
    def test_import_is_independent_of_mlx_dependencies(self):
        # The module itself must remain safe to import before MLX is initialized.
        with patch("server.speculation.importlib.import_module", side_effect=AssertionError("eager import")):
            importlib.reload(speculation)
            self.assertEqual(speculation.resolve_draft_block_size(3), 3)

    def test_snapshots_and_reads_installed_native_counters(self):
        class Drafter:
            speculative_total_rounds = 0
            speculative_total_accepted = 0.0
            speculative_total_drafted = 0

        drafter = Drafter()
        def native_snapshot(actual):
            return (
                getattr(actual, "speculative_total_rounds", 0),
                getattr(actual, "speculative_total_accepted", 0.0),
                getattr(actual, "speculative_total_drafted", 0),
            )

        def native_since(actual, snapshot):
            current = native_snapshot(actual)
            rounds = current[0] - snapshot[0]
            if rounds <= 0:
                return None, None, None
            return rounds, int(current[1] - snapshot[1]), current[2] - snapshot[2]

        with patch.object(speculation, "_native_stats_helpers", return_value=(
            native_snapshot,
            native_since,
        )):
            snapshot = speculation.snapshot_speculation_stats(drafter)
            self.assertEqual(snapshot, (0, 0.0, 0))
            drafter.speculative_total_rounds = 3
            drafter.speculative_total_accepted = 7.0
            drafter.speculative_total_drafted = 12
            stats = speculation.speculation_stats_since(drafter, snapshot)

        self.assertEqual(stats, {
            "rounds": 3,
            "accepted": 7,
            "drafted": 12,
            "acceptance_rate": 7 / 12,
        })

    def test_absent_native_stats_remain_null(self):
        with patch.object(speculation, "_native_stats_helpers", return_value=(None, None)):
            snapshot = speculation.snapshot_speculation_stats(object())
            stats = speculation.speculation_stats_since(object(), snapshot)
        self.assertIsNone(snapshot)
        self.assertEqual(stats, {
            "rounds": None,
            "accepted": None,
            "drafted": None,
            "acceptance_rate": None,
        })

    def test_missing_or_invalid_deltas_remain_null(self):
        cases = (
            None,
            (0, 0, 0),
            (-1, 2, 3),
            (2, -1, 3),
            (2, 4, 3),
            (2, 1, -3),
            (2.5, 1, 3),
            (2, float("nan"), 3),
        )
        for counters in cases:
            with self.subTest(counters=counters):
                with patch.object(speculation, "_native_stats_helpers", return_value=(
                    lambda _: (1, 2, 3),
                    lambda *_: counters,
                )):
                    result = speculation.speculation_stats_since(object(), (1, 2, 3))
                self.assertEqual(result, {
                    "rounds": None,
                    "accepted": None,
                    "drafted": None,
                    "acceptance_rate": None,
                })

    def test_snapshot_rejects_negative_and_nonfinite_native_values(self):
        for snapshot in ((-1, 0, 0), (1, -1.0, 2), (1, 0, float("inf")), (1.5, 0, 2)):
            with self.subTest(snapshot=snapshot):
                with patch.object(speculation, "_native_stats_helpers", return_value=(
                    lambda _: snapshot, lambda *_: (1, 1, 1),
                )):
                    self.assertIsNone(speculation.snapshot_speculation_stats(object()))


if __name__ == "__main__":
    unittest.main()
