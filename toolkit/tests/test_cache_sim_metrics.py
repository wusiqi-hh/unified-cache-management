"""Tests for cache-sim reuse metrics (reuse distance, working set, ratios)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucm_toolkit.tools.cache_sim.metrics import (  # noqa: E402
    compute_metrics,
    hit_rate_upper_bound,
    reuse_distances,
    reuse_distances_naive,
)
from ucm_toolkit.tools.cache_sim.model import AccessKind, Record  # noqa: E402


def recs(*block_ids: str) -> list:
    """Build a list of READ records from block ids."""
    return [Record(timestamp=float(i), block_id=b) for i, b in enumerate(block_ids)]


class ReuseDistanceTest(unittest.TestCase):
    def test_known_sequence(self):
        records = recs("A", "B", "A", "C", "A")
        self.assertEqual(
            reuse_distances(records),
            [float("inf"), float("inf"), 1, float("inf"), 1],
        )

    def test_consecutive_repeats_are_zero_distance(self):
        records = recs("A", "A", "A")
        self.assertEqual(reuse_distances(records), [float("inf"), 0, 0])

    def test_matches_naive_on_permutations(self):
        import random

        blocks = ["A", "B", "C", "D"]
        rng = random.Random(1234)
        for _ in range(300):
            seq = [rng.choice(blocks) for _ in range(40)]
            records = recs(*seq)
            self.assertEqual(
                list(reuse_distances(records)),
                list(reuse_distances_naive(records)),
            )

    def test_ignores_non_reference_kinds(self):
        records = [
            Record(timestamp=0, block_id="A", kind=AccessKind.READ),
            Record(timestamp=1, block_id="B", kind=AccessKind.PREFETCH),
            Record(timestamp=2, block_id="A", kind=AccessKind.READ),
        ]
        # Only the two READs are references; A's distance is 0 (no distinct
        # reference block between them once PREFETCH is excluded).
        self.assertEqual(reuse_distances(records), [float("inf"), 0])


class MetricsTest(unittest.TestCase):
    def test_reuse_ratio_and_counts(self):
        records = recs("A", "A", "B")
        metrics = compute_metrics(records)
        self.assertEqual(metrics.total_accesses, 3)
        self.assertEqual(metrics.total_references, 3)
        self.assertEqual(metrics.unique_blocks, 2)
        # Two of three references re-reference a seen block.
        self.assertAlmostEqual(metrics.reuse_ratio, 2 / 3)

    def test_byte_reuse_ratio_weighted(self):
        records = [
            Record(timestamp=0, block_id="A", size=10),
            Record(timestamp=1, block_id="A", size=10),
            Record(timestamp=2, block_id="B", size=100),
        ]
        metrics = compute_metrics(records)
        self.assertEqual(metrics.unique_blocks, 2)
        self.assertAlmostEqual(metrics.byte_reuse_ratio, 10 / 120)

    def test_working_set_halves(self):
        records = recs(*["A", "B", "C", "D", "E", "F"])
        metrics = compute_metrics(records)
        self.assertEqual(metrics.working_set_first_half, 3)
        self.assertEqual(metrics.working_set_second_half, 3)

    def test_cold_references_count(self):
        records = recs("A", "B", "A", "B", "C")
        metrics = compute_metrics(records)
        self.assertEqual(metrics.cold_references, 3)


class UpperBoundTest(unittest.TestCase):
    def test_upper_bound_matches_lru_stack_property(self):
        records = recs("A", "B", "A", "C", "A")
        # Distances: [inf, inf, 1, inf, 1]; capacity 2 hits the two distance-1 refs.
        self.assertAlmostEqual(hit_rate_upper_bound(records, 2), 2 / 5)
        self.assertAlmostEqual(hit_rate_upper_bound(records, 1), 0.0)


if __name__ == "__main__":
    unittest.main()