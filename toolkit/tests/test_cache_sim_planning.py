"""Tests for cache-sim capacity planning helpers."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucm_toolkit.tools.cache_sim.model import Record  # noqa: E402
from ucm_toolkit.tools.cache_sim.planning import (  # noqa: E402
    capacity_range,
    find_capacity_for_hit_rate,
    knee_index,
    marginal_gain,
)
from ucm_toolkit.tools.cache_sim.simulator import CurvePoint  # noqa: E402


def recs(*block_ids: str) -> list:
    return [Record(timestamp=float(i), block_id=b) for i, b in enumerate(block_ids)]


class CapacityRangeTest(unittest.TestCase):
    def test_bounds_and_monotonicity(self):
        caps = capacity_range(recs(*[f"b{i}" for i in range(100)]), steps=10)
        self.assertEqual(caps[0], 1)
        self.assertGreaterEqual(caps[-1], 1)
        self.assertEqual(caps, sorted(set(caps)))

    def test_explicit_bounds_respected(self):
        caps = capacity_range(recs("A", "B"), min_capacity=2, max_capacity=2)
        self.assertEqual(caps, [2])


class KneeIndexTest(unittest.TestCase):
    def test_knee_on_concave_curve(self):
        # Sharply rising then flat: knee near the elbow.
        points = [
            CurvePoint(1, "lru", 0.1, 0.1, 1, 9),
            CurvePoint(2, "lru", 0.4, 0.4, 4, 6),
            CurvePoint(4, "lru", 0.6, 0.6, 6, 4),
            CurvePoint(8, "lru", 0.7, 0.7, 7, 3),
            CurvePoint(16, "lru", 0.72, 0.72, 7, 3),
        ]
        index = knee_index(points)
        self.assertGreaterEqual(index, 0)
        self.assertLess(index, len(points))

    def test_knee_requires_three_points(self):
        self.assertEqual(knee_index([]), -1)
        self.assertEqual(knee_index([CurvePoint(1, "lru", 0.1, 0.1, 1, 9)]), -1)


class FindCapacityTest(unittest.TestCase):
    def test_monotone_hit_rate_curve_reaches_target(self):
        # A small trace with heavy reuse: full working set is 2 blocks, so the
        # whole trace is cacheable at capacity 2.
        records = recs("A", "A", "B", "A", "B", "A", "B")
        rec = find_capacity_for_hit_rate(records, "lru", 0.9)
        self.assertTrue(rec.found)
        self.assertLessEqual(rec.capacity, 2)
        self.assertGreaterEqual(rec.achieved_hit_rate + 1e-9, 0.9)

    def test_target_above_working_set_not_found(self):
        records = recs("A", "B", "C", "A", "B", "C", "A", "B", "C")
        # Reuse ratio is 2/3; a target of 0.99 can never be reached.
        rec = find_capacity_for_hit_rate(records, "lru", 0.99)
        self.assertFalse(rec.found)
        self.assertLess(rec.achieved_hit_rate, 0.99)

    def test_invalid_target_rejected(self):
        with self.assertRaises(ValueError):
            find_capacity_for_hit_rate(recs("A", "A"), "lru", 1.5)


class MarginalGainTest(unittest.TestCase):
    def test_length_is_one_less(self):
        points = [
            CurvePoint(1, "lru", 0.1, 0.1, 1, 9),
            CurvePoint(2, "lru", 0.4, 0.4, 4, 6),
            CurvePoint(4, "lru", 0.6, 0.6, 6, 4),
        ]
        gains = marginal_gain(points)
        self.assertEqual(len(gains), 2)
        self.assertAlmostEqual(gains[0], 0.3)


if __name__ == "__main__":
    unittest.main()