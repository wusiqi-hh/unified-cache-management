"""Tests for the cache-sim simulation engine."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucm_toolkit.tools.cache_sim.model import AccessKind, Record  # noqa: E402
from ucm_toolkit.tools.cache_sim.policies import LRUPolicy  # noqa: E402
from ucm_toolkit.tools.cache_sim.simulator import (  # noqa: E402
    simulate,
    simulate_curve,
    simulate_many,
)


def recs(*block_ids: str) -> list:
    return [Record(timestamp=float(i), block_id=b) for i, b in enumerate(block_ids)]


class SimulateTest(unittest.TestCase):
    def test_aggregate_numbers(self):
        result = simulate(LRUPolicy(2), recs("A", "B", "A", "C"))
        self.assertEqual(result.references, 4)
        self.assertEqual(result.hits, 1)  # only the second A hits
        self.assertEqual(result.misses, 3)
        self.assertAlmostEqual(result.hit_rate, 0.25)

    def test_read_write_split(self):
        records = [
            Record(timestamp=0, block_id="A", kind=AccessKind.READ),
            Record(timestamp=1, block_id="A", kind=AccessKind.READ),
            Record(timestamp=2, block_id="A", kind=AccessKind.WRITE),
        ]
        result = simulate(LRUPolicy(4), records)
        self.assertEqual(result.read_references, 2)
        self.assertEqual(result.read_hits, 1)  # only the second read hits
        self.assertEqual(result.write_references, 1)
        self.assertEqual(result.write_hits, 1)  # the write hits the resident A

    def test_byte_level_weighting(self):
        records = [
            Record(timestamp=0, block_id="A", size=10),
            Record(timestamp=1, block_id="A", size=10),
            Record(timestamp=2, block_id="B", size=90),
        ]
        result = simulate(LRUPolicy(100), records)
        self.assertEqual(result.bytes_requested, 110)
        self.assertEqual(result.bytes_hit, 10)

    def test_prefetch_counted_separately(self):
        records = [
            Record(timestamp=0, block_id="A", kind=AccessKind.READ),
            Record(timestamp=1, block_id="B", kind=AccessKind.PREFETCH),
            Record(timestamp=2, block_id="B", kind=AccessKind.PREFETCH),
        ]
        result = simulate(LRUPolicy(4), records)
        self.assertEqual(result.references, 1)
        self.assertEqual(result.prefetches, 2)
        self.assertEqual(result.prefetch_hits, 1)  # second prefetch hits

    def test_reset_isolates_runs(self):
        policy = LRUPolicy(3)
        first = simulate(policy, recs("A", "B", "C", "D", "A"))
        # Policy retains post-run state; a second simulate resets first.
        second = simulate(policy, recs("A", "B"))
        self.assertEqual(second.hits, 0)
        self.assertEqual(policy.resident_count, 2)

    def test_simulate_many(self):
        results = simulate_many(recs("A", "B", "A", "B"), [LRUPolicy(1), LRUPolicy(2)])
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].capacity, 1)
        self.assertEqual(results[1].capacity, 2)

    def test_simulate_curve(self):
        points = simulate_curve(recs("A", "B", "A", "B", "A"), LRUPolicy(2), [1, 2])
        self.assertEqual([p.capacity for p in points], [1, 2])
        self.assertGreaterEqual(points[1].hit_rate, points[0].hit_rate)


if __name__ == "__main__":
    unittest.main()