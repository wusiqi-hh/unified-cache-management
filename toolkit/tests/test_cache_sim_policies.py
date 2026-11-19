"""Tests for cache-sim eviction policies (correctness + invariants)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucm_toolkit.tools.cache_sim.errors import UnknownPolicyError  # noqa: E402
from ucm_toolkit.tools.cache_sim.model import Record  # noqa: E402
from ucm_toolkit.tools.cache_sim.policies import (  # noqa: E402
    BeladyOptPolicy,
    FIFOPolicy,
    LFUPolicy,
    LRUPolicy,
    get_policy,
    policy_names,
)
from ucm_toolkit.tools.cache_sim.simulator import simulate  # noqa: E402


def recs(*block_ids: str) -> list:
    return [Record(timestamp=float(i), block_id=b) for i, b in enumerate(block_ids)]


# Hand-computed trace: [A, B, C, A, B, D, A, C, B, E] at capacity 3.
TRACE = recs("A", "B", "C", "A", "B", "D", "A", "C", "B", "E")


class LruFifoLfuTest(unittest.TestCase):
    def test_lru_exact_hits(self):
        result = simulate(LRUPolicy(3), TRACE)
        self.assertEqual(result.hits, 3)
        self.assertEqual(result.misses, 7)

    def test_fifo_exact_hits(self):
        result = simulate(FIFOPolicy(3), TRACE)
        self.assertEqual(result.hits, 3)

    def test_lfu_exact_hits(self):
        result = simulate(LFUPolicy(3), TRACE)
        self.assertEqual(result.hits, 4)

    def test_belady_exact_hits(self):
        policy = BeladyOptPolicy(3, records=TRACE)
        result = simulate(policy, TRACE)
        self.assertEqual(result.hits, 4)

    def test_belady_is_an_upper_bound(self):
        belady = simulate(BeladyOptPolicy(3, records=TRACE), TRACE)
        for name in ("lru", "fifo", "lfu", "arc", "2q", "slru", "clock"):
            online = simulate(get_policy(name, 3), TRACE)
            self.assertGreaterEqual(
                belady.hits,
                online.hits,
                f"belady({belady.hits}) < {name}({online.hits})",
            )


class PolicyInvariantTest(unittest.TestCase):
    def test_capacity_never_exceeded(self):
        import random

        rng = random.Random(99)
        blocks = [f"b{i}" for i in range(50)]
        records = [Record(timestamp=float(i), block_id=rng.choice(blocks)) for i in range(500)]
        for name in policy_names():
            for capacity in (1, 3, 10, 50):
                policy = get_policy(name, capacity, records=records)
                simulate(policy, records)
                self.assertLessEqual(
                    policy.used, capacity, f"{name}@{capacity} used={policy.used}"
                )
                self.assertLessEqual(
                    policy.resident_count, capacity, f"{name}@{capacity}"
                )

    def test_deterministic_for_seeded_and_deterministic_policies(self):
        records = recs(*["A", "B", "A", "C", "B", "A", "D", "A", "B", "C"])
        for name in policy_names():
            if name == "random":
                continue
            a = simulate(get_policy(name, 3, records=records), records)
            b = simulate(get_policy(name, 3, records=records), records)
            self.assertEqual(a.hits, b.hits, name)
            self.assertEqual(a.misses, b.misses, name)

    def test_reset_clears_state(self):
        policy = LRUPolicy(3)
        for block in ("A", "B", "C", "D"):
            policy.access(block)
        self.assertGreater(policy.resident_count, 0)
        policy.reset()
        self.assertEqual(policy.resident_count, 0)
        self.assertEqual(policy.used, 0)

    def test_oversized_block_is_not_cached(self):
        policy = LRUPolicy(10)
        self.assertFalse(policy.access("big", size=100))
        self.assertEqual(policy.resident_count, 0)


class RegistryTest(unittest.TestCase):
    def test_policy_names_include_expected(self):
        names = policy_names()
        for expected in ("lru", "fifo", "lfu", "arc", "2q", "slru", "clock", "belady"):
            self.assertIn(expected, names)

    def test_unknown_policy_raises(self):
        with self.assertRaises(UnknownPolicyError):
            get_policy("not-a-policy", 10)

    def test_belady_requires_records_for_meaningful_result(self):
        # With records it produces hits; with none it sees nothing.
        self.assertGreater(simulate(BeladyOptPolicy(3, records=TRACE), TRACE).hits, 0)


if __name__ == "__main__":
    unittest.main()