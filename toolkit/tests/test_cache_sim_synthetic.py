"""Tests for cache-sim synthetic trace generators."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucm_toolkit.tools.cache_sim.model import AccessKind  # noqa: E402
from ucm_toolkit.tools.cache_sim.synthetic import (  # noqa: E402
    generate,
    generator_names,
    generator_schema,
    mixed_trace,
    prefix_reuse_trace,
    scan_trace,
    working_set_trace,
    write_jsonl,
    zipf_trace,
)

# Generators the registry is expected to expose.
EXPECTED_GENERATORS = {"zipf", "working-set", "prefix-reuse", "scan", "mixed"}


class SyntheticGeneratorTest(unittest.TestCase):
    def test_registered_generators(self):
        self.assertEqual(set(generator_names()), EXPECTED_GENERATORS)

    def test_generator_schemas_have_types_and_defaults(self):
        for name in EXPECTED_GENERATORS:
            schema = generator_schema(name)
            self.assertTrue(schema, name)
            for entry in schema:
                self.assertEqual(len(entry), 4)
                self.assertIn(entry[1], ("int", "float"))

    def test_zipf_determinism_and_counts(self):
        a = zipf_trace(blocks=100, accesses=1000, skew=1.0, seed=7)
        b = zipf_trace(blocks=100, accesses=1000, skew=1.0, seed=7)
        self.assertEqual([r.block_id for r in a], [r.block_id for r in b])
        self.assertEqual(len(a), 1000)
        self.assertLessEqual(len({r.block_id for r in a}), 100)

    def test_zipf_skew_concentrates_popularity(self):
        flat = zipf_trace(blocks=200, accesses=20_000, skew=0.0, seed=1)
        hot = zipf_trace(blocks=200, accesses=20_000, skew=2.5, seed=1)

        def top_share(records, k=10):
            counts = {}
            for r in records:
                counts[r.block_id] = counts.get(r.block_id, 0) + 1
            top = sum(sorted(counts.values(), reverse=True)[:k])
            return top / len(records)

        self.assertGreater(top_share(hot), top_share(flat))

    def test_working_set_trace_bounds(self):
        records = working_set_trace(blocks=512, accesses=5000, stack_depth=64, seed=2)
        self.assertEqual(len(records), 5000)
        ids = {r.block_id for r in records}
        # Rank is at most stack_depth (and at most blocks).
        self.assertLessEqual(len(ids), 64)

    def test_prefix_reuse_has_shared_prefix(self):
        records = prefix_reuse_trace(
            prefix_blocks=16,
            conversations=10,
            min_suffix=4,
            max_suffix=8,
            revisit_prob=0.0,
            seed=3,
        )
        ids = [r.block_id for r in records]
        # The first 16 records are the shared prefix.
        self.assertEqual(ids[:16], [f"prefix-{i:06d}" for i in range(1, 17)])
        # Every conversation begins with the shared prefix.
        prefix = f"prefix-{1:06d}"
        self.assertEqual(ids.count(prefix), 10)

    def test_scan_trace_within_range(self):
        records = scan_trace(blocks=256, scans=4, hot_blocks=8, hot_prob=0.0, seed=4)
        self.assertEqual(len(records), 256 * 4)
        self.assertEqual(records[0].block_id, "blk-000001")

    def test_mixed_trace_kinds(self):
        records = mixed_trace(blocks=100, accesses=1000, write_ratio=1.0, seed=5)
        self.assertTrue(all(r.kind is AccessKind.WRITE for r in records))
        records = mixed_trace(blocks=100, accesses=1000, write_ratio=0.0, seed=5)
        self.assertTrue(all(r.kind is AccessKind.READ for r in records))

    def test_generate_dispatches(self):
        records = generate("zipf", blocks=50, accesses=200, seed=9)
        self.assertEqual(len(records), 200)

    def test_write_and_reread_jsonl_roundtrip(self):
        records = zipf_trace(blocks=20, accesses=100, seed=11)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "t.jsonl"
            write_jsonl(records, str(path))
            from ucm_toolkit.tools.cache_sim.trace import read_jsonl

            reread = read_jsonl(str(path))
        self.assertEqual([r.block_id for r in records], [r.block_id for r in reread])
        self.assertEqual([r.kind for r in records], [r.kind for r in reread])


if __name__ == "__main__":
    unittest.main()