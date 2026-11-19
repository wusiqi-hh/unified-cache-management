"""Tests for cache-sim report rendering (text, JSON, CSV)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucm_toolkit.tools.cache_sim.metrics import compute_metrics  # noqa: E402
from ucm_toolkit.tools.cache_sim.model import Record  # noqa: E402
from ucm_toolkit.tools.cache_sim.planning import (  # noqa: E402
    CapacityRecommendation,
)
from ucm_toolkit.tools.cache_sim.report import (  # noqa: E402
    curve_to_csv,
    curves_to_csv,
    render_curve,
    render_json,
    render_metrics,
    render_simulation,
)
from ucm_toolkit.tools.cache_sim.simulator import CurvePoint, SimulationResult  # noqa: E402


def recs(*block_ids: str) -> list:
    return [Record(timestamp=float(i), block_id=b) for i, b in enumerate(block_ids)]


class RenderMetricsTest(unittest.TestCase):
    def test_text_contains_key_figures(self):
        metrics = compute_metrics(recs("A", "A", "B"))
        text = render_metrics(metrics, color=False)
        self.assertIn("accesses", text)
        self.assertIn("unique blocks", text)
        self.assertIn("reuse distance", text)

    def test_json_parseable(self):
        metrics = compute_metrics(recs("A", "A", "B"))
        from ucm_toolkit.tools.cache_sim.report import metrics_to_dict

        payload = metrics_to_dict(metrics)
        self.assertEqual(json.loads(render_json(payload))["unique_blocks"], 2)


class RenderSimulationTest(unittest.TestCase):
    def test_table_contains_rows(self):
        results = [
            SimulationResult(policy="lru", capacity=3, references=4, hits=1, misses=3)
        ]
        text = render_simulation(results, color=False)
        self.assertIn("lru", text)
        self.assertIn("hit rate", text)
        self.assertIn("25.00%", text)


class RenderCurveTest(unittest.TestCase):
    def test_curve_and_recommendation(self):
        points = [
            CurvePoint(1, "lru", 0.2, 0.2, 2, 8),
            CurvePoint(2, "lru", 0.5, 0.5, 5, 5),
            CurvePoint(4, "lru", 0.7, 0.7, 7, 3),
        ]
        rec = CapacityRecommendation(
            policy="lru",
            target_hit_rate=0.5,
            capacity=2,
            achieved_hit_rate=0.5,
            found=True,
            search_upper_bound=4,
        )
        text = render_curve(points, color=False, recommendation=rec)
        self.assertIn("lru", text)
        self.assertIn("capacity 2", text)
        self.assertIn("reached", text)


class CsvTest(unittest.TestCase):
    def test_curve_csv_roundtrip(self):
        points = [
            CurvePoint(1, "lru", 0.25, 0.25, 1, 3),
            CurvePoint(2, "lru", 0.75, 0.75, 3, 1),
        ]
        text = curve_to_csv(points)
        lines = text.strip().splitlines()
        self.assertEqual(lines[0], "capacity,hit_rate,byte_hit_rate,hits,misses")
        self.assertEqual(lines[1].split(",")[0], "1")

    def test_curves_csv_has_one_column_per_policy(self):
        curves = {
            "lru": [
                CurvePoint(1, "lru", 0.1, 0.1, 1, 9),
                CurvePoint(2, "lru", 0.4, 0.4, 4, 6),
            ],
            "lfu": [
                CurvePoint(1, "lfu", 0.2, 0.2, 2, 8),
                CurvePoint(2, "lfu", 0.5, 0.5, 5, 5),
            ],
        }
        text = curves_to_csv(curves, [1, 2])
        header = text.splitlines()[0]
        self.assertIn("lru", header)
        self.assertIn("lfu", header)


if __name__ == "__main__":
    unittest.main()