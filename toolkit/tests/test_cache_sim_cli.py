"""End-to-end CLI tests for the cache-sim tool."""

from __future__ import annotations

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucm_toolkit.tools.cache_sim.cli import main  # noqa: E402


def _write_trace(tmp: str, text: str = "") -> str:
    path = Path(tmp) / "trace.jsonl"
    path.write_text(
        text
        or (
            '{"block_id": "a", "kind": "read"}\n'
            '{"block_id": "b", "kind": "read"}\n'
            '{"block_id": "a", "kind": "read"}\n'
            '{"block_id": "c", "kind": "read"}\n'
            '{"block_id": "a", "kind": "read"}\n'
        ),
        encoding="utf-8",
    )
    return str(path)


class CliAnalyzeTest(unittest.TestCase):
    def test_analyze_prints_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_trace(tmp)
            output = io.StringIO()
            with redirect_stdout(output):
                result = main(["analyze", path])
        self.assertEqual(result, 0)
        self.assertIn("reuse", output.getvalue())
        self.assertIn("unique blocks", output.getvalue())

    def test_analyze_json_parseable(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_trace(tmp)
            output = io.StringIO()
            with redirect_stdout(output):
                result = main(["analyze", path, "--json"])
        self.assertEqual(result, 0)
        data = json.loads(output.getvalue())
        self.assertEqual(data["kind"], "analyze")
        self.assertIn("metrics", data)

    def test_analyze_missing_file_reports_error(self):
        err = io.StringIO()
        with redirect_stderr(err):
            result = main(["analyze", "/nonexistent/trace.jsonl"])
        self.assertNotEqual(result, 0)
        self.assertIn("error:", err.getvalue())


class CliSimulateTest(unittest.TestCase):
    def test_simulate_single_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_trace(tmp)
            output = io.StringIO()
            with redirect_stdout(output):
                result = main(["simulate", path, "--policy", "lru", "--capacity", "3"])
        self.assertEqual(result, 0)
        self.assertIn("lru", output.getvalue())
        self.assertIn("hit rate", output.getvalue())

    def test_simulate_multiple_policies_and_capacities(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_trace(tmp)
            output = io.StringIO()
            with redirect_stdout(output):
                result = main(
                    [
                        "simulate",
                        path,
                        "--policy",
                        "lru",
                        "--policy",
                        "lfu",
                        "--capacity",
                        "2",
                        "--capacity",
                        "4",
                    ]
                )
        self.assertEqual(result, 0)
        self.assertEqual(output.getvalue().count("hit rate"), 1)  # one header
        self.assertIn("lfu", output.getvalue())

    def test_simulate_unknown_policy_reports_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_trace(tmp)
            err = io.StringIO()
            with redirect_stderr(err):
                result = main(["simulate", path, "--policy", "bogus"])
        self.assertNotEqual(result, 0)
        self.assertIn("unknown policy", err.getvalue())


class CliPlanTest(unittest.TestCase):
    def test_plan_prints_curve(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_trace(tmp)
            output = io.StringIO()
            with redirect_stdout(output):
                result = main(
                    ["plan", path, "--policy", "lru", "--steps", "4"]
                )
        self.assertEqual(result, 0)
        self.assertIn("Hit-rate curve", output.getvalue())

    def test_plan_with_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            # High-reuse trace: a single block referenced 5 times, so even a
            # capacity-1 cache reaches a high hit rate.
            path = Path(tmp) / "trace.jsonl"
            path.write_text(
                "\n".join(
                    '{"block_id": "a", "kind": "read"}' for _ in range(5)
                )
                + "\n",
                encoding="utf-8",
            )
            output = io.StringIO()
            with redirect_stdout(output):
                result = main(
                    ["plan", str(path), "--policy", "lru", "--steps", "4", "--target-hit-rate", "0.8"]
                )
        self.assertEqual(result, 0)
        self.assertIn("reached", output.getvalue())

    def test_plan_csv_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write_trace(tmp)
            out_path = Path(tmp) / "curve.csv"
            result = main(
                [
                    "plan",
                    path,
                    "--policy",
                    "lru",
                    "--steps",
                    "4",
                    "--csv",
                    "--output",
                    str(out_path),
                ]
            )
        self.assertEqual(result, 0)
        self.assertTrue(out_path.exists())
        self.assertIn("capacity", out_path.read_text(encoding="utf-8"))


class CliGenTest(unittest.TestCase):
    def test_gen_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "t.jsonl"
            result = main(
                ["gen", "zipf", "-o", str(out_path), "blocks=64", "accesses=500", "skew=1.2"]
            )
            self.assertEqual(result, 0)
            self.assertTrue(out_path.exists())
            lines = out_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 500)

    def test_gen_bad_param_reports_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "t.jsonl"
            err = io.StringIO()
            with redirect_stderr(err):
                result = main(["gen", "zipf", "-o", str(out_path), "nope=1"])
            self.assertNotEqual(result, 0)


class CliListPoliciesTest(unittest.TestCase):
    def test_lists_policies(self):
        output = io.StringIO()
        with redirect_stdout(output):
            result = main(["list-policies"])
        self.assertEqual(result, 0)
        text = output.getvalue()
        self.assertIn("lru", text)
        self.assertIn("arc", text)
        self.assertIn("belady", text)


if __name__ == "__main__":
    unittest.main()