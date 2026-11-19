"""Toolkit-level tests for cache-sim (registration, dispatch, doctor)."""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucm_toolkit import registry  # noqa: E402
from ucm_toolkit.cli import main  # noqa: E402


class CacheSimToolkitTest(unittest.TestCase):
    def setUp(self):
        registry._TOOLS.clear()
        registry._ALIASES.clear()

    def test_registered_top_level_tool(self):
        registry.init_builtin_tools()
        tool = registry.get("cache-sim")
        self.assertEqual(tool.name, "cache-sim")
        self.assertIn("cache_sim", tool.aliases)
        self.assertFalse(tool.buildable)
        # Alias resolves to the same tool.
        self.assertEqual(registry.get("cache_sim"), tool)

    def test_cli_list_shows_cache_sim(self):
        registry.init_builtin_tools()
        output = io.StringIO()
        with redirect_stdout(output):
            main(["list"])
        self.assertIn("cache-sim", output.getvalue())

    def test_cli_dispatches_help(self):
        registry.init_builtin_tools()
        output = io.StringIO()
        with redirect_stdout(output):
            result = main(["run", "cache-sim", "--help"])
        self.assertEqual(result, 0)
        self.assertIn("simulate", output.getvalue())

    def test_doctor_advertises_tool(self):
        registry.init_builtin_tools()
        output = io.StringIO()
        with redirect_stdout(output):
            result = main(["doctor", "cache-sim"])
        self.assertEqual(result, 0)
        self.assertIn("cache-sim", output.getvalue())

    def test_tool_has_readme(self):
        readme = (
            ROOT
            / "ucm_toolkit"
            / "tools"
            / "cache_sim"
            / "README.md"
        )
        self.assertTrue(readme.exists())


if __name__ == "__main__":
    unittest.main()