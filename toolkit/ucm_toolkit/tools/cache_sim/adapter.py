"""cache-sim tool adapter (registers the tool with ucm-toolkit)."""

from __future__ import annotations

import argparse

from ...registry import ToolAdapter


class CacheSimTool(ToolAdapter):
    """Adapter for the trace-driven KV-cache reuse & capacity simulator."""

    name = "cache-sim"
    aliases = ("cache_sim", "cachesim", "kv-cache-sim")
    description = (
        "Replay KV-cache block-access traces to measure reuse (hit ratio, "
        "reuse distance, working set), compare eviction policies (LRU, ARC, "
        "LIRS, GDSF, ...), and plan cache capacity for a target hit rate."
    )
    buildable = False

    def add_run_args(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("args", nargs="*", help="Arguments forwarded to cache-sim")

    def run(self, tool_args: list[str]) -> int:
        from .cli import main

        try:
            return int(main(tool_args))
        except SystemExit as exc:
            if isinstance(exc.code, int):
                return exc.code
            return 0 if exc.code is None else 1

    def doctor(self, args: argparse.Namespace | None = None) -> int:
        print(f"{self.name}: pure Python, no environment checks")
        return 0
