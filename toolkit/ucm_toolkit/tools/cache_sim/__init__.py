"""Trace-driven KV-cache reuse and capacity-planning simulator.

``cache-sim`` replays block-access traces (the sequence of block hashes an
inference engine looks up and dumps to the unified cache) against pluggable
eviction/admission policies. It answers the questions a UCM operator asks
before sizing a deployment:

* How much of my workload's block reuse can a given cache capacity absorb?
* Which policy (LRU, ARC, LIRS, GDSF, ...) gives the best hit rate for my trace?
* What is the reuse distance / working set of my workload, and therefore how
  much cache should I provision to reach a target hit rate?

The tool is pure Python standard library, so it runs anywhere a trace file can
be produced, without an accelerator or the UCM native backend.
"""

from __future__ import annotations

from .adapter import CacheSimTool

__version__ = "0.1.0"

__all__ = ["CacheSimTool", "__version__"]
