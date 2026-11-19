"""Reuse analysis for cache-sim: hit ratios, reuse distance, working set.

Reuse distance (a.k.a. stack distance) computed here uses Mattson's stack
algorithm, implemented with a Fenwick tree over per-block generations for
``O(N log N)`` — exact for block traces of the size this tool targets. A
reference's reuse distance is the number of *distinct* blocks referenced since
its previous reference, or ``inf`` for a first (cold) reference.

From reuse distances the tool derives the well-known cache-sizing facts:

* A cache of capacity ``c`` blocks hits every reference whose reuse distance
  is ``< c``, for *any* policy that retains the ``c`` most-recently-used
  distinct blocks (the LRU stack property). This makes the reuse-distance
  CDF a policy-agnostic upper bound on hit rate vs. capacity.
* The working-set size is the number of distinct blocks referenced, the
  capacity at which a fully-resident cache stops missing.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

from .model import AccessKind, Record

INF = float("inf")

# Access kinds that constitute a *reference* (make a block hot in the stack).
_REFERENCE_KINDS = (AccessKind.READ, AccessKind.WRITE)


def reference_records(records: Sequence[Record]) -> List[Record]:
    """Return the READ/WRITE records, in order (PREFETCH/DELETE excluded)."""
    return [r for r in records if r.kind in _REFERENCE_KINDS]


class _Fenwick:
    """1-indexed Fenwick tree (binary-indexed tree) for prefix sums."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._tree = [0] * (size + 1)

    def add(self, index: int, delta: int) -> None:
        while index <= self._size:
            self._tree[index] += delta
            index += index & -index

    def prefix(self, index: int) -> int:
        total = 0
        while index > 0:
            total += self._tree[index]
            index -= index & -index
        return total


def reuse_distances(records: Sequence[Record]) -> List[int]:
    """Compute exact reuse distance for every reference (Mattson stack).

    Uses the classic "stack distance" formulation: each distinct block holds a
    monotonically increasing generation number, and a Fenwick tree over
    generations yields, for a re-reference, the number of distinct blocks
    referenced since its previous reference — in ``O(N log N)``.

    Returns a list parallel to :func:`reference_records`; the i-th element is
    the reuse distance of the i-th reference (``INF`` for a first reference).
    """
    refs = reference_records(records)
    size = len(refs) + 2
    fenwick = _Fenwick(size)
    generation: Dict[str, int] = {}
    counter = 0
    live = 0
    distances: List[int] = []
    for record in refs:
        block = record.block_id
        old = generation.get(block, 0)
        if old == 0:
            distances.append(INF)
            counter += 1
            generation[block] = counter
            fenwick.add(counter, 1)
            live += 1
        else:
            distances.append(live - fenwick.prefix(old))
            fenwick.add(old, -1)
            counter += 1
            generation[block] = counter
            fenwick.add(counter, 1)
    return distances


def reuse_distances_naive(records: Sequence[Record]) -> List[int]:
    """O(N^2) reference implementation of :func:`reuse_distances`.

    Intended for cross-checking in tests; not used by the CLI. Scans backwards
    from each reference to count the distinct blocks seen since the previous
    occurrence.
    """
    refs = reference_records(records)
    distances: List[int] = []
    for index, record in enumerate(refs):
        seen: set = set()
        found = False
        for previous in reversed(refs[:index]):
            if previous.block_id == record.block_id:
                found = True
                break
            seen.add(previous.block_id)
        distances.append(len(seen) if found else INF)
    return distances


@dataclass
class ReuseDistanceHistogram:
    """Binned reuse-distance counts (upper-bound buckets, units of blocks)."""

    buckets: List[Tuple[str, int, int]] = field(default_factory=list)
    # Each bucket is (label, upper_bound, count); upper_bound INF -> "inf".


def reuse_distance_histogram(distances: Sequence[int]) -> ReuseDistanceHistogram:
    """Bucket reuse distances into power-of-two bins ``(0,2]``, ``(2,4]``, ..."""
    bins: Dict[int, int] = {}  # exponent -> count
    infinite = 0
    for distance in distances:
        if distance == INF:
            infinite += 1
            continue
        if distance <= 0:
            bins[0] = bins.get(0, 0) + 1
            continue
        exponent = int(math.ceil(math.log2(distance + 1)))
        bins[exponent] = bins.get(exponent, 0) + 1

    buckets: List[Tuple[str, int, int]] = []
    for exponent in sorted(bins):
        upper = 2 ** exponent
        lower = 2 ** (exponent - 1) if exponent > 0 else 0
        label = f"({lower},{upper}]" if exponent > 0 else f"[0,{upper}]"
        buckets.append((label, upper, bins[exponent]))
    if infinite:
        buckets.append(("inf", INF, infinite))
    return ReuseDistanceHistogram(buckets=buckets)


@dataclass
class ReuseMetrics:
    """Aggregate reuse statistics for a trace."""

    total_accesses: int = 0
    total_references: int = 0
    read_count: int = 0
    write_count: int = 0
    unique_blocks: int = 0
    total_bytes: int = 0
    # Share of references that re-reference a previously seen block (the
    # "infinite-cache" hit rate; 1 - cold_miss_ratio).
    reuse_ratio: float = 0.0
    # Byte-weighted analogue of reuse_ratio.
    byte_reuse_ratio: float = 0.0
    # Reuse-distance statistics over finite distances.
    mean_reuse_distance: float = 0.0
    median_reuse_distance: float = 0.0
    p90_reuse_distance: float = 0.0
    max_reuse_distance: float = 0.0
    cold_references: int = 0
    histogram: ReuseDistanceHistogram = field(default_factory=ReuseDistanceHistogram)
    # Working-set growth: distinct blocks in the first vs. second half.
    working_set_first_half: int = 0
    working_set_second_half: int = 0


def _percentile(sorted_values: List[int], pct: float) -> float:
    if not sorted_values:
        return 0.0
    if pct <= 0:
        return float(sorted_values[0])
    if pct >= 100:
        return float(sorted_values[-1])
    rank = (len(sorted_values) - 1) * (pct / 100.0)
    lower = int(math.floor(rank))
    upper = int(math.ceil(rank))
    if lower == upper:
        return float(sorted_values[lower])
    weight = rank - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def compute_metrics(records: Sequence[Record]) -> ReuseMetrics:
    """Compute :class:`ReuseMetrics` for a full trace."""
    refs = reference_records(records)
    distances = reuse_distances(records)

    metrics = ReuseMetrics()
    metrics.total_accesses = len(records)
    metrics.total_references = len(refs)

    seen: set = set()
    bytes_seen: int = 0
    reused: int = 0
    reused_bytes: int = 0
    for record in refs:
        if record.kind is AccessKind.READ:
            metrics.read_count += 1
        elif record.kind is AccessKind.WRITE:
            metrics.write_count += 1
        metrics.total_bytes += record.size
        if record.block_id in seen:
            reused += 1
            reused_bytes += record.size
        else:
            seen.add(record.block_id)
        bytes_seen += record.size

    metrics.unique_blocks = len(seen)
    metrics.reuse_ratio = (reused / len(refs)) if refs else 0.0
    metrics.byte_reuse_ratio = (reused_bytes / bytes_seen) if bytes_seen else 0.0

    finite = [d for d in distances if d != INF]
    metrics.cold_references = len(distances) - len(finite)
    if finite:
        finite_sorted = sorted(finite)
        metrics.mean_reuse_distance = statistics.fmean(finite)
        metrics.median_reuse_distance = statistics.median(finite_sorted)
        metrics.p90_reuse_distance = _percentile(finite_sorted, 90.0)
        metrics.max_reuse_distance = float(finite_sorted[-1])
    metrics.histogram = reuse_distance_histogram(distances)

    # Working-set growth across the two halves of the trace.
    half = len(refs) // 2
    metrics.working_set_first_half = len({r.block_id for r in refs[:half]})
    metrics.working_set_second_half = len({r.block_id for r in refs[half:]})
    return metrics


def hit_rate_upper_bound(records: Sequence[Record], capacity: int) -> float:
    """Policy-agnostic hit-rate upper bound at a given capacity.

    Based on the LRU-stack property: a capacity-``c`` cache can hit exactly the
    references whose reuse distance is ``< c``. This is the best any policy can
    do at that capacity, and LRU itself achieves it for references that fit the
    stack model. Returns the fraction of references with reuse distance < c.
    """
    refs = reference_records(records)
    if not refs:
        return 0.0
    distances = reuse_distances(records)
    hits = sum(1 for d in distances if d != INF and d < capacity)
    return hits / len(distances)