"""Capacity planning: hit-rate curves, knee detection, target-hit-rate search.

These helpers turn a trace plus a policy into the answer a UCM operator needs:
"how much cache should I provision?".

* :func:`capacity_range` picks a sensible sweep range from the trace's working
  set.
* :func:`knee_index` finds the point of diminishing returns on a hit-rate curve.
* :func:`find_capacity_for_hit_rate` solves for the smallest capacity that
  reaches a target hit rate (binary search over a monotone curve).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Sequence

from .model import Record
from .policies import get_policy
from .simulator import CurvePoint, simulate


def capacity_range(
    records: Sequence[Record],
    steps: int = 24,
    min_capacity: Optional[int] = None,
    max_capacity: Optional[int] = None,
) -> List[int]:
    """Return a list of capacities to sweep.

    Defaults span ``[1, working_set_size]`` on a roughly geometric grid so the
    interesting low-capacity region is densely sampled while the flat tail is
    covered. Explicit ``min_capacity`` / ``max_capacity`` override the bounds;
    the list is always strictly increasing, positive, and de-duplicated.
    """
    from .metrics import reference_records

    refs = reference_records(records)
    working_set = len({r.block_id for r in refs})
    if min_capacity is None:
        min_capacity = 1
    if max_capacity is None:
        max_capacity = max(1, working_set)

    min_capacity = max(1, int(min_capacity))
    max_capacity = max(min_capacity, int(max_capacity))
    steps = max(2, int(steps))

    if steps >= max_capacity - min_capacity + 1:
        capacities = list(range(min_capacity, max_capacity + 1))
    else:
        # Geometric grid in [min, max]; always includes both endpoints.
        capacities = set()
        for i in range(steps):
            frac = i / (steps - 1)
            value = min_capacity + (max_capacity - min_capacity) * (frac ** 1.5)
            capacities.add(max(min_capacity, int(round(value))))
        capacities.add(min_capacity)
        capacities.add(max_capacity)
        capacities = sorted(capacities)
    return list(dict.fromkeys(capacities))


def knee_index(points: Sequence[CurvePoint]) -> int:
    """Return the index of the "knee" (point of diminishing returns).

    Uses the maximum-perpendicular-distance method (Kneedle-style): the knee is
    the point farthest from the straight line between the first and last
    points. Returns an index into ``points``; ``-1`` when fewer than 3 points.
    """
    if len(points) < 3:
        return -1
    x0, y0 = points[0].capacity, points[0].hit_rate
    x1, y1 = points[-1].capacity, points[-1].hit_rate
    dx, dy = x1 - x0, y1 - y0
    norm = math.hypot(dx, dy)
    if norm == 0:
        return 0

    best_index = 0
    best_distance = -1.0
    for index, point in enumerate(points):
        x, y = point.capacity, point.hit_rate
        # Perpendicular distance from (x, y) to the line (x0,y0)-(x1,y1).
        distance = abs((y1 - y0) * x - (x1 - x0) * y + x1 * y0 - y1 * x0) / norm
        if distance > best_distance:
            best_distance = distance
            best_index = index
    return best_index


@dataclass
class CapacityRecommendation:
    """Result of :func:`find_capacity_for_hit_rate`."""

    policy: str
    target_hit_rate: float
    capacity: int
    achieved_hit_rate: float
    found: bool
    search_upper_bound: int


def find_capacity_for_hit_rate(
    records: Sequence[Record],
    policy_name: str,
    target_hit_rate: float = 0.9,
    *,
    min_capacity: Optional[int] = None,
    max_capacity: Optional[int] = None,
    tolerance: float = 0.005,
) -> CapacityRecommendation:
    """Find the smallest capacity whose hit rate meets ``target_hit_rate``.

    Binary search over a monotone hit-rate curve. The search is bounded by the
    trace working set; if even the full working set does not reach the target,
    ``found`` is ``False`` and ``capacity`` is the upper bound tested.
    """
    if not 0.0 < target_hit_rate <= 1.0:
        raise ValueError("target_hit_rate must be in (0, 1]")
    from .metrics import reference_records

    refs = reference_records(records)
    working_set = max(1, len({r.block_id for r in refs}))

    lo = max(1, int(min_capacity or 1))
    hi = max(lo, int(max_capacity or working_set))

    def hit_rate_at(capacity: int) -> float:
        policy = get_policy(policy_name, capacity, records=records)
        return simulate(policy, records).hit_rate

    hi_rate = hit_rate_at(hi)
    if hi_rate + tolerance < target_hit_rate:
        return CapacityRecommendation(
            policy=policy_name,
            target_hit_rate=target_hit_rate,
            capacity=hi,
            achieved_hit_rate=hi_rate,
            found=False,
            search_upper_bound=hi,
        )

    while lo < hi:
        mid = (lo + hi) // 2
        rate = hit_rate_at(mid)
        if rate + tolerance >= target_hit_rate:
            hi = mid
        else:
            lo = mid + 1

    final_rate = hit_rate_at(lo)
    return CapacityRecommendation(
        policy=policy_name,
        target_hit_rate=target_hit_rate,
        capacity=lo,
        achieved_hit_rate=final_rate,
        found=True,
        search_upper_bound=hi,
    )


def recommend(
    records: Sequence[Record],
    policy_names_: Sequence[str],
    target_hit_rate: float = 0.9,
) -> List[CapacityRecommendation]:
    """Recommend a capacity per policy for a target hit rate."""
    return [
        find_capacity_for_hit_rate(records, name, target_hit_rate)
        for name in policy_names_
    ]


def marginal_gain(points: Sequence[CurvePoint]) -> List[float]:
    """Return per-step marginal hit-rate gain (first difference of the curve)."""
    gains: List[float] = []
    for prev, curr in zip(points, points[1:]):
        gains.append(curr.hit_rate - prev.hit_rate)
    return gains