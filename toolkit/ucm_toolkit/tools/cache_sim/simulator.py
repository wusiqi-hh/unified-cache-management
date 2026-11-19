"""Simulation engine: replay a trace against a policy and count hits.

The engine treats READ and WRITE records as *references* that count toward the
hit rate. PREFETCH records are processed as admissions but tracked separately
(they do not count as references), and DELETE records are ignored by the
online policies (their effect is captured by the trace's own re-dump pattern).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

from .model import AccessKind, Record
from .policies import Policy


@dataclass
class SimulationResult:
    """Outcome of replaying a trace against one policy at one capacity."""

    policy: str
    capacity: int
    references: int = 0
    hits: int = 0
    misses: int = 0
    hit_rate: float = 0.0
    bytes_requested: int = 0
    bytes_hit: int = 0
    byte_hit_rate: float = 0.0
    read_references: int = 0
    read_hits: int = 0
    write_references: int = 0
    write_hits: int = 0
    prefetches: int = 0
    prefetch_hits: int = 0
    final_resident_count: int = 0
    final_resident_bytes: int = 0

    @property
    def miss_rate(self) -> float:
        return 1.0 - self.hit_rate


def simulate(policy: Policy, records: Sequence[Record]) -> SimulationResult:
    """Replay ``records`` against ``policy`` and return aggregate statistics.

    The policy's capacity is read from ``policy.capacity``. The policy is reset
    before replaying so the result is independent of prior state.
    """
    policy.reset()
    result = SimulationResult(policy=policy.name, capacity=policy.capacity)

    for record in records:
        kind = record.kind
        size = max(1, record.size)
        if kind is AccessKind.READ or kind is AccessKind.WRITE:
            result.references += 1
            result.bytes_requested += size
            hit = policy.access(record.block_id, size)
            if kind is AccessKind.READ:
                result.read_references += 1
                if hit:
                    result.read_hits += 1
            else:
                result.write_references += 1
                if hit:
                    result.write_hits += 1
            if hit:
                result.hits += 1
                result.bytes_hit += size
            else:
                result.misses += 1
        elif kind is AccessKind.PREFETCH:
            result.prefetches += 1
            if policy.access(record.block_id, size):
                result.prefetch_hits += 1
        # DELETE records are intentionally ignored: online policies in this
        # tool model capacity-driven eviction, not explicit invalidation.

    if result.references:
        result.hit_rate = result.hits / result.references
    if result.bytes_requested:
        result.byte_hit_rate = result.bytes_hit / result.bytes_requested
    result.final_resident_count = policy.resident_count
    result.final_resident_bytes = policy.used
    return result


def simulate_many(
    records: Sequence[Record],
    policies: Sequence[Policy],
) -> List[SimulationResult]:
    """Simulate several policies (any capacities) over the same trace."""
    return [simulate(policy, records) for policy in policies]


@dataclass
class CurvePoint:
    """One (capacity, policy, hit_rate) sample on a hit-rate curve."""

    capacity: int
    policy: str
    hit_rate: float
    byte_hit_rate: float
    hits: int
    misses: int


def simulate_curve(
    records: Sequence[Record],
    policy: Policy,
    capacities: Sequence[int],
) -> List[CurvePoint]:
    """Sweep a policy across several capacities, producing a hit-rate curve.

    ``policy`` is used as a template: each capacity constructs a fresh instance
    so the sweeps are independent. The trace is replayed once per capacity.
    """
    from .policies import get_policy

    points: List[CurvePoint] = []
    name = policy.name
    for capacity in capacities:
        instance = get_policy(name, capacity, records=records)
        result = simulate(instance, records)
        points.append(
            CurvePoint(
                capacity=capacity,
                policy=name,
                hit_rate=result.hit_rate,
                byte_hit_rate=result.byte_hit_rate,
                hits=result.hits,
                misses=result.misses,
            )
        )
    return points


def simulate_curves(
    records: Sequence[Record],
    policies: Sequence[Policy],
    capacities: Sequence[int],
) -> Dict[str, List[CurvePoint]]:
    """Produce hit-rate curves for multiple policies over the same capacities."""
    return {
        policy.name: simulate_curve(records, policy, capacities)
        for policy in policies
    }