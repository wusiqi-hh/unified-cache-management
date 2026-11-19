"""Report rendering for cache-sim (text tables, JSON, CSV).

Rendering is separated from computation so the CLI stays thin and the same
results can be emitted as a human-readable table or machine-readable JSON
without duplicating logic.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import asdict
from typing import List, Sequence

from .metrics import ReuseMetrics
from .planning import CapacityRecommendation, knee_index
from .simulator import CurvePoint, SimulationResult

# ANSI colour codes (disabled on non-tty / --no-color).
_RESET = "\033[0m"
_BOLD = "\033[1m"
_DIM = "\033[2m"
_CYAN = "\033[36m"
_GREEN = "\033[32m"
_YELLOW = "\033[33m"


def _c(text: str, code: str, color: bool) -> str:
    return f"{code}{text}{_RESET}" if color else text


def _pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def _hr(width: int = 78) -> str:
    return "\u2500" * width


def render_metrics(metrics: ReuseMetrics, color: bool = True) -> str:
    """Render :class:`ReuseMetrics` as a labelled report."""
    lines: List[str] = []
    title = _c("KV-cache trace reuse analysis", _BOLD + _CYAN, color)
    lines.append(title)
    lines.append(_c(_hr(), _DIM, color))

    rows = [
        ("accesses", str(metrics.total_accesses)),
        ("references (read+write)", str(metrics.total_references)),
        ("reads", str(metrics.read_count)),
        ("writes", str(metrics.write_count)),
        ("unique blocks (working set)", str(metrics.unique_blocks)),
        ("total bytes referenced", str(metrics.total_bytes)),
        ("reuse ratio (infinite cache)", _pct(metrics.reuse_ratio)),
        ("byte reuse ratio", _pct(metrics.byte_reuse_ratio)),
        ("cold (first) references", str(metrics.cold_references)),
        ("mean reuse distance", _fmt_dist(metrics.mean_reuse_distance)),
        ("median reuse distance", _fmt_dist(metrics.median_reuse_distance)),
        ("p90 reuse distance", _fmt_dist(metrics.p90_reuse_distance)),
        ("max reuse distance", _fmt_dist(metrics.max_reuse_distance)),
        ("working set (1st half)", str(metrics.working_set_first_half)),
        ("working set (2nd half)", str(metrics.working_set_second_half)),
    ]
    width = max(len(label) for label, _ in rows)
    for label, value in rows:
        lines.append(f"  {label.ljust(width)}  {value}")

    if metrics.histogram.buckets:
        lines.append("")
        lines.append(_c("  reuse-distance histogram (blocks)", _BOLD, color))
        for label, _upper, count in metrics.histogram.buckets:
            bar = "#" * min(60, count)
            lines.append(f"    {label.rjust(10)}  {count:>8}  {bar}")

    lines.append(_c(_hr(), _DIM, color))
    return "\n".join(lines)


def _fmt_dist(value: float) -> str:
    if value == float("inf"):
        return "inf"
    if value >= 10_000_000:
        return f"{value:.2e}"
    if value == int(value):
        return str(int(value))
    return f"{value:.1f}"


def render_simulation(results: Sequence[SimulationResult], color: bool = True) -> str:
    """Render one or more :class:`SimulationResult` rows as a table."""
    header = (
        "policy",
        "capacity",
        "hit rate",
        "byte hit",
        "hits",
        "misses",
        "refs",
    )
    rows = [
        (
            r.policy,
            str(r.capacity),
            _pct(r.hit_rate),
            _pct(r.byte_hit_rate),
            str(r.hits),
            str(r.misses),
            str(r.references),
        )
        for r in results
    ]
    table = _render_table(header, rows, color=color)
    title = _c("KV-cache cache simulation", _BOLD + _CYAN, color)
    return title + "\n" + _c(_hr(), _DIM, color) + "\n" + table + _c(_hr(), _DIM, color)


def render_curve(
    points: Sequence[CurvePoint],
    color: bool = True,
    recommendation: CapacityRecommendation | None = None,
) -> str:
    """Render a hit-rate curve (one policy) plus knee and recommendation."""
    lines: List[str] = []
    lines.append(
        _c(
            f"Hit-rate curve — policy={points[0].policy if points else '-'}",
            _BOLD + _CYAN,
            color,
        )
    )
    lines.append(_c(_hr(), _DIM, color))

    header = ("capacity", "hit rate", "byte hit", "hits", "misses")
    rows = [
        (
            str(p.capacity),
            _pct(p.hit_rate),
            _pct(p.byte_hit_rate),
            str(p.hits),
            str(p.misses),
        )
        for p in points
    ]
    knee = knee_index(points)
    if knee >= 0:
        kp = points[knee]
        marker = _c(" (knee)", _YELLOW, color)
        rows[knee] = (
            str(kp.capacity) + marker,
            _pct(kp.hit_rate) + marker,
            _pct(kp.byte_hit_rate),
            str(kp.hits),
            str(kp.misses),
        )
    lines.append(_render_table(header, rows, color=color))

    if recommendation is not None:
        lines.append("")
        if recommendation.found:
            lines.append(
                _c(
                    f"  target {_pct(recommendation.target_hit_rate)} reached at "
                    f"capacity {recommendation.capacity} "
                    f"(achieved {_pct(recommendation.achieved_hit_rate)})",
                    _GREEN,
                    color,
                )
            )
        else:
            lines.append(
                _c(
                    f"  target {_pct(recommendation.target_hit_rate)} NOT reached; "
                    f"best {_pct(recommendation.achieved_hit_rate)} at "
                    f"capacity {recommendation.capacity}",
                    _YELLOW,
                    color,
                )
            )
    lines.append(_c(_hr(), _DIM, color))
    return "\n".join(lines)


def _render_table(
    header: Sequence[str], rows: Sequence[Sequence[str]], color: bool
) -> str:
    """Render a plain-text aligned table (no ANSI inside cell content)."""
    columns = list(zip(header, *rows))
    widths = [max(len(str(cell)) for cell in column) for column in columns]
    lines: List[str] = []
    header_line = "  " + "  ".join(
        _c(str(h).ljust(widths[i]), _BOLD, color) for i, h in enumerate(header)
    )
    lines.append(header_line)
    for row in rows:
        line = "  " + "  ".join(
            str(cell).ljust(widths[i]) for i, cell in enumerate(row)
        )
        lines.append(line)
    return "\n".join(lines)


# --- JSON ------------------------------------------------------------------------


def metrics_to_dict(metrics: ReuseMetrics) -> dict:
    data = asdict(metrics)
    return data


def simulation_to_dict(result: SimulationResult) -> dict:
    return asdict(result)


def curve_to_dict(points: Sequence[CurvePoint]) -> dict:
    return {"points": [asdict(p) for p in points]}


def recommendation_to_dict(rec: CapacityRecommendation) -> dict:
    return asdict(rec)


def render_json(payload: dict) -> str:
    return json.dumps(payload, indent=2, sort_keys=False)


# --- CSV -------------------------------------------------------------------------


def curve_to_csv(points: Sequence[CurvePoint]) -> str:
    """Serialise a hit-rate curve as CSV text (capacity,hit_rate,byte_hit_rate)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(("capacity", "hit_rate", "byte_hit_rate", "hits", "misses"))
    for point in points:
        writer.writerow(
            (
                point.capacity,
                f"{point.hit_rate:.6f}",
                f"{point.byte_hit_rate:.6f}",
                point.hits,
                point.misses,
            )
        )
    return buffer.getvalue()


def curves_to_csv(curves: dict, capacities: Sequence[int]) -> str:
    """Serialise multiple hit-rate curves to CSV (capacity + one column each)."""
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    names = sorted(curves)
    writer.writerow(("capacity",) + tuple(names))
    # Index curves by capacity for alignment.
    indexed = {name: {p.capacity: p.hit_rate for p in curves[name]} for name in names}
    for capacity in capacities:
        writer.writerow(
            (capacity,)
            + tuple(f"{indexed[name].get(capacity, 0.0):.6f}" for name in names)
        )
    return buffer.getvalue()