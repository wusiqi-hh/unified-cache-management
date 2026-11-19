"""Command-line interface for the cache-sim tool.

Subcommands
-----------

``analyze``     Reuse statistics: hit ratio, reuse distance, working set.
``simulate``    Replay a trace against one or more eviction policies.
``plan``        Sweep capacities to build hit-rate curves and size the cache.
``gen``         Generate a synthetic trace (zipf, working-set, prefix-reuse, ...).
``list-policies`` List available eviction policies.

All read subcommands accept ``--format`` (auto-detected by default) and
``--json`` for machine-readable output. See ``cache-sim <cmd> --help``.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from typing import List, Optional, Sequence

from . import __version__
from .errors import (
    CacheSimError,
    EmptyTraceError,
    InvalidCapacityError,
)
from .metrics import compute_metrics, reference_records
from .model import Record
from .planning import (
    capacity_range,
    find_capacity_for_hit_rate,
)
from .policies import get_policy, policy_description, policy_names
from .report import (
    curves_to_csv,
    recommendation_to_dict,
    render_curve,
    render_json,
    render_metrics,
    render_simulation,
    simulation_to_dict,
)
from .simulator import simulate, simulate_curves
from .synthetic import (
    generate,
    generator_names,
    generator_schema,
    write_jsonl,
)
from .trace import TRACE_FORMATS, read_trace


def _block_level(records: Sequence[Record]) -> List[Record]:
    """Force block-level semantics: every block has size 1."""
    return [replace(r, size=1) for r in records]


def _color_enabled(args: argparse.Namespace) -> bool:
    """Whether ANSI colour should be used (never under a non-tty / StringIO)."""
    isatty = getattr(sys.stdout, "isatty", None)
    return (not getattr(args, "no_color", False)) and bool(isatty and isatty())


def _working_set(records: Sequence[Record]) -> int:
    return len({r.block_id for r in reference_records(records)})


def _default_capacity(records: Sequence[Record]) -> int:
    return max(1, _working_set(records) // 2)


def _load_trace(args: argparse.Namespace) -> List[Record]:
    try:
        records = read_trace(
            args.trace, format_name=args.format, delimiter=getattr(args, "delimiter", ",")
        )
    except OSError as exc:
        raise CacheSimError(
            f"cannot read trace {args.trace}: {exc}", exit_code=2
        ) from exc
    if not records:
        raise EmptyTraceError(args.trace)
    return records


def _add_trace_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("trace", help="trace file path ('-' for stdin)")
    parser.add_argument(
        "--format",
        choices=TRACE_FORMATS,
        default=None,
        help="trace format (default: auto-detect from extension)",
    )
    parser.add_argument(
        "--delimiter", default=",", help="CSV delimiter (only for --format csv)"
    )


def _add_output_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--json", action="store_true", help="emit JSON output")
    parser.add_argument("--no-color", action="store_true", help="disable ANSI colour")


# --- analyze ----------------------------------------------------------------------


def _cmd_analyze(args: argparse.Namespace) -> int:
    records = _load_trace(args)
    if not args.byte_level:
        records = _block_level(records)
    metrics = compute_metrics(records)
    color = _color_enabled(args)
    if args.json:
        print(render_json({"kind": "analyze", "metrics": _metrics_dict(metrics)}))
    else:
        print(render_metrics(metrics, color=color))
    return 0


def _metrics_dict(metrics) -> dict:
    from .report import metrics_to_dict

    return metrics_to_dict(metrics)


# --- simulate ---------------------------------------------------------------------


def _cmd_simulate(args: argparse.Namespace) -> int:
    records = _load_trace(args)
    if not args.byte_level:
        records = _block_level(records)

    capacities = _resolve_capacities(args, records)
    results = []
    for name in args.policy:
        for capacity in capacities:
            policy = get_policy(name, capacity, records=records, seed=args.seed)
            results.append(simulate(policy, records))

    color = _color_enabled(args)
    if args.json:
        print(
            render_json(
                {
                    "kind": "simulate",
                    "results": [simulation_to_dict(r) for r in results],
                }
            )
        )
    else:
        print(render_simulation(results, color=color))
    return 0


def _resolve_capacities(args: argparse.Namespace, records: Sequence[Record]) -> List[int]:
    if args.capacity:
        capacities = list(args.capacity)
    else:
        capacities = [_default_capacity(records)]
    return sorted(set(max(1, int(c)) for c in capacities))


# --- plan -------------------------------------------------------------------------


def _cmd_plan(args: argparse.Namespace) -> int:
    records = _load_trace(args)
    if not args.byte_level:
        records = _block_level(records)

    capacities = capacity_range(
        records,
        steps=args.steps,
        min_capacity=args.min_capacity,
        max_capacity=args.max_capacity,
    )

    policies = []
    for name in args.policy:
        policies.append(get_policy(name, capacities[-1], records=records, seed=args.seed))

    curves = simulate_curves(records, policies, capacities)
    color = _color_enabled(args)

    if args.csv:
        if args.output:
            _write_curves_csv(args, curves, capacities)
        else:
            sys.stdout.write(curves_to_csv(curves, capacities))
        return 0

    recommendations = {}
    if args.target_hit_rate is not None:
        for name in args.policy:
            recommendations[name] = find_capacity_for_hit_rate(
                records, name, args.target_hit_rate
            )

    if args.json:
        payload = {
            "kind": "plan",
            "capacities": capacities,
            "curves": {
                name: [p.__dict__ for p in points] for name, points in curves.items()
            },
        }
        if recommendations:
            payload["recommendations"] = {
                name: recommendation_to_dict(rec)
                for name, rec in recommendations.items()
            }
        print(render_json(payload))
        return 0

    for name in sorted(curves):
        rec = recommendations.get(name)
        print(render_curve(curves[name], color=color, recommendation=rec))
        print()
    return 0


def _write_curves_csv(args: argparse.Namespace, curves, capacities: List[int]) -> None:
    text = curves_to_csv(curves, capacities)
    with open(args.output, "w", encoding="utf-8") as handle:
        handle.write(text)


# --- gen --------------------------------------------------------------------------


def _cmd_gen(args: argparse.Namespace) -> int:
    if args.kind not in generator_names():
        raise InvalidCapacityError(
            f"unknown generator {args.kind!r}; choices: {', '.join(generator_names())}"
        )
    kwargs = dict(args.kwargs)
    if args.seed is not None:
        kwargs["seed"] = args.seed
    records = generate(args.kind, **kwargs)
    write_jsonl(records, args.output)
    if not args.quiet:
        print(
            f"wrote {len(records)} records to {args.output} "
            f"(generator={args.kind})",
            file=sys.stderr,
        )
    return 0


# --- list-policies ----------------------------------------------------------------


def _cmd_list_policies(args: argparse.Namespace) -> int:
    names = policy_names()
    width = max(len(n) for n in names)
    for name in names:
        print(f"  {name.ljust(width)}  {policy_description(name)}")
    return 0


# --- parser -----------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cache-sim",
        description="Trace-driven KV-cache reuse & capacity-planning simulator.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--version", action="version", version=f"cache-sim {__version__}"
    )
    subparsers = parser.add_subparsers(dest="command")

    # analyze
    p = subparsers.add_parser("analyze", help="compute reuse statistics")
    _add_trace_args(p)
    p.add_argument(
        "--byte-level",
        action="store_true",
        help="use record sizes (bytes) instead of block-level (size=1)",
    )
    _add_output_args(p)
    p.set_defaults(handler=_cmd_analyze)

    # simulate
    p = subparsers.add_parser("simulate", help="replay a trace against policies")
    _add_trace_args(p)
    p.add_argument(
        "--policy",
        action="append",
        required=True,
        help="policy name (repeatable); see 'cache-sim list-policies'",
    )
    p.add_argument(
        "--capacity",
        action="append",
        type=int,
        help="cache capacity (repeatable); default = half the working set",
    )
    p.add_argument(
        "--byte-level",
        action="store_true",
        help="use record sizes (bytes) instead of block-level (size=1)",
    )
    p.add_argument("--seed", type=int, default=None, help="seed for random policy")
    _add_output_args(p)
    p.set_defaults(handler=_cmd_simulate)

    # plan
    p = subparsers.add_parser("plan", help="sweep capacities for hit-rate curves")
    _add_trace_args(p)
    p.add_argument(
        "--policy",
        action="append",
        required=True,
        help="policy name (repeatable)",
    )
    p.add_argument("--min-capacity", type=int, default=None)
    p.add_argument("--max-capacity", type=int, default=None)
    p.add_argument("--steps", type=int, default=24)
    p.add_argument(
        "--target-hit-rate",
        type=float,
        default=None,
        help="also find the capacity reaching this hit rate (e.g. 0.9)",
    )
    p.add_argument(
        "--byte-level",
        action="store_true",
        help="use record sizes (bytes) instead of block-level (size=1)",
    )
    p.add_argument("--seed", type=int, default=None, help="seed for random policy")
    p.add_argument(
        "--csv", action="store_true", help="emit hit-rate curves as CSV"
    )
    p.add_argument("--output", "-o", default=None, help="write CSV to this file")
    _add_output_args(p)
    p.set_defaults(handler=_cmd_plan)

    # gen
    p = subparsers.add_parser("gen", help="generate a synthetic trace")
    p.add_argument("kind", choices=generator_names(), help="generator name")
    p.add_argument("-o", "--output", required=True, help="output JSONL path")
    p.add_argument("--seed", type=int, default=None, help="deterministic seed")
    p.add_argument(
        "--quiet", action="store_true", help="suppress the summary line"
    )
    p.add_argument(
        "kwargs",
        nargs=argparse.REMAINDER,
        help="generator params as key=value pairs (e.g. blocks=4096 accesses=100000)",
    )
    p.set_defaults(handler=_cmd_gen)

    # list-policies
    p = subparsers.add_parser("list-policies", help="list eviction policies")
    p.set_defaults(handler=_cmd_list_policies)

    return parser


def _parse_kwargs(kwargs: List[str]) -> dict:
    """Parse ``key=value`` pairs into typed values using the generator schema."""
    parsed = {}
    for token in kwargs:
        if "=" not in token:
            raise InvalidCapacityError(f"expected key=value, got {token!r}")
        key, value = token.split("=", 1)
        parsed[key] = value
    return parsed


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 0

    # gen uses a REMAINDER list of key=value pairs; type them here.
    if args.command == "gen":
        try:
            args.kwargs = _parse_kwargs(args.kwargs)
            schema = dict(
                (entry[0], entry[1]) for entry in generator_schema(args.kind)
            )
            for key in list(args.kwargs):
                if key not in schema:
                    raise InvalidCapacityError(
                        f"unknown generator param {key!r} for {args.kind!r}; "
                        f"choices: {', '.join(schema)}"
                    )
                type_name = schema[key]
                args.kwargs[key] = (
                    int(args.kwargs[key])
                    if type_name == "int"
                    else float(args.kwargs[key])
                )
        except InvalidCapacityError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return exc.exit_code
        except ValueError as exc:
            print(f"error: invalid generator value: {exc}", file=sys.stderr)
            return 2

    try:
        return int(args.handler(args))
    except CacheSimError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return exc.exit_code
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())