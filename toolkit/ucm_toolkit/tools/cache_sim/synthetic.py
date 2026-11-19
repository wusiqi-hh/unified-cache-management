"""Synthetic trace generators for cache-sim.

These generators produce representative KV-cache block-access streams so the
tool can be evaluated and demonstrated without a running inference engine (or
with one, before real traces are available). They model the three reuse
patterns UCM optimises for:

* shared-prefix / multi-turn reuse (:func:`prefix_reuse_trace`)
* hot-block popularity skew (:func:`zipf_trace`)
* working-set recency (:func:`working_set_trace`, :func:`scan_trace`)

Every generator is deterministic when given a ``seed``, which makes tests and
reproducible reports possible.
"""

from __future__ import annotations

import random
from typing import Callable, Dict, Iterator, List, Sequence

from .model import AccessKind, Record

# --- deterministic PRNG helpers -------------------------------------------------


def _make_rng(seed: int | None) -> random.Random:
    return random.Random(seed)


def _zipf_rank(rng: random.Random, n: int, skew: float) -> int:
    """Return a 1-based rank sampled from a Zipf-like distribution over ``n``.

    Uses the standard inverse-CDF (power-law) sampler. ``skew`` greater than
    ``1`` concentrates mass on a few hot blocks; ``skew == 0`` is uniform.
    """
    if skew <= 0:
        return rng.randint(1, n) if n > 0 else 1
    if n <= 0:
        return 1
    # Harmonic-style normalisation via a prefix of the generalised harmonic
    # numbers, computed directly (fine for the block-counts traces reach).
    h = sum(1.0 / (i ** skew) for i in range(1, n + 1))
    u = rng.random()
    cumulative = 0.0
    for rank in range(1, n + 1):
        cumulative += (1.0 / (rank ** skew)) / h
        if u <= cumulative:
            return rank
    return n


# --- individual generators ------------------------------------------------------


def zipf_trace(
    blocks: int = 1024,
    accesses: int = 100_000,
    skew: float = 1.0,
    seed: int | None = None,
) -> List[Record]:
    """Generate a READ-only trace with Zipf-like block popularity.

    Args:
        blocks: Number of distinct blocks.
        accesses: Number of accesses to generate.
        skew: Zipf skew parameter (> 1 = very hot head).
        seed: Deterministic seed.
    """
    rng = _make_rng(seed)
    records: List[Record] = []
    for index in range(accesses):
        rank = _zipf_rank(rng, blocks, skew)
        records.append(
            Record(timestamp=float(index), block_id=f"blk-{rank:06d}")
        )
    return records


def working_set_trace(
    blocks: int = 512,
    accesses: int = 50_000,
    stack_depth: int = 128,
    seed: int | None = None,
) -> List[Record]:
    """Generate a trace with LRU-style working-set recency.

    Each access picks a rank according to a triangle distribution so that the
    most-recently-inserted ``stack_depth`` blocks dominate, modelling a
    conversation whose recent turns are revisited frequently (a classic
    LRU-friendly workload).
    """
    rng = _make_rng(seed)

    def triangular_rank() -> int:
        # Two uniform draws: the min is skewed toward low ranks.
        a = rng.randint(1, stack_depth)
        b = rng.randint(1, stack_depth)
        return min(a, b)

    records: List[Record] = []
    for index in range(accesses):
        rank = triangular_rank()
        if rank > blocks:
            rank = blocks
        records.append(
            Record(timestamp=float(index), block_id=f"blk-{rank:06d}")
        )
    return records


def prefix_reuse_trace(
    prefix_blocks: int = 256,
    conversations: int = 200,
    min_suffix: int = 8,
    max_suffix: int = 64,
    revisit_prob: float = 0.6,
    seed: int | None = None,
) -> List[Record]:
    """Generate a shared-prefix, multi-turn conversation trace.

    Every conversation re-reads the same ``prefix_blocks`` (the system prompt /
    shared context) and then appends a unique suffix, which is exactly the
    reuse structure UCM's prefix lookup exploits. With ``revisit_prob`` the
    suffix of an earlier conversation is also re-read, adding longer-range
    reuse.
    """
    rng = _make_rng(seed)
    records: List[Record] = []
    history: List[List[str]] = []  # previously generated suffixes
    timestamp = 0

    def emit(block_id: str) -> None:
        nonlocal timestamp
        records.append(Record(timestamp=float(timestamp), block_id=block_id))
        timestamp += 1

    for _ in range(conversations):
        # Shared prefix, always read first.
        for rank in range(1, prefix_blocks + 1):
            emit(f"prefix-{rank:06d}")
        # Occasionally re-read a previous conversation's suffix (long-range reuse).
        if history and rng.random() < revisit_prob:
            for block_id in rng.choice(history):
                emit(block_id)
        # Append a fresh suffix.
        suffix_len = rng.randint(min_suffix, max_suffix)
        suffix = [f"suffix-{len(history):05d}-{i:04d}" for i in range(suffix_len)]
        history.append(suffix)
        for block_id in suffix:
            emit(block_id)
    return records


def scan_trace(
    blocks: int = 4096,
    scans: int = 40,
    hot_blocks: int = 64,
    hot_prob: float = 0.3,
    seed: int | None = None,
) -> List[Record]:
    """Generate a sequential-scan trace with a hot working-set overlay.

    Models a periodic corpus scan (sequential read of all blocks) interleaved
    with recurring accesses to a small hot set (e.g. active sessions). This
    workload is hard for LRU, which the scan portion evicts repeatedly.
    """
    rng = _make_rng(seed)
    records: List[Record] = []
    timestamp = 0

    def emit(rank: int) -> None:
        nonlocal timestamp
        records.append(Record(timestamp=float(timestamp), block_id=f"blk-{rank:06d}"))
        timestamp += 1

    for _ in range(scans):
        for rank in range(1, blocks + 1):
            if rng.random() < hot_prob:
                emit(rng.randint(1, hot_blocks))
            emit(rank)
    return records


def mixed_trace(
    blocks: int = 1024,
    accesses: int = 50_000,
    write_ratio: float = 0.3,
    skew: float = 0.8,
    seed: int | None = None,
) -> List[Record]:
    """Generate a READ/WRITE mixed trace with Zipf popularity.

    Writes model the engine dumping freshly computed blocks; reads model
    lookups. Both draw from the same popularity distribution so the trace has a
    naturally correlated read/write working set.
    """
    rng = _make_rng(seed)
    records: List[Record] = []
    for index in range(accesses):
        rank = _zipf_rank(rng, blocks, skew)
        kind = AccessKind.WRITE if rng.random() < write_ratio else AccessKind.READ
        records.append(
            Record(timestamp=float(index), block_id=f"blk-{rank:06d}", kind=kind)
        )
    return records


# --- registry --------------------------------------------------------------------

Generator = Callable[..., List[Record]]

# name -> (function, ordered list of (arg, type, default, help))
_GENERATORS: Dict[str, tuple] = {}


def register_generator(*, name: str, args: Sequence[tuple]) -> Callable[[Generator], Generator]:
    """Decorator to register a synthetic generator with a typed argument schema."""

    def decorator(func: Generator) -> Generator:
        _GENERATORS[name] = (func, list(args))
        return func

    return decorator


def _register_builtin_generators() -> Dict[str, tuple]:
    """Populate the built-in generator registry (idempotent)."""
    if _GENERATORS:
        return _GENERATORS

    register_generator(
        name="zipf",
        args=[
            ("blocks", "int", 1024, "number of distinct blocks"),
            ("accesses", "int", 100000, "number of accesses"),
            ("skew", "float", 1.0, "Zipf skew (> 1 = hot head)"),
        ],
    )(zipf_trace)

    register_generator(
        name="working-set",
        args=[
            ("blocks", "int", 512, "number of distinct blocks"),
            ("accesses", "int", 50000, "number of accesses"),
            ("stack_depth", "int", 128, "recency working-set size"),
        ],
    )(working_set_trace)

    register_generator(
        name="prefix-reuse",
        args=[
            ("prefix_blocks", "int", 256, "shared prefix length"),
            ("conversations", "int", 200, "number of conversations"),
            ("min_suffix", "int", 8, "minimum suffix length"),
            ("max_suffix", "int", 64, "maximum suffix length"),
            ("revisit_prob", "float", 0.6, "suffix revisit probability"),
        ],
    )(prefix_reuse_trace)

    register_generator(
        name="scan",
        args=[
            ("blocks", "int", 4096, "blocks per full scan"),
            ("scans", "int", 40, "number of full scans"),
            ("hot_blocks", "int", 64, "hot working-set size"),
            ("hot_prob", "float", 0.3, "hot-set access probability"),
        ],
    )(scan_trace)

    register_generator(
        name="mixed",
        args=[
            ("blocks", "int", 1024, "number of distinct blocks"),
            ("accesses", "int", 50000, "number of accesses"),
            ("write_ratio", "float", 0.3, "fraction of writes"),
            ("skew", "float", 0.8, "Zipf skew"),
        ],
    )(mixed_trace)

    return _GENERATORS


def generator_names() -> List[str]:
    """Return the names of registered synthetic generators, sorted."""
    _register_builtin_generators()
    return sorted(_GENERATORS)


def generator_schema(name: str) -> List[tuple]:
    """Return the ordered argument schema ``(arg, type, default, help)``."""
    _register_builtin_generators()
    if name not in _GENERATORS:
        raise ValueError(f"unknown generator {name!r}")
    return list(_GENERATORS[name][1])


def generate(name: str, **kwargs) -> List[Record]:
    """Generate a synthetic trace by name, forwarding keyword arguments.

    The ``seed`` keyword is accepted by every generator even when absent from
    its schema; unknown keyword arguments raise :class:`TypeError`.
    """
    _register_builtin_generators()
    if name not in _GENERATORS:
        raise ValueError(f"unknown generator {name!r}")
    func = _GENERATORS[name][0]
    return func(**kwargs)


def write_jsonl(records: Sequence[Record], path: str) -> None:
    """Write a trace as JSONL for later replay or sharing."""
    import json

    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(
                json.dumps(
                    {
                        "timestamp": record.timestamp,
                        "block_id": record.block_id,
                        "kind": record.kind.value,
                        "size": record.size,
                    },
                    separators=(",", ":"),
                )
                + "\n"
            )


def iter_generator(name: str, **kwargs) -> Iterator[Record]:
    """Stream a generator's records lazily (convenience wrapper)."""
    yield from generate(name, **kwargs)