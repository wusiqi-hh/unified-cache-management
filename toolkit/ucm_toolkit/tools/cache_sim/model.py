"""Core data model for cache-sim traces and accesses.

A *trace* is a sequence of :class:`Record` objects. Each record describes one
interaction between the inference engine and the unified cache at the granularity
of a single KV-cache block:

* ``READ``  — the engine looks up / loads a block (block hash supplied).
* ``WRITE`` — the engine dumps a block to storage (the block now exists).
* ``PREFETCH`` — the engine hints that a block will be needed soon.
* ``DELETE`` — the block is invalidated / released and leaves the cache.

The model deliberately keeps block identity as an opaque, hashable string so it
works with any block-addressing scheme (vLLM content hashes, numeric ids, ...).

Both block-level and byte-level simulations are supported. Every record carries
a ``size`` measured in the capacity unit of the simulation: ``1`` in block-level
mode, or the byte size of the block in byte-level mode.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Iterator, List, Sequence


class AccessKind(str, Enum):
    """The kind of access a record represents."""

    READ = "read"
    WRITE = "write"
    PREFETCH = "prefetch"
    DELETE = "delete"

    # Aliases accepted when parsing trace files.
    @classmethod
    def from_token(cls, token: str) -> "AccessKind":
        """Map a raw trace token/adjective to an :class:`AccessKind`.

        Unknown tokens raise :class:`ValueError` so parsers can surface them as a
        :class:`~cache_sim.errors.TraceFormatError` with a line number.
        """
        value = token.strip().lower()
        table = {
            "read": cls.READ,
            "load": cls.READ,
            "get": cls.READ,
            "lookup": cls.READ,
            "r": cls.READ,
            "write": cls.WRITE,
            "dump": cls.WRITE,
            "store": cls.WRITE,
            "put": cls.WRITE,
            "save": cls.WRITE,
            "commit": cls.WRITE,
            "w": cls.WRITE,
            "prefetch": cls.PREFETCH,
            "fetch": cls.PREFETCH,
            "hint": cls.PREFETCH,
            "p": cls.PREFETCH,
            "delete": cls.DELETE,
            "remove": cls.DELETE,
            "evict": cls.DELETE,
            "invalidate": cls.DELETE,
            "free": cls.DELETE,
            "d": cls.DELETE,
        }
        if value not in table:
            raise ValueError(f"unknown access kind {token!r}")
        return table[value]


@dataclass(frozen=True)
class Record:
    """A single block access in a trace.

    Attributes:
        timestamp: Logical or wall-clock time of the access. Traces without an
            explicit timestamp use a monotonically increasing counter.
        block_id: Opaque block identifier (content hash, numeric id, ...).
        kind: The access kind (READ / WRITE / PREFETCH / DELETE).
        size: Size in simulation capacity units (1 for block-level, bytes for
            byte-level). Defaults to 1.
    """

    timestamp: float
    block_id: str
    kind: AccessKind = AccessKind.READ
    size: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.block_id, str) or self.block_id == "":
            raise ValueError("block_id must be a non-empty string")
        if not isinstance(self.timestamp, (int, float)):
            raise ValueError("timestamp must be numeric")
        if not isinstance(self.size, int) or self.size < 0:
            raise ValueError("size must be a non-negative int")
        if not isinstance(self.kind, AccessKind):
            object.__setattr__(self, "kind", AccessKind(self.kind))


@dataclass
class TraceMetadata:
    """Summary metadata describing a parsed trace."""

    path: str
    record_count: int = 0
    format: str = "unknown"
    unique_blocks: int = 0
    read_count: int = 0
    write_count: int = 0
    prefetch_count: int = 0
    delete_count: int = 0
    total_bytes: int = 0
    min_size: int = 0
    max_size: int = 0


def normalize_records(
    records: Iterable[Record], *, assign_timestamps: bool = False
) -> List[Record]:
    """Validate and materialise an iterable of records.

    When ``assign_timestamps`` is true, records missing a timestamp (sentinel
    ``timestamp < 0``) are assigned the running index, keeping stable ordering
    even when a source omits time values.
    """
    result: List[Record] = []
    for index, record in enumerate(records):
        if not isinstance(record, Record):
            raise TypeError(f"expected Record, got {type(record).__name__}")
        if assign_timestamps and record.timestamp < 0:
            record = Record(
                timestamp=float(index),
                block_id=record.block_id,
                kind=record.kind,
                size=record.size,
            )
        result.append(record)
    return result


def metadata(records: Sequence[Record], path: str = "", fmt: str = "unknown") -> TraceMetadata:
    """Compute :class:`TraceMetadata` for a sequence of records."""
    unique: set = set()
    meta = TraceMetadata(path=path, format=fmt, record_count=len(records))
    sizes = [r.size for r in records]
    for record in records:
        unique.add(record.block_id)
        if record.kind is AccessKind.READ:
            meta.read_count += 1
        elif record.kind is AccessKind.WRITE:
            meta.write_count += 1
        elif record.kind is AccessKind.PREFETCH:
            meta.prefetch_count += 1
        elif record.kind is AccessKind.DELETE:
            meta.delete_count += 1
        meta.total_bytes += record.size
    meta.unique_blocks = len(unique)
    if sizes:
        meta.min_size = min(sizes)
        meta.max_size = max(sizes)
    return meta


def iter_block_ids(records: Iterable[Record]) -> Iterator[str]:
    """Yield just the block ids in trace order (convenience for analysis)."""
    for record in records:
        yield record.block_id