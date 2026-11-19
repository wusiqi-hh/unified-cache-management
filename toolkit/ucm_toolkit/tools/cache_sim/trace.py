"""Trace readers for the cache-sim tool.

Supported formats (auto-detected by :func:`guess_format`, or forced with
``--format``):

``jsonl``
    One JSON object per line. Recognised keys: ``block_id`` / ``hash`` / ``id`` /
    ``key``, ``kind`` / ``op`` / ``type`` / ``action``, ``size`` / ``bytes``,
    ``timestamp`` / ``ts`` / ``time``. Missing kind defaults to ``read``,
    missing size defaults to ``1``, missing timestamp becomes the line index.

``csv``
    Header row names columns; the same aliases as JSONL apply. Comma is the
    default delimiter and may be overridden with ``--delimiter``.

``blocks``
    One block id per line, whitespace/comment trimmed. Every line is a READ of
    size 1. This is the simplest format for pasting a block-hash stream.

``ucm``
    A compact whitespace-separated text log of the form
    ``<timestamp> <kind> <block_id> [size]``, one access per line.

Readers return ``list[Record]``; every record is normalised so downstream
analysis can assume well-formed data.
"""

from __future__ import annotations

import csv
import io
import json
import os
from typing import Iterator, List, Optional

from .errors import TraceFormatError, UnknownTraceFormatError
from .model import AccessKind, Record

# Formats accepted on the command line.
TRACE_FORMATS = ("jsonl", "csv", "blocks", "ucm")

# Field-name aliases recognised across JSONL/CSV/ucm inputs, mapped to the
# canonical model field. Parsers normalise header/keys to lower case after
# stripping surrounding whitespace.
_BLOCK_ID_KEYS = ("block_id", "blockid", "hash", "id", "key", "block", "token")
_KIND_KEYS = ("kind", "op", "type", "action", "operation")
_SIZE_KEYS = ("size", "bytes", "nbytes", "num_bytes", "len")
_TS_KEYS = ("timestamp", "ts", "time", "t", "seq")


def _clean_key(value: str) -> str:
    return value.strip().lower()


def _first(mapping, keys, default=None):
    for key in keys:
        if key in mapping and mapping[key] not in (None, ""):
            return mapping[key]
    return default


def _to_int(value, field: str, line: Optional[int]) -> int:
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise TraceFormatError(f"<line {line}>", f"bad {field}={value!r}", line) from exc


def _to_float(value, field: str, line: Optional[int]) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TraceFormatError(f"<line {line}>", f"bad {field}={value!r}", line) from exc


def _record_from_mapping(
    mapping, line: Optional[int] = None, index: int = 0
) -> Record:
    """Build a :class:`Record` from a string-keyed mapping (JSONL/CSV row)."""
    if not isinstance(mapping, dict):
        raise TraceFormatError("<mapping>", "row is not a mapping", line)

    normalized = {_clean_key(str(k)): v for k, v in mapping.items()}

    block_id = _first(normalized, _BLOCK_ID_KEYS)
    if block_id is None:
        raise TraceFormatError("<mapping>", "missing block id field", line)
    block_id = str(block_id).strip()
    if not block_id:
        raise TraceFormatError("<mapping>", "empty block id", line)

    kind_token = _first(normalized, _KIND_KEYS, default="read")
    try:
        kind = AccessKind.from_token(str(kind_token))
    except ValueError as exc:
        raise TraceFormatError("<mapping>", str(exc), line) from exc

    size = 1
    size_value = _first(normalized, _SIZE_KEYS)
    if size_value is not None:
        size = _to_int(size_value, "size", line)

    ts_value = _first(normalized, _TS_KEYS)
    timestamp = float(index)
    if ts_value is not None:
        timestamp = _to_float(ts_value, "timestamp", line)

    try:
        return Record(timestamp=timestamp, block_id=block_id, kind=kind, size=size)
    except ValueError as exc:
        raise TraceFormatError("<mapping>", str(exc), line) from exc


def read_jsonl(path: str) -> List[Record]:
    """Read a JSON-lines trace."""
    records: List[Record] = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for index, raw_line in enumerate(handle):
            line_text = raw_line.strip()
            if not line_text or line_text.startswith("#"):
                continue
            try:
                obj = json.loads(line_text)
            except ValueError as exc:
                raise TraceFormatError(path, f"invalid JSON: {exc}", index + 1) from exc
            records.append(_record_from_mapping(obj, line=index + 1, index=index))
    return records


def _read_csv_rows(path: str, delimiter: str) -> Iterator[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        header = None
        for row in reader:
            if not row or all(not cell.strip() for cell in row):
                continue
            if header is None:
                header = [cell.strip() for cell in row]
                continue
            record = {}
            for col_index, cell in enumerate(row):
                if col_index < len(header):
                    record[header[col_index]] = cell.strip()
            yield record


def read_csv(path: str, delimiter: str = ",") -> List[Record]:
    """Read a CSV trace with a header row."""
    records: List[Record] = []
    for index, row in enumerate(_read_csv_rows(path, delimiter)):
        records.append(_record_from_mapping(row, line=index + 2, index=index))
    return records


def read_blocks(path: str) -> List[Record]:
    """Read a one-block-id-per-line trace (implicit READ of size 1)."""
    records: List[Record] = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for index, raw_line in enumerate(handle):
            block_id = raw_line.strip()
            if not block_id or block_id.startswith("#"):
                continue
            records.append(Record(timestamp=float(index), block_id=block_id))
    return records


def read_ucm(path: str) -> List[Record]:
    """Read the compact ``ts kind block_id [size]`` whitespace log.

    A line may also omit the timestamp (``kind block_id [size]``), in which case
    the line index is used, and may omit the kind (``block_id``) to mean READ.
    """
    records: List[Record] = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for index, raw_line in enumerate(handle):
            line_text = raw_line.strip()
            if not line_text or line_text.startswith("#"):
                continue
            parts = line_text.split()
            try:
                records.append(_parse_ucm_parts(parts, line=index + 1, index=index))
            except TraceFormatError:
                raise
            except ValueError as exc:
                raise TraceFormatError(path, str(exc), index + 1) from exc
    return records


def _parse_ucm_parts(parts, line: int, index: int) -> Record:
    """Parse one whitespace-split UCM line into a Record."""
    if not parts:
        raise ValueError("empty line")

    # Heuristic: if the first token parses as a float, it is a timestamp.
    cursor = 0
    timestamp = float(index)
    try:
        float(parts[0])
        timestamp = float(parts[0])
        cursor = 1
    except ValueError:
        pass

    # If the next token is a known kind, consume it; else default to READ and
    # treat it as the block id.
    kind = AccessKind.READ
    if cursor < len(parts):
        try:
            kind = AccessKind.from_token(parts[cursor])
            cursor += 1
        except ValueError:
            pass

    if cursor >= len(parts):
        raise ValueError("missing block id")
    block_id = parts[cursor]
    cursor += 1

    size = 1
    if cursor < len(parts):
        try:
            size = int(parts[cursor])
        except ValueError:
            raise ValueError(f"bad size {parts[cursor]!r}")

    return Record(timestamp=timestamp, block_id=block_id, kind=kind, size=size)


_READERS = {
    "jsonl": read_jsonl,
    "csv": read_csv,
    "blocks": read_blocks,
    "ucm": read_ucm,
}


def guess_format(path: str) -> str:
    """Best-effort format detection from a file extension.

    Returns a value in :data:`TRACE_FORMATS`, defaulting to ``"blocks"`` for
    unknown or missing extensions (the simplest format to hand-edit).
    """
    ext = os.path.splitext(path)[1].lower().lstrip(".")
    table = {
        "jsonl": "jsonl",
        "json": "jsonl",
        "ndjson": "jsonl",
        "csv": "csv",
        "tsv": "csv",
        "txt": "blocks",
        "blocks": "blocks",
        "log": "ucm",
        "ucm": "ucm",
    }
    return table.get(ext, "blocks")


def read_trace(
    path: str,
    format_name: Optional[str] = None,
    delimiter: str = ",",
) -> List[Record]:
    """Read a trace file into a list of :class:`Record`.

    Args:
        path: Trace file path (``-`` reads from stdin).
        format_name: One of :data:`TRACE_FORMATS`, or ``None`` to auto-detect.
        delimiter: CSV delimiter (only used by the ``csv`` format).
    """
    if format_name is None:
        format_name = guess_format(path)
    if format_name not in _READERS:
        raise UnknownTraceFormatError(format_name, TRACE_FORMATS)

    if path == "-":
        return _read_stdin(format_name, delimiter)

    reader = _READERS[format_name]
    if format_name == "csv":
        return reader(path, delimiter=delimiter)  # type: ignore[call-arg]
    return reader(path)  # type: ignore[call-arg]


def _read_stdin(format_name: str, delimiter: str) -> List[Record]:
    """Read a trace from standard input (used when path is ``-``)."""
    import sys

    text = sys.stdin.read()
    if format_name == "jsonl":
        records: List[Record] = []
        for index, raw_line in enumerate(text.splitlines()):
            line_text = raw_line.strip()
            if not line_text or line_text.startswith("#"):
                continue
            try:
                obj = json.loads(line_text)
            except ValueError as exc:
                raise TraceFormatError(
                    "<stdin>", f"invalid JSON: {exc}", index + 1
                ) from exc
            records.append(_record_from_mapping(obj, line=index + 1, index=index))
        return records
    if format_name == "csv":
        return _read_csv_text(text, delimiter)
    if format_name == "blocks":
        records = []
        for index, raw_line in enumerate(text.splitlines()):
            block_id = raw_line.strip()
            if not block_id or block_id.startswith("#"):
                continue
            records.append(Record(timestamp=float(index), block_id=block_id))
        return records
    # ucm
    records = []
    for index, raw_line in enumerate(text.splitlines()):
        line_text = raw_line.strip()
        if not line_text or line_text.startswith("#"):
            continue
        records.append(_parse_ucm_parts(line_text.split(), line=index + 1, index=index))
    return records


def _read_csv_text(text: str, delimiter: str) -> List[Record]:
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header = None
    records: List[Record] = []
    for index, row in enumerate(reader):
        if not row or all(not cell.strip() for cell in row):
            continue
        if header is None:
            header = [cell.strip() for cell in row]
            continue
        record = {}
        for col_index, cell in enumerate(row):
            if col_index < len(header):
                record[header[col_index]] = cell.strip()
        records.append(_record_from_mapping(record, line=index + 2, index=index - 1))
    return records


def iter_records(
    path: str,
    format_name: Optional[str] = None,
    delimiter: str = ",",
) -> Iterator[Record]:
    """Stream a trace as an iterator of :class:`Record`.

    Currently implemented as a thin wrapper over :func:`read_trace` for API
    symmetry; large traces can be materialised lazily in a future revision.
    """
    yield from read_trace(path, format_name=format_name, delimiter=delimiter)