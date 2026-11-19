"""Tests for cache-sim trace parsing (formats, aliases, errors)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ucm_toolkit.tools.cache_sim.errors import (  # noqa: E402
    TraceFormatError,
    UnknownTraceFormatError,
)
from ucm_toolkit.tools.cache_sim.model import AccessKind  # noqa: E402
from ucm_toolkit.tools.cache_sim.trace import (  # noqa: E402
    guess_format,
    read_blocks,
    read_csv,
    read_jsonl,
    read_trace,
    read_ucm,
)


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


class TraceJsonlTest(unittest.TestCase):
    def test_read_basic_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp) / "t.jsonl",
                '{"block_id": "a", "kind": "read"}\n'
                '{"block_id": "b", "kind": "write", "size": 4096}\n',
            )
            records = read_jsonl(str(path))
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].block_id, "a")
        self.assertEqual(records[0].kind, AccessKind.READ)
        self.assertEqual(records[1].kind, AccessKind.WRITE)
        self.assertEqual(records[1].size, 4096)

    def test_field_aliases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp) / "t.jsonl",
                '{"hash": "h1", "op": "load"}\n'
                '{"id": "h2", "type": "dump", "bytes": 100, "ts": 5}\n',
            )
            records = read_jsonl(str(path))
        self.assertEqual(records[0].block_id, "h1")
        self.assertEqual(records[0].kind, AccessKind.READ)
        self.assertEqual(records[1].block_id, "h2")
        self.assertEqual(records[1].kind, AccessKind.WRITE)
        self.assertEqual(records[1].size, 100)
        self.assertEqual(records[1].timestamp, 5.0)

    def test_missing_block_id_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "t.jsonl", '{"kind": "read"}\n')
            with self.assertRaises(TraceFormatError):
                read_jsonl(str(path))

    def test_skips_comments_and_blank_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp) / "t.jsonl",
                "# a comment\n\n{'block_id': 'a'}\n",
            )
            records = read_jsonl(str(path))
        self.assertEqual(len(records), 1)


class TraceCsvTest(unittest.TestCase):
    def test_read_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp) / "t.csv",
                "block_id,kind,size,timestamp\n"
                "a,read,1,0\n"
                "b,dump,2,1\n",
            )
            records = read_csv(str(path))
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].block_id, "a")
        self.assertEqual(records[1].kind, AccessKind.WRITE)
        self.assertEqual(records[1].size, 2)

    def test_read_tsv_with_delimiter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "t.csv", "hash\top\na\tread\n")
            records = read_trace(str(path), format_name="csv", delimiter="\t")
        self.assertEqual(records[0].block_id, "a")


class TraceBlocksTest(unittest.TestCase):
    def test_read_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "t.blocks", "aaa\nbbb\n# comment\nccc\n")
            records = read_blocks(str(path))
        self.assertEqual([r.block_id for r in records], ["aaa", "bbb", "ccc"])
        self.assertTrue(all(r.kind is AccessKind.READ for r in records))


class TraceUcmTest(unittest.TestCase):
    def test_read_ucm(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(
                Path(tmp) / "t.ucm",
                "1 read a 512\n"
                "2 dump b\n"
                "c\n",
            )
            records = read_ucm(str(path))
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0].block_id, "a")
        self.assertEqual(records[0].kind, AccessKind.READ)
        self.assertEqual(records[0].size, 512)
        self.assertEqual(records[1].kind, AccessKind.WRITE)
        self.assertEqual(records[1].size, 1)
        # Line without kind defaults to READ and index timestamp.
        self.assertEqual(records[2].kind, AccessKind.READ)
        self.assertEqual(records[2].block_id, "c")


class TraceDetectionTest(unittest.TestCase):
    def test_guess_format(self):
        self.assertEqual(guess_format("a.jsonl"), "jsonl")
        self.assertEqual(guess_format("a.json"), "jsonl")
        self.assertEqual(guess_format("a.csv"), "csv")
        self.assertEqual(guess_format("a.log"), "ucm")
        self.assertEqual(guess_format("a.unknown"), "blocks")

    def test_unknown_format_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = _write(Path(tmp) / "t.txt", "x\n")
            with self.assertRaises(UnknownTraceFormatError):
                read_trace(str(path), format_name="nope")


if __name__ == "__main__":
    unittest.main()