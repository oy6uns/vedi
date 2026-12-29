"""JSONL I/O that survives Unicode line separators.

`str.splitlines()` breaks on U+2028, U+2029, U+0085 and friends. JSON forbids
raw control characters below 0x20 inside strings, so newline and carriage
return are always escaped -- but U+2028/U+2029 are *not* control characters,
and `json.dumps(..., ensure_ascii=False)` emits them raw. TACO problem
statements contain them, so `read_text().splitlines()` splits a record in half
and the parse fails (or, worse, silently yields a truncated record).

Records are written one per newline, so splitting on newline -- and only
newline -- is both correct and lossless.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if line:
                yield json.loads(line)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> int:
    count = 0
    with open(path, "w", encoding="utf-8", newline="") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


__all__ = ["iter_jsonl", "read_jsonl", "write_jsonl"]
