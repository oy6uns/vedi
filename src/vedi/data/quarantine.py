"""Frozen timeout-boundary quarantine list (timeout-boundary filtering).

Why a frozen list rather than a live threshold
----------------------------------------------
Rejecting a problem when its reference solution's slowest test exceeds
`timeout_margin * per_test_timeout` sounds deterministic and is not: it only
moves the boundary. A problem measured at 4.9 s on a quiet node measures 5.2 s
on a loaded one, and the manifest's verdict for it flips with cluster load --
exactly the failure that made `taco/train/00/002204` appear in one manifest and
not another.

So the margin is an **audit criterion**, not a filter. It is applied once, by
`scripts/03_audit_timeout_boundary.py`, to *discover* the fragile problems; the
resulting task ids are frozen into a versioned quarantine file, and manifest
construction excludes that list **by id**, executing nothing. Regeneration is
then deterministic because it depends on a file, not on a stopwatch.

Each entry carries the `content_hash` the measurement was taken against. If the
pinned dataset revision ever changes, a stale entry is detected rather than
silently applied to a different problem.

Scope: this is data-quality filtering based **only on reference-execution
stability**. The threshold is never tuned against student or model performance.
"""

from __future__ import annotations

import getpass
import hashlib
import json
import platform
import socket
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

QUARANTINE_VERSION = 1


@dataclass
class QuarantineEntry:
    """One problem excluded for reference-execution instability."""

    task_id: str
    content_hash: str
    max_test_wall_seconds: float
    n_tests_checked: int
    n_repeats: int
    difficulty: str = ""
    source: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Quarantine:
    """The frozen list plus the criterion and environment that produced it."""

    version: int
    created_utc: str
    taco_revision: str
    criterion: dict[str, Any]
    audit_environment: dict[str, Any]
    entries: list[QuarantineEntry] = field(default_factory=list)

    @property
    def task_ids(self) -> frozenset[str]:
        return frozenset(e.task_id for e in self.entries)

    def by_task(self) -> dict[str, QuarantineEntry]:
        return {e.task_id: e for e in self.entries}

    # ---- serialization -------------------------------------------------

    def canonical_bytes(self) -> bytes:
        """Stable serialization used for hashing and for writing.

        Entries are sorted by task id so the file -- and therefore its hash --
        does not depend on the order the audit's workers finished in.
        """
        payload = {
            "version": self.version,
            "created_utc": self.created_utc,
            "taco_revision": self.taco_revision,
            "criterion": self.criterion,
            "audit_environment": self.audit_environment,
            "entries": [
                e.to_json() for e in sorted(self.entries, key=lambda x: x.task_id)
            ],
        }
        return json.dumps(payload, indent=2, sort_keys=True).encode("utf-8")

    def content_hash(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def write(self, path: str | Path) -> str:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.canonical_bytes())
        return self.content_hash()

    @classmethod
    def load(cls, path: str | Path) -> "Quarantine":
        payload = json.loads(Path(path).read_text())
        if payload.get("version") != QUARANTINE_VERSION:
            raise ValueError(
                f"quarantine file version {payload.get('version')} != expected "
                f"{QUARANTINE_VERSION}; refusing to apply a list written by a "
                "different criterion."
            )
        return cls(
            version=payload["version"],
            created_utc=payload["created_utc"],
            taco_revision=payload["taco_revision"],
            criterion=payload["criterion"],
            audit_environment=payload["audit_environment"],
            entries=[QuarantineEntry(**e) for e in payload["entries"]],
        )

    @classmethod
    def empty(cls, *, taco_revision: str, criterion: dict[str, Any]) -> "Quarantine":
        return cls(
            version=QUARANTINE_VERSION,
            created_utc="1970-01-01T00:00:00Z",
            taco_revision=taco_revision,
            criterion=criterion,
            audit_environment={},
            entries=[],
        )


def audit_environment() -> dict[str, Any]:
    """What the measurement was taken on -- recorded, never used as a filter."""
    return {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_count": __import__("os").cpu_count(),
        "user": getpass.getuser(),
    }


def verify_against_corpus(
    quarantine: Quarantine, content_hashes: dict[str, str]
) -> list[str]:
    """Return the ids whose recorded content hash no longer matches the corpus.

    A non-empty result means the quarantine was measured against a different
    dataset revision than the one being filtered, so applying it by id would
    exclude the wrong problems.
    """
    stale = []
    for entry in quarantine.entries:
        actual = content_hashes.get(entry.task_id)
        if actual is not None and actual != entry.content_hash:
            stale.append(entry.task_id)
    return stale


__all__ = [
    "QUARANTINE_VERSION",
    "Quarantine",
    "QuarantineEntry",
    "audit_environment",
    "verify_against_corpus",
]
