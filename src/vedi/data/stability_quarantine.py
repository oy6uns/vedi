"""Frozen reference-verdict-stability quarantine (separate from the timeout list).

A *different* failure mode from `quarantine.py`. That list holds problems whose
reference solution sits on the execution **timeout** boundary. This one holds
problems whose reference verdict is unstable for reasons that have nothing to do
with wall-clock:

- **nondeterministic reference output** -- the reference solution itself is
  randomized (searching for one of several valid answers with an unseeded
  `random`), so under an exact-match judge it passes or fails by luck.
- **memory-boundary instability** -- the solution sits on the `RLIMIT_AS`
  boundary, so it raises `MemoryError` or not depending on allocator state and
  machine pressure.

Kept separate from the timeout list because the criterion, the evidence, and the
remedy are all different, and conflating them would make the provenance
unreadable: a reader could not tell whether a task was excluded for being slow
or for being random. Manifest construction applies **both** lists, by id, before
executing anything.

Deliberately **not** fixed by seeding the sandbox's RNG. Injecting
`random.seed(0)` would make these particular programs deterministic, but it
changes the execution environment for *every* program in the corpus, is silently
defeated by any program that re-seeds, and would mask -- rather than record --
the fact that the problem admits multiple valid answers under an exact-match
judge.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

STABILITY_QUARANTINE_VERSION = 1


class InstabilityKind:
    NONDETERMINISTIC_OUTPUT = "nondeterministic_reference_output"
    MEMORY_BOUNDARY = "memory_boundary_instability"


@dataclass
class StabilityEntry:
    """One problem excluded for an unstable reference verdict.

    `observed_outcomes` records what was actually seen, and `evidence` says how
    it was seen -- a repeat distribution, a set of diverging manifest runs, or
    both. Nothing here is inferred: an entry states the measurements that
    justify it.
    """

    task_id: str
    content_hash: str
    kind: str
    observed_outcomes: list[str]
    evidence: dict[str, Any]
    difficulty: str = ""
    source: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class StabilityQuarantine:
    version: int
    created_utc: str
    taco_revision: str
    criterion: dict[str, Any]
    audit_environment: dict[str, Any]
    entries: list[StabilityEntry] = field(default_factory=list)

    @property
    def task_ids(self) -> frozenset[str]:
        return frozenset(e.task_id for e in self.entries)

    def by_task(self) -> dict[str, StabilityEntry]:
        return {e.task_id: e for e in self.entries}

    def canonical_bytes(self) -> bytes:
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
    def load(cls, path: str | Path) -> "StabilityQuarantine":
        payload = json.loads(Path(path).read_text())
        if payload.get("version") != STABILITY_QUARANTINE_VERSION:
            raise ValueError(
                f"stability quarantine version {payload.get('version')} != "
                f"expected {STABILITY_QUARANTINE_VERSION}; refusing to apply a "
                "list written under a different criterion."
            )
        return cls(
            version=payload["version"],
            created_utc=payload["created_utc"],
            taco_revision=payload["taco_revision"],
            criterion=payload["criterion"],
            audit_environment=payload["audit_environment"],
            entries=[StabilityEntry(**e) for e in payload["entries"]],
        )


__all__ = [
    "STABILITY_QUARANTINE_VERSION",
    "InstabilityKind",
    "StabilityEntry",
    "StabilityQuarantine",
]
