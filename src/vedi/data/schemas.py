"""The on-policy repair record and its privileged-field boundary.

One `StateRecord` per student-visited state. It deliberately holds *both* the
student-visible fields and the privileged training-only fields `xi`, because the
two must be stored together for provenance -- but they are separated by
construction, not by convention:

- `STUDENT_FIELDS` is the allowlist the collator may read.
- `PRIVILEGED_FIELDS` is everything derived from execution or from the teacher.
- `student_view()` returns only the former, and `assert_no_privileged_fields`
  fails loudly on anything else.

This separation is enforced at the interface level. An
allowlist rather than a denylist is the point: a field added later is
student-invisible until someone explicitly says otherwise, so the failure mode
is a crash, not a silent leak.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

#: Fields the student's forward pass may condition on. Nothing else.
STUDENT_FIELDS = frozenset(
    {
        "state_id",
        "round",
        "task_id",
        "prompt",
        "student_draft",
        "student_checkpoint",
        "student_action_history",
    }
)

#: Fields derived from execution feedback or from the teacher. Training-only.
PRIVILEGED_FIELDS = frozenset(
    {
        "execution_summary",
        "teacher_model",
        "teacher_candidates",
        "teacher_request_hash",
        "accepted_repair",
        "edit_alignment",
        "tests_passed",
        "skip_reason",
    }
)


class PrivilegedFieldLeak(AssertionError):
    """A privileged field reached a student-facing structure."""


@dataclass
class StateRecord:
    """One on-policy state, its execution feedback, and its teacher repair."""

    state_id: str
    round: int
    task_id: str
    prompt: str
    student_draft: str
    student_checkpoint: str
    student_action_history: list[dict[str, Any]] = field(default_factory=list)
    # ---- privileged: training-only, never a student input ----
    execution_summary: dict[str, Any] = field(default_factory=dict)
    teacher_model: str | None = None
    teacher_candidates: list[dict[str, Any]] = field(default_factory=list)
    teacher_request_hash: str | None = None
    accepted_repair: str | None = None
    edit_alignment: dict[str, Any] = field(default_factory=dict)
    tests_passed: bool = False
    skip_reason: str = "none"
    # ---- provenance ----
    provenance: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def compute_state_id(task_id: str, draft: str, round_index: int) -> str:
        """Content hash used to dedupe states within a round."""
        payload = json.dumps(
            {"task_id": task_id, "draft": draft, "round": round_index},
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def has_target(self) -> bool:
        return self.accepted_repair is not None

    def student_view(self) -> dict[str, Any]:
        """Exactly the student-visible fields -- the only input to the collator."""
        payload = asdict(self)
        return {k: v for k, v in payload.items() if k in STUDENT_FIELDS}

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, payload: dict[str, Any]) -> "StateRecord":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in payload.items() if k in known})


def assert_no_privileged_fields(payload: Any, *, where: str) -> None:
    """Raise if any privileged key appears anywhere in a student structure.

    Recurses, because a leak is most likely to arrive nested inside a metadata
    dict that someone attached "just for debugging".
    """
    if isinstance(payload, dict):
        leaked = PRIVILEGED_FIELDS.intersection(payload.keys())
        if leaked:
            raise PrivilegedFieldLeak(
                f"{where}: privileged field(s) {sorted(leaked)} reached a "
                "student-facing structure. Training-only evidence must never "
                "be part of student input."
            )
        for value in payload.values():
            assert_no_privileged_fields(value, where=where)
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            assert_no_privileged_fields(value, where=where)


__all__ = [
    "PRIVILEGED_FIELDS",
    "PrivilegedFieldLeak",
    "STUDENT_FIELDS",
    "StateRecord",
    "assert_no_privileged_fields",
]
