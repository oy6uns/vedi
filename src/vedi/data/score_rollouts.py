"""Score student drafts against the frozen TACO test suites (Section 3.2).

This is the step that turns student rollouts into VEDI training states. A draft
that *passes* is not a training state at all -- there is nothing to repair. A
draft that *fails* becomes a state `s` whose minimal passing repair the teacher
is asked to produce. So the only thing this module has to get right is the
pass/fail boundary, and the only way to get it wrong that actually matters is
to record a failure that the student did not cause.

Three properties, in the order they were designed for:

1. **Infrastructure is never laundered into a student failure.** A sandbox that
   could not spawn, could not write its script, or died on a wall-clock deadline
   it would not have hit on an idle node is not evidence about the policy. Those
   drafts get `infrastructure_error` and are excluded from the repair set rather
   than handed to the teacher as things to fix.

2. **Fail closed on disagreement.** When a first run says one thing and an
   isolated retry says another, the honest verdict is "unknown", not whichever
   run is convenient. Those drafts are marked and the campaign refuses to freeze
   the repair set until they are looked at.

3. **The raw record is immutable and append-only.** Every draft produces exactly
   one verdict line, keyed by content, written once. Resume skips by key. No
   record is ever rewritten, so a resumed run and a single-shot run produce the
   same file.

Measured timings live in the raw record (they are the evidence for a timeout)
but are excluded from the canonical projection whose hash is used for
reproducibility checks, since wall-clock timings vary with node load.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

from .sandbox import (
    EvalReport,
    JudgeKind,
    Limits,
    Outcome,
    TestCase,
    evaluate_program,
    node_local_root,
)

#: Bumped when a change could alter a verdict. Part of the canonical hash, so a
#: scoring-logic change can never masquerade as the same artifact.
SCORER_VERSION = "round0-scorer-v1"


class ScoreLabel(str, Enum):
    """Disjoint scoring categories for student rollouts.

    `INFRASTRUCTURE_ERROR` is deliberately not a failure mode of the student.
    It is the absence of a verdict.
    """

    PASS = "pass"
    WRONG_ANSWER = "wrong_answer"
    SYNTAX_ERROR = "syntax_error"
    RUNTIME_ERROR = "runtime_error"
    MEMORY_ERROR = "memory_error"
    TIMEOUT = "timeout"
    INFRASTRUCTURE_ERROR = "infrastructure_error"

    @property
    def is_pass(self) -> bool:
        return self is ScoreLabel.PASS

    @property
    def is_student_failure(self) -> bool:
        """True for a verdict the student is actually responsible for."""
        return self not in (ScoreLabel.PASS, ScoreLabel.INFRASTRUCTURE_ERROR)


#: `Outcome` -> `ScoreLabel`. Total, so a new `Outcome` member fails loudly
#: rather than defaulting to a student failure.
_OUTCOME_TO_LABEL = {
    Outcome.PASS: ScoreLabel.PASS,
    Outcome.WRONG_ANSWER: ScoreLabel.WRONG_ANSWER,
    Outcome.SYNTAX_ERROR: ScoreLabel.SYNTAX_ERROR,
    Outcome.RUNTIME_ERROR: ScoreLabel.RUNTIME_ERROR,
    Outcome.MEMORY_ERROR: ScoreLabel.MEMORY_ERROR,
    Outcome.TIMEOUT: ScoreLabel.TIMEOUT,
    Outcome.HARNESS_ERROR: ScoreLabel.INFRASTRUCTURE_ERROR,
}


def label_for(outcome: Outcome) -> ScoreLabel:
    try:
        return _OUTCOME_TO_LABEL[outcome]
    except KeyError:  # pragma: no cover - guards a future enum member
        raise AssertionError(
            f"{outcome!r} has no ScoreLabel mapping; refusing to guess, because "
            "the default would be to blame the student for it."
        ) from None


class Resolution(str, Enum):
    """How the verdict was reached. Audit trail, not a scoring input."""

    #: First run was conclusive; no retry needed.
    DIRECT = "direct"
    #: First run was a timeout and the isolated retry timed out too.
    RETRY_CONFIRMED_TIMEOUT = "retry_confirmed_timeout"
    #: First run and retry both hit infrastructure failure.
    RETRY_CONFIRMED_INFRA = "retry_confirmed_infra"
    #: Retry agreed on pass/fail polarity; its (finer) label was taken.
    RETRY_REPLACED = "retry_replaced"
    #: First run and retry disagree. Fail closed: no verdict is recorded.
    RETRY_DISAGREEMENT = "retry_disagreement"


# --------------------------------------------------------------------------
# identity
# --------------------------------------------------------------------------


def draft_sha256(draft_text: str) -> str:
    return hashlib.sha256(draft_text.encode("utf-8")).hexdigest()


def result_key(
    corpus_digest: str,
    task_id: str,
    draft_index: int,
    seed: int,
    draft_hash: str,
) -> str:
    """Content-addressed identity of one scoring result.

    All five components are in the key, so a verdict cannot be silently reused
    across a corpus refreeze, a re-generation with different seeds, or an edited
    draft. Resume matches on this and nothing else.

    The payload is JSON rather than a delimiter join: `"a" + "|" + "b|c"` and
    `"a|b" + "|" + "c"` are the same string, so a separator join would let two
    different identities collide. Task ids happen not to contain the separator
    today, but a key whose uniqueness rests on that is a key that breaks the
    first time an id format changes.
    """
    payload = json.dumps(
        {
            "corpus_digest": corpus_digest,
            "task_id": task_id,
            "draft_index": int(draft_index),
            "seed": int(seed),
            "draft_sha256": draft_hash,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass
class DraftVerdict:
    """One immutable raw verdict. Written once, never updated."""

    result_key: str
    corpus_digest: str
    task_id: str
    draft_index: int
    seed: int
    draft_sha256: str
    label: str
    resolution: str
    #: True only when a first run and its isolated retry disagreed. Such a
    #: draft has no verdict and is never eligible for teacher repair.
    retry_disagreement: bool
    #: Label the retry produced, when there was one. Evidence, not a verdict.
    retry_label: str | None
    #: `compile()` succeeds on the raw draft. Static, no execution involved.
    syntax_valid: bool
    judge_kind: str
    n_tests: int
    n_passed: int
    first_failure: int | None
    n_response_tokens: int
    #: Measured. Excluded from the canonical projection.
    total_wall_seconds: float
    max_test_wall_seconds: float
    scorer_version: str = SCORER_VERSION
    code_commit: str = ""

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def eligible_for_repair(self) -> bool:
        """A failing draft with a trustworthy verdict: a valid VEDI state."""
        return (
            not self.retry_disagreement
            and ScoreLabel(self.label).is_student_failure
        )


#: Decision fields of a verdict: everything a downstream stage consumes, and
#: nothing that varies with node load. Hashing this is the reproducibility
#: check; hashing the raw record is not.
CANONICAL_VERDICT_FIELDS = (
    "result_key",
    "corpus_digest",
    "task_id",
    "draft_index",
    "seed",
    "draft_sha256",
    "label",
    "retry_disagreement",
    "syntax_valid",
    "judge_kind",
    "n_tests",
    "n_passed",
    "first_failure",
    "n_response_tokens",
    "scorer_version",
)

#: Measured fields, kept in the raw record as evidence and left out of the hash.
MEASURED_VERDICT_FIELDS = frozenset(
    {"total_wall_seconds", "max_test_wall_seconds"}
)


def project_verdict(record: dict[str, Any]) -> dict[str, Any]:
    return {k: record[k] for k in CANONICAL_VERDICT_FIELDS if k in record}


# --------------------------------------------------------------------------
# scoring one draft
# --------------------------------------------------------------------------


def _has_timeout(report: EvalReport) -> bool:
    return report.outcome is Outcome.TIMEOUT or Outcome.TIMEOUT in report.per_test


def _is_infra(report: EvalReport) -> bool:
    return report.outcome is Outcome.HARNESS_ERROR


def _resolve(
    first: EvalReport, retry: EvalReport
) -> tuple[ScoreLabel, Resolution, bool]:
    """Combine a first run with its isolated retry. Returns (label, how, bad).

    The asymmetry here is deliberate. Moving *towards* pass is safe -- taking a
    pass over an infrastructure error cannot fabricate a training state. Moving
    towards failure is not: that is exactly how an infrastructure problem turns
    into something the teacher is asked to repair. So a retry is allowed to
    rescue a draft and is never allowed to condemn one.
    """
    if _is_infra(first):
        if _is_infra(retry):
            # Consistently broken. No verdict, but nothing ambiguous either.
            return (
                ScoreLabel.INFRASTRUCTURE_ERROR,
                Resolution.RETRY_CONFIRMED_INFRA,
                False,
            )
        if retry.passed:
            return ScoreLabel.PASS, Resolution.RETRY_REPLACED, False
        # A clean-looking failure after an infrastructure error is precisely
        # the laundering case: recording it would blame the student for a
        # sandbox problem.
        return (
            ScoreLabel.INFRASTRUCTURE_ERROR,
            Resolution.RETRY_DISAGREEMENT,
            True,
        )

    # First run timed out.
    if _is_infra(retry):
        return (
            ScoreLabel.INFRASTRUCTURE_ERROR,
            Resolution.RETRY_DISAGREEMENT,
            True,
        )
    if _has_timeout(retry):
        # Slow on an idle node too: the timeout is a property of the draft.
        return ScoreLabel.TIMEOUT, Resolution.RETRY_CONFIRMED_TIMEOUT, False
    if retry.passed == first.passed:
        # Both fail; the retry saw a more specific reason than "killed".
        return label_for(retry.outcome), Resolution.RETRY_REPLACED, False
    # The retry passes what the first run killed. One of the two is wrong and
    # there is no principled way to pick, so neither is recorded.
    return ScoreLabel.INFRASTRUCTURE_ERROR, Resolution.RETRY_DISAGREEMENT, True


def score_draft(
    *,
    draft: dict[str, Any],
    problem: dict[str, Any],
    limits: Limits | None = None,
    run_root: str | os.PathLike[str] | None = None,
    code_commit: str = "",
) -> tuple[DraftVerdict, dict[str, Any] | None]:
    """Score one draft. Returns `(verdict, failure_context_or_None)`.

    The failure context carries the first failing test's input, expected and
    actual output, and traceback. That is privileged teacher-only information
    and is returned separately so it lands in its own file and can
    never be joined into a student-visible view by accident.
    """
    from .taco import build_runnable, runnable_tests  # local: avoids a cycle

    draft_text = draft["draft_text"]
    draft_hash = draft_sha256(draft_text)
    judge = JudgeKind(problem.get("judge_kind") or "exact")

    try:
        compile(draft_text, "<draft>", "exec")
        syntax_valid = True
    except (SyntaxError, ValueError):
        syntax_valid = False

    problem_view = _problem_adapter(problem)
    tests = runnable_tests(problem_view)
    code = build_runnable(problem_view, draft_text)

    limits = limits or Limits()
    root = str(run_root or node_local_root())
    Path(root).mkdir(parents=True, exist_ok=True)

    lane = tempfile.mkdtemp(prefix="vedi_score_", dir=root)
    try:
        first = evaluate_program(
            code, tests, limits=limits, run_root=lane, judge=judge
        )
    finally:
        shutil.rmtree(lane, ignore_errors=True)

    retry: EvalReport | None = None
    if _is_infra(first) or _has_timeout(first):
        # A *fresh* directory, not the one that just misbehaved.
        isolated = tempfile.mkdtemp(prefix="vedi_score_retry_", dir=root)
        try:
            retry = evaluate_program(
                code, tests, limits=limits, run_root=isolated, judge=judge
            )
        finally:
            shutil.rmtree(isolated, ignore_errors=True)
        label, resolution, disagreement = _resolve(first, retry)
    else:
        label, resolution, disagreement = (
            label_for(first.outcome),
            Resolution.DIRECT,
            False,
        )

    # Counts come from whichever run supplied the verdict.
    authoritative = retry if resolution is Resolution.RETRY_REPLACED else first

    verdict = DraftVerdict(
        result_key=result_key(
            draft["corpus_digest"],
            draft["task_id"],
            int(draft["draft_index"]),
            int(draft["seed"]),
            draft_hash,
        ),
        corpus_digest=draft["corpus_digest"],
        task_id=draft["task_id"],
        draft_index=int(draft["draft_index"]),
        seed=int(draft["seed"]),
        draft_sha256=draft_hash,
        label=label.value,
        resolution=resolution.value,
        retry_disagreement=disagreement,
        retry_label=label_for(retry.outcome).value if retry is not None else None,
        syntax_valid=syntax_valid,
        judge_kind=judge.value,
        n_tests=authoritative.n_tests,
        n_passed=authoritative.n_passed,
        first_failure=authoritative.first_failure,
        n_response_tokens=int(draft.get("n_response_tokens") or 0),
        total_wall_seconds=round(
            first.total_wall_seconds
            + (retry.total_wall_seconds if retry is not None else 0.0),
            3,
        ),
        max_test_wall_seconds=round(
            max(
                first.max_test_wall_seconds,
                retry.max_test_wall_seconds if retry is not None else 0.0,
            ),
            3,
        ),
        code_commit=code_commit,
    )

    failure_context = None
    if verdict.eligible_for_repair:
        failure_context = {
            "result_key": verdict.result_key,
            "task_id": verdict.task_id,
            "draft_index": verdict.draft_index,
            "label": verdict.label,
            "first_failure": authoritative.first_failure,
            "failure_stdin": authoritative.failure_stdin,
            "failure_expected": authoritative.failure_expected,
            "failure_actual": authoritative.failure_actual,
            "failure_traceback": authoritative.failure_traceback,
        }
    return verdict, failure_context


class _ProblemAdapter:
    """The subset of `TacoProblem` that `build_runnable`/`runnable_tests` use.

    The frozen corpus is already flattened JSONL; rebuilding a full
    `TacoProblem` would mean re-deriving `content_hash` and re-validating
    references, which is exactly the work the freeze exists to avoid.
    """

    __slots__ = ("task_id", "fn_name", "tests")

    def __init__(self, task_id: str, fn_name: str | None, tests: list[TestCase]):
        self.task_id = task_id
        self.fn_name = fn_name
        self.tests = tests

    @property
    def is_call_based(self) -> bool:
        return self.fn_name is not None


def _problem_adapter(problem: dict[str, Any]) -> _ProblemAdapter:
    tests = [
        TestCase(stdin=t["stdin"], expected_stdout=t["expected_stdout"])
        for t in problem["tests"]
    ]
    return _ProblemAdapter(problem["task_id"], problem.get("fn_name"), tests)


# --------------------------------------------------------------------------
# append-only sink with deterministic resume
# --------------------------------------------------------------------------


def repair_torn_tail(path: str | Path) -> int:
    """Truncate a trailing partial line, returning the bytes removed.

    A hard kill mid-`write` leaves a line with no newline. Left in place it
    would corrupt every later read; rewriting the file would violate
    append-only. Truncating exactly the unterminated tail does neither: no
    completed record is touched, and the draft it belonged to is simply
    rescored on resume.
    """
    path = Path(path)
    if not path.is_file() or path.stat().st_size == 0:
        return 0
    with open(path, "rb") as handle:
        handle.seek(-1, os.SEEK_END)
        if handle.read(1) == b"\n":
            return 0
        size = path.stat().st_size
        handle.seek(0)
        data = handle.read()
    cut = data.rfind(b"\n") + 1  # 0 when there is no complete line at all
    with open(path, "r+b") as handle:
        handle.truncate(cut)
    return size - cut


def completed_keys(path: str | Path) -> set[str]:
    """`result_key`s a partially written verdict file already holds."""
    path = Path(path)
    keys: set[str] = set()
    if not path.is_file():
        return keys
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            keys.add(json.loads(line)["result_key"])
    return keys


# --------------------------------------------------------------------------
# aggregation
# --------------------------------------------------------------------------


@dataclass
class ScoreSummary:
    """Aggregate counts. Derived only from verdict records."""

    n_drafts: int = 0
    n_pass: int = 0
    n_fail: int = 0
    n_infrastructure_error: int = 0
    n_retry_disagreement: int = 0
    n_syntax_valid: int = 0
    n_eligible_for_repair: int = 0
    label_counts: dict[str, int] = field(default_factory=dict)
    resolution_counts: dict[str, int] = field(default_factory=dict)
    #: task_id -> number of *passing* drafts, bucketed 0/1/2.
    tasks_by_passing_drafts: dict[str, int] = field(default_factory=dict)
    n_tasks: int = 0

    def as_json(self) -> dict[str, Any]:
        out = asdict(self)
        out["syntax_valid_rate"] = (
            round(self.n_syntax_valid / self.n_drafts, 6) if self.n_drafts else None
        )
        out["pass_rate"] = (
            round(self.n_pass / (self.n_pass + self.n_fail), 6)
            if (self.n_pass + self.n_fail)
            else None
        )
        return out


def summarize(records: Iterable[dict[str, Any]]) -> ScoreSummary:
    """Counts, failure-type distribution, and the 0/1/2-passing task buckets.

    `pass_rate` excludes infrastructure errors from the denominator: a draft
    with no verdict is not a draft the student failed.
    """
    summary = ScoreSummary()
    passing_per_task: dict[str, int] = {}
    scored_per_task: dict[str, int] = {}

    for record in records:
        summary.n_drafts += 1
        label = record["label"]
        summary.label_counts[label] = summary.label_counts.get(label, 0) + 1
        resolution = record.get("resolution", "unknown")
        summary.resolution_counts[resolution] = (
            summary.resolution_counts.get(resolution, 0) + 1
        )
        if record.get("syntax_valid"):
            summary.n_syntax_valid += 1
        if record.get("retry_disagreement"):
            summary.n_retry_disagreement += 1

        task = record["task_id"]
        scored_per_task[task] = scored_per_task.get(task, 0) + 1
        passing_per_task.setdefault(task, 0)

        enum_label = ScoreLabel(label)
        if enum_label is ScoreLabel.INFRASTRUCTURE_ERROR:
            summary.n_infrastructure_error += 1
        elif enum_label.is_pass:
            summary.n_pass += 1
            passing_per_task[task] += 1
        else:
            summary.n_fail += 1
            if not record.get("retry_disagreement"):
                summary.n_eligible_for_repair += 1

    summary.n_tasks = len(scored_per_task)
    buckets: dict[str, int] = {"0": 0, "1": 0, "2": 0}
    for count in passing_per_task.values():
        buckets[str(count)] = buckets.get(str(count), 0) + 1
    summary.tasks_by_passing_drafts = buckets
    return summary


def check_two_per_task(
    records: Sequence[dict[str, Any]], eligible_tasks: Iterable[str]
) -> dict[str, Any]:
    """Verify exactly two scored drafts, indices {0,1}, for every eligible task.

    "Eligible" means the task actually received drafts in generation. A prompt
    that filled the whole 768-token budget produced none and is reported
    separately rather than counted as a scoring gap.
    """
    per_task: dict[str, list[int]] = {}
    duplicate_keys: list[str] = []
    seen: set[str] = set()
    for record in records:
        key = record["result_key"]
        if key in seen:
            duplicate_keys.append(key)
        seen.add(key)
        per_task.setdefault(record["task_id"], []).append(int(record["draft_index"]))

    eligible = set(eligible_tasks)
    wrong_count = {
        task: sorted(indices)
        for task, indices in per_task.items()
        if sorted(indices) != [0, 1]
    }
    return {
        "n_tasks_scored": len(per_task),
        "n_tasks_eligible": len(eligible),
        "missing_tasks": sorted(eligible - set(per_task))[:50],
        "n_missing_tasks": len(eligible - set(per_task)),
        "unexpected_tasks": sorted(set(per_task) - eligible)[:50],
        "n_unexpected_tasks": len(set(per_task) - eligible),
        "tasks_not_exactly_two": dict(list(wrong_count.items())[:50]),
        "n_tasks_not_exactly_two": len(wrong_count),
        "n_duplicate_result_keys": len(duplicate_keys),
        "duplicate_result_keys": duplicate_keys[:50],
        "ok": (
            not wrong_count
            and not duplicate_keys
            and not (eligible - set(per_task))
            and not (set(per_task) - eligible)
        ),
    }


__all__ = [
    "CANONICAL_VERDICT_FIELDS",
    "MEASURED_VERDICT_FIELDS",
    "SCORER_VERSION",
    "DraftVerdict",
    "Resolution",
    "ScoreLabel",
    "ScoreSummary",
    "check_two_per_task",
    "completed_keys",
    "draft_sha256",
    "label_for",
    "project_verdict",
    "repair_torn_tail",
    "result_key",
    "score_draft",
    "summarize",
]
