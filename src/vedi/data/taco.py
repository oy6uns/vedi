"""TACO official train ingestion and filtering (Section 4.1).

TACO problems come in two execution shapes, and both are supported:

- **stdin**: `input_output["inputs"][i]` is a raw stdin string and
  `outputs[i]` the expected stdout. The solution reads via `input()`.
- **call-based**: `input_output["fn_name"]` names an entry point,
  `inputs[i]` is the argument list and `outputs[i]` wraps the return value.
  `starter_code` carries the signature.

Call-based problems are executed by wrapping the candidate in a harness that
calls `fn_name` and compares the repr of the return value, so the *student*
never sees the harness -- it only ever writes the function body, exactly as the
prompt asks. That keeps the student's task identical across both shapes.

Special judges: TACO has no explicit SPJ flag. Rather than guess, the filter is
empirical -- a problem is retained only if at least one of its reference
solutions passes **all** of its tests in our own sandbox. A problem with several
valid outputs fails that check and is excluded with reason
`no_passing_reference`, making
the SPJ question moot instead of heuristic.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Any, Iterator, Sequence

from .sandbox import (
    EvalReport,
    JudgeKind,
    Limits,
    Outcome,
    TestCase,
    evaluate_program,
    node_local_root,
)


class ManifestBuildError(RuntimeError):
    """An infrastructure failure that must not be recorded as a data verdict.

    Raised when a wall-clock timeout during reference-corpus construction does
    not reproduce in an isolated retry. The two runs disagree about whether the
    reference solution passes, so neither answer can be trusted -- and silently
    picking one is exactly how an infrastructure failure becomes a permanent
    `no_passing_reference` in the corpus. The build fails instead.
    """

TACO_REVISION = "d593ed0a2becbbc952230bb89be09189bf1056dc"

DIFFICULTIES = (
    "EASY",
    "MEDIUM",
    "MEDIUM_HARD",
    "HARD",
    "VERY_HARD",
    "UNKNOWN_DIFFICULTY",
)


@dataclass
class TacoProblem:
    """One TACO problem, normalized."""

    task_id: str
    question: str
    starter_code: str
    difficulty: str
    source: str
    fn_name: str | None
    tests: list[TestCase]
    solutions: list[str]
    url: str | None = None
    #: sha256 over the fields that define the problem, for the manifest.
    content_hash: str = ""
    #: Assigned by `validate_problem` and frozen in the manifest; the same
    #: judge is then used for teacher acceptance and for student pass/fail.
    judge_kind: JudgeKind = JudgeKind.EXACT
    #: Set when the raw row could not be normalized into runnable tests. Such a
    #: row still becomes a `TacoProblem` so it reaches the manifest with a
    #: reason -- returning None here would drop it silently.
    parse_error: str | None = None

    @property
    def is_call_based(self) -> bool:
        return self.fn_name is not None

    def hash_fields(self) -> str:
        payload = json.dumps(
            {
                "question": self.question,
                "starter_code": self.starter_code,
                "fn_name": self.fn_name,
                "tests": [[t.stdin, t.expected_stdout] for t in self.tests],
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# raw row -> TacoProblem
# --------------------------------------------------------------------------


# CPython 3.10.7+ caps int<->str conversion at 4300 digits as DoS protection.
# TACO carries big-integer test data (9000+ digits observed), so parsing a row
# raises ValueError under the default. The data is a pinned dataset revision,
# not attacker-controlled input, so the cap is lifted for parsing.
if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


def _loads(raw: str | None, default):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return default


def _stringify(value: Any) -> str:
    """Render a TACO stdin/stdout field as text.

    Some rows store stdin as a list of lines rather than one string.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return "".join(v if v.endswith("\n") else v + "\n" for v in value)
    return json.dumps(value)


def parse_row(row: dict[str, Any], index: int, shard: int) -> TacoProblem:
    """Normalize one parquet row.

    Always returns a problem. A row whose `input_output` is missing, unparseable,
    or has mismatched input/output counts gets `parse_error` set and no tests, so
    the filter rejects it *with a recorded reason* instead of it vanishing from
    the manifest (no silent sample drops).
    """
    io = _loads(row.get("input_output"), {})
    inputs = io.get("inputs") or []
    outputs = io.get("outputs") or []

    parse_error: str | None = None
    if not inputs:
        parse_error = "no_test_inputs"
        outputs = []
    elif len(inputs) != len(outputs):
        parse_error = f"io_length_mismatch({len(inputs)}!={len(outputs)})"
        inputs, outputs = [], []

    fn_name = io.get("fn_name") or None
    if fn_name is not None:
        # Call-based: keep the raw JSON so the harness can rebuild the args.
        tests = [
            TestCase(
                stdin=json.dumps(arg, ensure_ascii=False),
                expected_stdout=json.dumps(out, ensure_ascii=False),
            )
            for arg, out in zip(inputs, outputs)
        ]
    else:
        tests = [
            TestCase(stdin=_stringify(i), expected_stdout=_stringify(o))
            for i, o in zip(inputs, outputs)
        ]

    solutions = _loads(row.get("solutions"), [])
    if not isinstance(solutions, list):
        solutions = []

    problem = TacoProblem(
        task_id=f"taco/train/{shard:02d}/{index:06d}",
        question=row.get("question") or "",
        starter_code=row.get("starter_code") or "",
        difficulty=row.get("difficulty") or "UNKNOWN_DIFFICULTY",
        source=row.get("source") or "unknown",
        fn_name=fn_name,
        tests=tests,
        solutions=[s for s in solutions if isinstance(s, str) and s.strip()],
        url=row.get("url"),
        parse_error=parse_error,
    )
    problem.content_hash = problem.hash_fields()
    return problem


# --------------------------------------------------------------------------
# execution harnesses
# --------------------------------------------------------------------------

_CALL_HARNESS = '''

# --- VEDI evaluation harness (never shown to the student) ---
if __name__ == "__main__":
    import json as _json, sys as _sys
    _args = _json.loads(_sys.stdin.read())
    if not isinstance(_args, list):
        _args = [_args]
    _fn = globals().get({fn_name!r})
    if _fn is None:
        for _v in list(globals().values()):
            if isinstance(_v, type):
                _cand = getattr(_v, {fn_name!r}, None)
                if callable(_cand):
                    _fn = lambda *a, _c=_cand, _k=_v: _c(_k(), *a)
                    break
    if _fn is None:
        raise NameError("entry point {fn_name} is not defined")
    _out = _fn(*_args)
    print(_json.dumps(_out, ensure_ascii=False, sort_keys=True))
'''


def build_runnable(problem: TacoProblem, code: str) -> str:
    """Wrap a candidate solution so the sandbox can run it against `tests`.

    stdin problems run as-is. Call-based problems get the harness appended;
    it reads the JSON argument list from stdin and prints the JSON return
    value, so the comparison is a normalized JSON equality rather than a repr
    match (which would be sensitive to tuple-vs-list and float formatting).
    """
    if not problem.is_call_based:
        return code
    return code + _CALL_HARNESS.format(fn_name=problem.fn_name)


def canonicalize_expected(problem: TacoProblem, expected: str) -> str:
    """TACO wraps a call-based return value in a 1-element list; unwrap it."""
    if not problem.is_call_based:
        return expected
    try:
        value = json.loads(expected)
    except json.JSONDecodeError:
        return expected
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def runnable_tests(problem: TacoProblem) -> list[TestCase]:
    if not problem.is_call_based:
        return problem.tests
    return [
        TestCase(
            stdin=t.stdin, expected_stdout=canonicalize_expected(problem, t.expected_stdout)
        )
        for t in problem.tests
    ]


# --------------------------------------------------------------------------
# filtering
# --------------------------------------------------------------------------


#: A stdin field that is really a prose variable assignment, e.g.
#: `s = "846903"` or `n = 5\nk = 3\narr[] = {5,10,30,20,15}`. TACO's
#: geeksforgeeks rows store call-based problems this way but omit `fn_name`,
#: so there is no entry point to call and no real stdin to feed. They are
#: unusable rather than merely hard, and get their own rejection reason so the
#: manifest does not blame them on a failing reference solution.
_PSEUDO_STDIN = re.compile(r"^\s*[A-Za-z_]\w*(\[\])?\s*=\s*\S")


def has_pseudo_stdin(problem: TacoProblem, probe: int = 3) -> bool:
    """True when the problem's "stdin" is a prose variable assignment."""
    sample = problem.tests[:probe]
    if not sample:
        return False
    hits = sum(1 for t in sample if _PSEUDO_STDIN.match(t.stdin or ""))
    return hits == len(sample)


@dataclass
class FilterConfig:
    """Corpus filtering parameters. Every threshold is explicit and recorded."""

    max_tests_for_validation: int = 12
    max_response_tokens: int = 768
    per_test_timeout_seconds: float = 10.0
    memory_bytes: int = 4 << 30
    #: How many reference solutions to try before giving up on a problem.
    max_reference_attempts: int = 5
    min_tests: int = 1
    #: Allow the verified float-tolerance special judge.
    #: Set False to restrict the corpus to exact-match problems only.
    float_tolerance_judge: bool = True
    #: **Audit criterion only.** A problem whose reference solution's slowest
    #: single test exceeds `timeout_margin * per_test_timeout_seconds` has a
    #: verdict that depends on node load rather than on the problem.
    #: Once discovered, such problem ids are frozen into a quarantine file and
    #: excluded by id. Manifest construction never applies this threshold --
    #: doing so would only relocate the boundary, not remove it.
    timeout_margin: float = 0.5
    #: Frozen quarantine: task ids excluded deterministically, without
    #: executing anything, with reason `timeout_boundary`.
    quarantine_ids: frozenset[str] = frozenset()
    #: Measurements behind `quarantine_ids`, recorded in the manifest detail.
    quarantine_detail: dict = field(default_factory=dict)
    #: Second frozen list, kept separate: problems whose reference *verdict* is
    #: unstable for non-timeout reasons (nondeterministic reference output,
    #: memory-boundary). See stability_quarantine.py for why it is not merged
    #: with the timeout list and not fixed by seeding the sandbox RNG.
    stability_ids: frozenset[str] = frozenset()
    stability_detail: dict = field(default_factory=dict)


@dataclass
class FilterOutcome:
    task_id: str
    kept: bool
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)


def _has_timeout(report: EvalReport) -> bool:
    return report.outcome is Outcome.TIMEOUT or Outcome.TIMEOUT in report.per_test


def _resolve_timeout(
    problem: "TacoProblem",
    solution: str,
    tests: Sequence[TestCase],
    limits: Limits,
    judge: JudgeKind,
    original: EvalReport,
) -> EvalReport:
    """Re-run one timed-out candidate in an isolated, node-local lane.

    Three outcomes, and only one of them is silent:

    - the retry also times out  -> the timeout is real, keep the verdict
    - the retry agrees on pass/fail -> keep the retry's verdict
    - the retry *disagrees*      -> raise `ManifestBuildError`

    The third case is the important one. Accepting either answer would bake a
    coin flip into the corpus, and rejecting the problem would convert an
    infrastructure failure into the data verdict `no_passing_reference` -- the
    exact laundering this function exists to prevent.
    """
    isolated_root = tempfile.mkdtemp(prefix="vedi_isolated_", dir=node_local_root())
    try:
        retry = evaluate_program(
            build_runnable(problem, solution),
            tests,
            limits=limits,
            run_root=isolated_root,
            judge=judge,
        )
    finally:
        shutil.rmtree(isolated_root, ignore_errors=True)

    if _has_timeout(retry):
        return retry  # consistently slow: the timeout verdict stands
    if retry.passed == original.passed:
        return retry
    raise ManifestBuildError(
        f"{problem.task_id}: a wall-clock timeout did not reproduce in an "
        f"isolated retry. Original passed={original.passed} "
        f"(outcome={original.outcome.value}); isolated retry "
        f"passed={retry.passed} (outcome={retry.outcome.value}). The two runs "
        "disagree, so this is an infrastructure failure, not a property of the "
        "reference solution. Failing the build rather than recording either "
        "verdict."
    )


def _python3_candidates(
    solutions: Sequence[str], limit: int
) -> list[str]:
    """Reference solutions that at least parse as Python 3, shortest first.

    TACO mixes Python 2 into some rows; those raise SyntaxError on `compile`
    and are skipped here rather than being burned as sandbox attempts. Shortest
    first because short solutions are the fastest to validate and are the most
    likely to be within the response budget.
    """
    ok = []
    for sol in solutions:
        try:
            compile(sol, "<taco>", "exec")
        except (SyntaxError, ValueError):
            continue
        ok.append(sol)
    ok.sort(key=len)
    return ok[:limit]


def validate_problem(
    problem: TacoProblem,
    config: FilterConfig,
    *,
    tokenizer: Any | None = None,
    run_root: str | None = None,
) -> FilterOutcome:
    """Apply the corpus filter to one problem.

    Filter order is cheapest-first, and every rejection carries a distinct
    reason so `artifacts/provenance/` can report exactly why the corpus shrank.
    """
    if problem.parse_error is not None:
        return FilterOutcome(
            problem.task_id,
            False,
            "unparseable_row",
            {"parse_error": problem.parse_error},
        )

    # Frozen timeout-boundary quarantine. Checked before anything is executed,
    # so the exclusion is a pure function of the id list (see quarantine.py for
    # why a live threshold would not be).
    if problem.task_id in config.quarantine_ids:
        detail = dict(config.quarantine_detail.get(problem.task_id, {}))
        detail["quarantined"] = True
        return FilterOutcome(problem.task_id, False, "timeout_boundary", detail)

    # Second frozen list: unstable reference verdict (non-timeout). Also checked
    # before anything is executed, so the exclusion cannot itself be flaky.
    if problem.task_id in config.stability_ids:
        detail = dict(config.stability_detail.get(problem.task_id, {}))
        detail["quarantined"] = True
        return FilterOutcome(problem.task_id, False, "unstable_reference", detail)

    if len(problem.tests) < config.min_tests:
        return FilterOutcome(problem.task_id, False, "no_tests")

    if not problem.solutions:
        return FilterOutcome(problem.task_id, False, "no_reference_solution")

    candidates = _python3_candidates(
        problem.solutions, config.max_reference_attempts
    )
    if not candidates:
        return FilterOutcome(problem.task_id, False, "no_python3_solution")

    # Response-budget check: at least one valid solution must fit
    # in the 768-token response budget.
    if tokenizer is not None:
        lengths = [
            len(tokenizer(sol, add_special_tokens=False)["input_ids"])
            for sol in candidates
        ]
        if min(lengths) > config.max_response_tokens:
            return FilterOutcome(
                problem.task_id,
                False,
                "over_response_budget",
                {"min_solution_tokens": min(lengths)},
            )
        candidates = [
            sol
            for sol, n in zip(candidates, lengths)
            if n <= config.max_response_tokens
        ]

    if not problem.is_call_based and has_pseudo_stdin(problem):
        return FilterOutcome(
            problem.task_id,
            False,
            "pseudo_stdin_no_entrypoint",
            {"source": problem.source},
        )

    limits = Limits(
        timeout_seconds=config.per_test_timeout_seconds,
        memory_bytes=config.memory_bytes,
    )
    tests = runnable_tests(problem)[: config.max_tests_for_validation]

    reports: list[EvalReport] = []
    for judge in (JudgeKind.EXACT, JudgeKind.FLOAT_TOLERANCE):
        for sol in candidates:
            report = evaluate_program(
                build_runnable(problem, sol),
                tests,
                limits=limits,
                run_root=run_root,
                judge=judge,
            )
            # A wall-clock timeout is the one outcome that can be produced by
            # the harness rather than by the program (filesystem latency, host
            # contention). Re-run that candidate alone, on node-local storage,
            # before letting it decide the problem's fate.
            if _has_timeout(report):
                report = _resolve_timeout(
                    problem, sol, tests, limits, judge, report
                )
            reports.append(report)
            if report.outcome is Outcome.HARNESS_ERROR:
                return FilterOutcome(
                    problem.task_id,
                    False,
                    "harness_error",
                    {"detail": report.failure_traceback},
                )
            if report.passed:
                problem.judge_kind = judge
                return FilterOutcome(
                    problem.task_id,
                    True,
                    "ok",
                    {
                        "judge": judge.value,
                        "n_tests_checked": len(tests),
                        "n_tests_total": len(problem.tests),
                        "reference_wall_seconds": round(
                            report.total_wall_seconds, 3
                        ),
                        "max_test_wall_seconds": round(
                            report.max_test_wall_seconds, 3
                        ),
                        "is_call_based": problem.is_call_based,
                    },
                )
        if config.float_tolerance_judge is False:
            break

    return FilterOutcome(
        problem.task_id,
        False,
        "no_passing_reference",
        {
            "n_attempted": len(reports),
            "outcomes": sorted({r.outcome.value for r in reports}),
        },
    )


# --------------------------------------------------------------------------
# prompt rendering
# --------------------------------------------------------------------------

_STDIN_INSTRUCTION = (
    "Read from standard input and write the answer to standard output."
)
_CALL_INSTRUCTION = (
    "Complete the function. Do not read from standard input; return the answer."
)


def render_prompt(problem: TacoProblem) -> str:
    """The student-facing prompt. Contains no test data and no execution feedback.

    `TacoProblem.tests` is never referenced here so teacher/test feedback stays
    strictly separated from student inputs.
    """
    instruction = (
        _CALL_INSTRUCTION if problem.is_call_based else _STDIN_INSTRUCTION
    )
    parts = [problem.question.strip(), "", instruction]
    if problem.starter_code.strip():
        parts += ["", "Use this starter code:", "```python", problem.starter_code.rstrip(), "```"]
    parts += ["", "```python"]
    return "\n".join(parts)


# --------------------------------------------------------------------------
# iteration
# --------------------------------------------------------------------------


def iter_train_problems(parquet_paths: Sequence[str]) -> Iterator[TacoProblem]:
    """Stream normalized problems from the TACO train parquet shards."""
    import pyarrow.parquet as pq

    for shard, path in enumerate(sorted(parquet_paths)):
        parquet = pq.ParquetFile(path)
        index = 0
        for batch in parquet.iter_batches(batch_size=256):
            for row in batch.to_pylist():
                yield parse_row(row, index, shard)
                index += 1


#: Detail keys that are *observations*, not decisions. They are excluded from
#: `manifest.jsonl` so that manifest is bit-reproducible across runs (deterministic
#: acceptance 2) and written to `timings.jsonl` instead.
#:
#: `outcomes` belongs here for the same reason wall-clock does: it is the *set
#: of failure modes seen while attempting candidates*, which legitimately varies
#: between runs (one run's candidate reaches a wrong answer, another's stops at
#: a runtime error) even when the resulting verdict is identical. The decision
#: -- `reason` -- is stable and stays in the manifest; the observation does not.
MEASURED_DETAIL_KEYS = frozenset(
    {
        "reference_wall_seconds",
        "max_test_wall_seconds",
        "budget_seconds",
        "outcomes",
    }
)


def problem_to_manifest_record(
    problem: TacoProblem, outcome: FilterOutcome
) -> dict[str, Any]:
    return {
        "task_id": problem.task_id,
        "content_hash": problem.content_hash,
        "difficulty": problem.difficulty,
        "source": problem.source,
        "is_call_based": problem.is_call_based,
        "n_tests": len(problem.tests),
        "n_solutions": len(problem.solutions),
        "parse_error": problem.parse_error,
        "kept": outcome.kept,
        "reason": outcome.reason,
        **{
            f"detail_{k}": v
            for k, v in outcome.detail.items()
            if k not in MEASURED_DETAIL_KEYS
        },
    }


__all__ = [
    "DIFFICULTIES",
    "ManifestBuildError",
    "FilterConfig",
    "FilterOutcome",
    "TACO_REVISION",
    "TacoProblem",
    "build_runnable",
    "has_pseudo_stdin",
    "canonicalize_expected",
    "iter_train_problems",
    "parse_row",
    "MEASURED_DETAIL_KEYS",
    "problem_to_manifest_record",
    "render_prompt",
    "runnable_tests",
    "validate_problem",
]
