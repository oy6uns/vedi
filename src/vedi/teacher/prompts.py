"""Repair-prompt construction and strict code extraction (Section 3.2, Appendix E.1).

The teacher is the only component allowed to see privileged execution feedback
(test outcomes, failing test cases, tracebacks). `RepairRequest` keeps these in
named fields strictly separated from the student-side collator.

The teacher receives:

1. the problem statement
2. the student's current draft
3. the execution result
4. at most 3 distinct failing test input/output pairs
5. the traceback, or the timeout/memory category
6. an instruction to produce a complete passing fix while preserving correct parts

Minimality is enforced at selection time (`validate_candidates`) among passing
repairs, keeping edit masks sparse rather than collapsing into full rewrites.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from ..data.sandbox import EvalReport, Outcome

MAX_FAILING_TESTS = 3
#: Truncation budgets. A 32B teacher at 768 output tokens does not benefit from
#: a megabyte of stdout, and an unbounded failing case can push the draft itself
#: out of the context window -- which would silently make the repair worse.
MAX_FIELD_CHARS = 1500
MAX_TRACEBACK_CHARS = 1200


#: Correctness first, minimality second.
#:
#: Student failure drafts are frequently incomplete fragments, so prompting for
#: correctness first and selecting the minimal-edit passing repair among
#: candidates (`validate_candidates`) produces both high pass coverage and
#: localized edits.
SYSTEM_PROMPT = (
    "You are an expert Python engineer. You will be shown a problem statement, "
    "a candidate solution, and evidence of how it fails.\n\n"
    "Your goal, in priority order:\n"
    "1. Produce a COMPLETE program that correctly solves the stated problem. "
    "This comes first. A short or partial answer is a failure even if it is "
    "close to the candidate.\n"
    "2. Keep the parts of the candidate that are correct and useful.\n"
    "3. Among programs that are fully correct, prefer the one that changes "
    "less.\n\n"
    "If the candidate is incomplete, truncated, or structurally unusable, "
    "replace large spans or rewrite it entirely -- that is expected and "
    "correct. Do not preserve a broken structure, a broken approach, or "
    "misleading variable names just because the candidate had them.\n\n"
    "Read the whole problem statement and handle the input and output format it "
    "specifies, including printing the result.\n\n"
    "Do not add comments explaining the fix. Reply with the complete program in "
    "a single ```python code block, and nothing else."
)


def _truncate(text: str, limit: int) -> str:
    """Middle-truncate, so both the start and the tail survive.

    Tail-only truncation loses the assertion at the end of a traceback; head-only
    loses the exception type. Both matter for a repair.
    """
    if text is None:
        return ""
    text = str(text)
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 20
    return f"{text[:head]}\n... [truncated] ...\n{text[-tail:]}"


@dataclass
class FailingCase:
    """One failing test, as shown to the teacher."""

    stdin: str
    expected: str
    actual: str

    def render(self, index: int) -> str:
        return (
            f"Failing case {index}:\n"
            f"  input:\n{_truncate(self.stdin, MAX_FIELD_CHARS)}\n"
            f"  expected output:\n{_truncate(self.expected, MAX_FIELD_CHARS)}\n"
            f"  actual output:\n{_truncate(self.actual, MAX_FIELD_CHARS)}\n"
        )


@dataclass
class RepairRequest:
    """Everything the teacher sees. All privileged fields live here.

    `request_hash` is a content address over the *semantic* inputs plus the
    decoding parameters, so an identical state re-queried later hits the cache
    rather than re-sampling the teacher -- which is what makes a round's
    collection exactly resumable (resumable caching).
    """

    task_id: str
    state_id: str
    problem_statement: str
    student_draft: str
    outcome: str
    n_tests_passed: int
    n_tests_total: int
    failing_cases: list[FailingCase] = field(default_factory=list)
    traceback: str | None = None
    starter_code: str = ""
    is_call_based: bool = False
    fn_name: str | None = None

    def render_user_message(self) -> str:
        parts = [
            "# Problem",
            _truncate(self.problem_statement, 6000),
            "",
            "# Candidate solution",
            "```python",
            self.student_draft.rstrip(),
            "```",
            "",
            "# Failure evidence",
            f"Result: {self.outcome}. "
            f"Passed {self.n_tests_passed} of {self.n_tests_total} tests.",
        ]
        if self.is_call_based and self.fn_name:
            parts.append(
                f"The entry point must remain a function named `{self.fn_name}` "
                "that returns its answer; do not read stdin."
            )
        if self.traceback:
            parts += [
                "",
                "Traceback:",
                "```",
                _truncate(self.traceback, MAX_TRACEBACK_CHARS),
                "```",
            ]
        if self.failing_cases:
            parts.append("")
            for index, case in enumerate(self.failing_cases[:MAX_FAILING_TESTS], 1):
                parts.append(case.render(index))
        parts += [
            "",
            "# Task",
            "Return the complete corrected program in one ```python block. "
            "Make the smallest change that fixes the failure.",
        ]
        return "\n".join(parts)

    def messages(self) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": self.render_user_message()},
        ]

    def request_hash(self, decoding: dict[str, Any]) -> str:
        payload = json.dumps(
            {
                "messages": self.messages(),
                "decoding": {k: decoding[k] for k in sorted(decoding)},
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_repair_request(
    *,
    task_id: str,
    state_id: str,
    problem_statement: str,
    student_draft: str,
    report: EvalReport,
    starter_code: str = "",
    is_call_based: bool = False,
    fn_name: str | None = None,
) -> RepairRequest:
    """Assemble the teacher's view of a failing state from a sandbox report.

    `EvalReport` records only the *first* failure's detail, which caps the
    prompt at one case. That is deliberate: the plan allows up to 3, and the
    collector supplies extras by re-running the draft against additional tests
    when it wants them, rather than this function silently inventing evidence
    it does not have.
    """
    if report.outcome is Outcome.HARNESS_ERROR:
        raise ValueError(
            f"{state_id}: refusing to build a repair request from a "
            "HARNESS_ERROR report; infrastructure failure is not a policy "
            "failure and must not be sent to the teacher."
        )

    cases: list[FailingCase] = []
    if report.failure_stdin is not None:
        cases.append(
            FailingCase(
                stdin=report.failure_stdin,
                expected=report.failure_expected or "",
                actual=report.failure_actual or "",
            )
        )
    return RepairRequest(
        task_id=task_id,
        state_id=state_id,
        problem_statement=problem_statement,
        student_draft=student_draft,
        outcome=report.outcome.value,
        n_tests_passed=report.n_passed,
        n_tests_total=report.n_tests,
        failing_cases=cases,
        traceback=report.failure_traceback,
        starter_code=starter_code,
        is_call_based=is_call_based,
        fn_name=fn_name,
    )


# --------------------------------------------------------------------------
# strict code extraction
# --------------------------------------------------------------------------

_PYTHON_FENCE = re.compile(
    r"```(?:python|py|python3)\s*\n(.*?)(?:\n```|\Z)", re.DOTALL | re.IGNORECASE
)
_ANY_FENCE = re.compile(r"```[^\n]*\n(.*?)(?:\n```|\Z)", re.DOTALL)


class ExtractionError(ValueError):
    """The teacher's reply contained no usable program."""


def extract_code(reply: str, *, strict: bool = True) -> str:
    """Pull the corrected program out of a teacher reply.

    Extraction is deliberately narrow. A lenient fallback that treats the whole
    reply as code turns prose ("Here is the fix:") into a SyntaxError target,
    and a target that does not parse poisons the alignment for that state. When
    nothing extracts, raising is the correct outcome -- the state is recorded as
    skipped with a reason, not repaired with a guess.

    The *last* fenced block is preferred: a model that shows the buggy line
    first and the corrected program second should be read as the latter.
    """
    if not reply or not reply.strip():
        raise ExtractionError("empty reply")

    for pattern in (_PYTHON_FENCE, _ANY_FENCE):
        blocks = [m.group(1) for m in pattern.finditer(reply)]
        blocks = [b for b in blocks if b.strip()]
        if blocks:
            for block in reversed(blocks):
                if _parses(block):
                    return block.rstrip() + "\n"
            if not strict:
                return blocks[-1].rstrip() + "\n"
            raise ExtractionError(
                f"found {len(blocks)} fenced block(s), none of which parse as Python"
            )

    if strict:
        raise ExtractionError("no fenced code block in the reply")
    if _parses(reply):
        return reply.rstrip() + "\n"
    raise ExtractionError("no fenced block and the raw reply does not parse")


#: Above this, a candidate is rejected without being handed to `compile`.
#: `max_tokens` is 768, so a legitimate repair is far below this; a block this
#: long is a degenerate repetition, and CPython's parser is the wrong place to
#: discover that.
MAX_PARSE_CHARS = 200_000


def _parses(code: str) -> bool:
    """Does `code` compile? A parser that dies answering means "no".

    `compile` on adversarial-shaped input does not merely raise SyntaxError.
    CPython's PEG parser allocates as it descends, so deeply nested brackets
    raise `MemoryError` or `RecursionError` instead -- and this runs in the
    parent process, not in the sandbox, because it is a static check used to
    pick which fenced block to keep.

    Teacher output is untrusted text. Every way the parser can fail is a "does
    not parse", never an exception that propagates.
    """
    if len(code) > MAX_PARSE_CHARS:
        return False
    try:
        compile(code, "<teacher>", "exec")
        return True
    except (SyntaxError, ValueError, MemoryError, RecursionError, OverflowError):
        return False
    except Exception:
        # Anything else the parser can raise on hostile input is still just
        # "this is not usable Python".
        return False


__all__ = [
    "MAX_PARSE_CHARS",
    "ExtractionError",
    "FailingCase",
    "MAX_FAILING_TESTS",
    "RepairRequest",
    "SYSTEM_PROMPT",
    "build_repair_request",
    "extract_code",
]
