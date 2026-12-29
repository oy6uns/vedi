"""Teacher repair collection driver (Section 3.2).

Ties the teacher pieces together for one round's worth of failing states:

    failing states -> repair requests -> cached teacher call -> sandbox
    validation -> minimal-repair selection -> StateRecord + coverage report

Everything is resumable and nothing is dropped silently. States whose repair
attempt yields no usable target keep a `skip_reason` and still appear in the
coverage statistics, and the teacher cache means an interrupted run
resumes without re-sampling.

`scripts/04_teacher_repair.py` drives this module with a serving backend and
state shards.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from ..data.sandbox import JudgeKind, Limits, TestCase
from ..data.schemas import StateRecord
from .prompts import RepairRequest, build_repair_request
from .validate import CoverageReport, SkipReason, ValidatedRepair, validate_candidates


@dataclass
class FailingState:
    """A student-visited state that failed its tests, ready for repair."""

    state_id: str
    task_id: str
    round: int
    prompt: str
    problem_statement: str
    student_draft: str
    student_checkpoint: str
    report: Any  # EvalReport
    tests: Sequence[TestCase]
    judge: JudgeKind = JudgeKind.EXACT
    starter_code: str = ""
    is_call_based: bool = False
    fn_name: str | None = None
    student_action_history: list[dict[str, Any]] | None = None
    #: The frozen scoring verdict this state came from. Recorded on the state so
    #: repair outcomes can be read against the failure being repaired.
    student_failure_label: str = ""

    def to_request(self) -> RepairRequest:
        return build_repair_request(
            task_id=self.task_id,
            state_id=self.state_id,
            problem_statement=self.problem_statement,
            student_draft=self.student_draft,
            report=self.report,
            starter_code=self.starter_code,
            is_call_based=self.is_call_based,
            fn_name=self.fn_name,
        )


def collect_repairs(
    states: Sequence[FailingState],
    *,
    teacher: Callable[[Iterable[RepairRequest]], list[Any]],
    tokenizer: Any,
    build_runnable: Callable[[FailingState, str], str] = lambda _s, code: code,
    limits: Limits | None = None,
    run_root: str | None = None,
    mask_id: int = 151666,
    max_response_tokens: int = 768,
    seed: int = 42,
    out_dir: str | Path | None = None,
) -> tuple[list[StateRecord], CoverageReport]:
    """Query the teacher for `states` and validate every candidate.

    Returns one `StateRecord` per input state -- including the ones with no
    usable target, which carry `skip_reason` and `accepted_repair=None`. The
    caller filters on `has_target` before training; the full list is what gets
    written to disk, so the corpus never shrinks without a recorded reason.
    """
    if not states:
        return [], CoverageReport()

    requests = [state.to_request() for state in states]
    replies = teacher(requests)

    report = CoverageReport()
    records: list[StateRecord] = []

    for state, reply in zip(states, replies):
        report.teacher_prompt_tokens += int(getattr(reply, "prompt_tokens", 0) or 0)
        report.teacher_completion_tokens += int(
            getattr(reply, "completion_tokens", 0) or 0
        )
        validated: ValidatedRepair = validate_candidates(
            state_id=state.state_id,
            task_id=state.task_id,
            student_draft=state.student_draft,
            candidate_replies=reply.candidates,
            candidate_seeds=getattr(reply, "candidate_seeds", None) or None,
            tests=state.tests,
            tokenizer=tokenizer,
            judge=state.judge,
            build_runnable=lambda code, _s=state: build_runnable(_s, code),
            limits=limits,
            run_root=run_root,
            mask_id=mask_id,
            max_response_tokens=max_response_tokens,
            # Seeded per state so a tie-break is reproducible from the manifest
            # rather than from the order states happened to be processed in.
            rng=random.Random(f"{seed}:{state.state_id}"),
        )
        report.add(validated)
        records.append(_to_record(state, reply, validated))

    if out_dir is not None:
        _dump(Path(out_dir), records, report)
    return records, report


def _to_record(
    state: FailingState, reply: Any, validated: ValidatedRepair
) -> StateRecord:
    winner = (
        validated.candidates[validated.accepted_index]
        if validated.accepted_index is not None
        else None
    )
    return StateRecord(
        state_id=state.state_id,
        round=state.round,
        task_id=state.task_id,
        prompt=state.prompt,
        student_draft=state.student_draft,
        student_checkpoint=state.student_checkpoint,
        student_action_history=list(state.student_action_history or []),
        execution_summary={
            "outcome": state.report.outcome.value,
            "n_tests_passed": state.report.n_passed,
            "n_tests_total": state.report.n_tests,
            "first_failure": state.report.first_failure,
            # The frozen scoring label, carried through unchanged so repair
            # outcomes can be read against the failure being repaired.
            "student_failure_label": state.student_failure_label,
        },
        teacher_model=getattr(reply, "model", None),
        teacher_request_hash=getattr(reply, "request_hash", None),
        teacher_candidates=[c.to_json() for c in validated.candidates],
        accepted_repair=validated.accepted_repair,
        edit_alignment={
            "edit_cost": validated.edit_cost,
            "changed_ast_statements": winner.changed_ast_statements if winner else None,
            "changed_tokens": winner.changed_tokens if winner else None,
            "token_edit_distance": winner.token_edit_distance if winner else None,
            "normalized_edit_ratio": winner.normalized_edit_ratio if winner else None,
            "repair_category": winner.repair_category if winner else None,
            "n_keep": winner.n_keep if winner else None,
            "n_remask": winner.n_remask if winner else None,
            "n_delete": winner.n_delete if winner else None,
            "n_insert": winner.n_insert if winner else None,
            "accepted_index": validated.accepted_index,
            "accepted_seed": winner.seed if winner else None,
            "passing_indices": list(validated.passing_indices),
        },
        tests_passed=validated.accepted,
        skip_reason=validated.skip_reason.value,
        provenance={
            "served_by": getattr(reply, "served_by", None),
            "from_cache": bool(getattr(reply, "from_cache", False)),
            "decoding": getattr(reply, "decoding", {}),
            "judge": state.judge.value,
            "engine": getattr(reply, "engine", {}),
            "candidate_indices": list(getattr(reply, "candidate_indices", []) or []),
            "candidate_seeds": list(getattr(reply, "candidate_seeds", []) or []),
            "reproducibility": getattr(reply, "reproducibility", ""),
        },
    )


def _dump(out_dir: Path, records: Sequence[StateRecord], report: CoverageReport) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "states.jsonl").open("w") as handle:
        for record in records:
            handle.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")
    # Skipped states, called out separately so a reviewer does not have to grep
    # a multi-GB jsonl to see what was excluded and why (explicit skip accounting).
    with (out_dir / "skipped.jsonl").open("w") as handle:
        for record in records:
            if record.has_target:
                continue
            handle.write(
                json.dumps(
                    {
                        "state_id": record.state_id,
                        "task_id": record.task_id,
                        "round": record.round,
                        "skip_reason": record.skip_reason,
                        "outcome": record.execution_summary.get("outcome"),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    report.dump(out_dir / "coverage.json")


__all__ = ["FailingState", "collect_repairs"]
