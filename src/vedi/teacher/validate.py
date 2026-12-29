"""Validate teacher candidates and pick the minimal repair (Section 3.2).

Core invariant: **every accepted target passes all
available training tests**. Nothing here weakens that -- a candidate that
extracts, parses, and looks plausible is still rejected unless the sandbox says
it passes. When no candidate passes, the state is recorded with a reason and
excluded from the VEDI loss, but still counted in the teacher-coverage
statistics, because a silently shrinking corpus would make coverage
look better than it is.

Among passing candidates the target is the one with the smallest semantic edit
cost,

    C(s, r) = #changed AST statements + 0.1 * #changed tokens,

with ties broken by uniform sampling from a seeded RNG so the choice is
reproducible. All accepted repairs and their costs are retained, not just the
winner, so a later soft-target experiment can use the full set.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Sequence

from ..data.sandbox import (
    EvalReport,
    JudgeKind,
    Limits,
    Outcome,
    TestCase,
    evaluate_program,
)
from ..editing.align import EditPlan, align_texts, semantic_edit_cost
from ..editing.mask import corrupted_state_for_plan, verify_reconstructable
from .prompts import ExtractionError, extract_code


class SkipReason(str, Enum):
    """Why a state produced no usable VEDI target. Every one is recorded."""

    NONE = "none"
    NO_CANDIDATE_EXTRACTED = "no_candidate_extracted"
    NO_PASSING_CANDIDATE = "no_passing_candidate"
    ALIGNMENT_FAILED = "alignment_failed"
    UNREACHABLE_TARGET = "unreachable_target"
    OVER_LENGTH_BUDGET = "over_length_budget"
    HARNESS_ERROR = "harness_error"


#: Boundaries on `normalized_edit_ratio` for the repair-category label. These
#: are reporting buckets, not selection criteria -- selection is always "smallest
#: edit among passing, edit-representable candidates" regardless of category.
LOCAL_EDIT_MAX = 0.25
LARGE_SPAN_EDIT_MAX = 0.75


def repair_category(normalized_edit_ratio: float | None) -> str | None:
    if normalized_edit_ratio is None:
        return None
    if normalized_edit_ratio <= LOCAL_EDIT_MAX:
        return "local"
    if normalized_edit_ratio <= LARGE_SPAN_EDIT_MAX:
        return "large_span"
    return "near_rewrite"


def edit_mask_counts(plan) -> dict[str, int]:
    """KEEP/REMASK/DELETE counts over draft tokens, plus INSERT gap count."""
    from ..editing.align import GapAction, TokenAction

    actions = list(plan.token_actions)
    gaps = list(plan.gap_actions)
    return {
        "n_keep": sum(1 for a in actions if a == int(TokenAction.KEEP)),
        "n_remask": sum(1 for a in actions if a == int(TokenAction.REMASK)),
        "n_delete": sum(1 for a in actions if a == int(TokenAction.DELETE)),
        "n_insert": sum(1 for g in gaps if g == int(GapAction.INSERT_MASK)),
    }


@dataclass
class Candidate:
    """One teacher candidate, with everything measured about it."""

    index: int
    raw_reply: str
    code: str | None = None
    extraction_error: str | None = None
    passed: bool = False
    outcome: str | None = None
    n_tests_passed: int = 0
    n_tests_total: int = 0
    edit_cost: float | None = None
    changed_ast_statements: int | None = None
    changed_tokens: int | None = None
    n_response_tokens: int | None = None
    reconstructable: bool | None = None
    reconstruction_error: str | None = None
    #: Seed that produced this candidate, mapped from its index.
    seed: int | None = None
    #: Token edit distance, and that distance normalized by the larger of the
    #: draft and repair token counts. The raw count alone cannot distinguish a
    #: 40-token change to a 50-token draft from the same change to a 500-token
    #: one, and those are different kinds of repair.
    token_edit_distance: int | None = None
    normalized_edit_ratio: float | None = None
    #: Edit-mask operation counts over draft response tokens plus gaps.
    n_keep: int | None = None
    n_remask: int | None = None
    n_delete: int | None = None
    n_insert: int | None = None
    #: `local` | `large_span` | `near_rewrite`, from `normalized_edit_ratio`.
    repair_category: str | None = None

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidatedRepair:
    """The outcome of validating one state's candidate set."""

    state_id: str
    task_id: str
    accepted_repair: str | None
    accepted_index: int | None
    edit_cost: float | None
    skip_reason: SkipReason
    candidates: list[Candidate] = field(default_factory=list)
    #: Indices of every candidate that passed, not just the accepted one.
    passing_indices: list[int] = field(default_factory=list)

    @property
    def accepted(self) -> bool:
        return self.accepted_repair is not None

    def to_json(self) -> dict[str, Any]:
        return {
            "state_id": self.state_id,
            "task_id": self.task_id,
            "accepted_repair": self.accepted_repair,
            "accepted_index": self.accepted_index,
            "edit_cost": self.edit_cost,
            "skip_reason": self.skip_reason.value,
            "passing_indices": list(self.passing_indices),
            "candidates": [c.to_json() for c in self.candidates],
        }


def validate_candidates(
    *,
    state_id: str,
    task_id: str,
    student_draft: str,
    candidate_replies: Sequence[str],
    candidate_seeds: Sequence[int] | None = None,
    tests: Sequence[TestCase],
    tokenizer: Any,
    judge: JudgeKind = JudgeKind.EXACT,
    build_runnable=lambda code: code,
    limits: Limits | None = None,
    run_root: str | None = None,
    mask_id: int = 151666,
    max_response_tokens: int = 768,
    rng: random.Random | None = None,
) -> ValidatedRepair:
    """Extract, execute, align, and select the minimal passing repair.

    `build_runnable` wraps the candidate for execution (the call-based harness
    for TACO's `fn_name` problems). The *wrapped* form is executed; the
    *unwrapped* code is what becomes the VEDI target, so the harness the student
    never sees also never enters the target.
    """
    rng = rng or random.Random(0)
    limits = limits or Limits()
    candidates: list[Candidate] = []

    if not tests:
        return ValidatedRepair(
            state_id=state_id,
            task_id=task_id,
            accepted_repair=None,
            accepted_index=None,
            edit_cost=None,
            skip_reason=SkipReason.HARNESS_ERROR,
            candidates=[],
        )

    for index, reply in enumerate(candidate_replies):
        candidate = Candidate(
            index=index,
            raw_reply=reply,
            seed=(
                candidate_seeds[index]
                if candidate_seeds is not None and index < len(candidate_seeds)
                else None
            ),
        )
        candidates.append(candidate)
        try:
            candidate.code = extract_code(reply, strict=True)
        except ExtractionError as exc:
            candidate.extraction_error = str(exc)
            continue

        n_tokens = len(
            tokenizer(candidate.code, add_special_tokens=False)["input_ids"]
        )
        candidate.n_response_tokens = n_tokens
        if n_tokens > max_response_tokens:
            # A target the student cannot represent in its response budget is
            # not a usable target, however correct it is.
            candidate.outcome = SkipReason.OVER_LENGTH_BUDGET.value
            continue

        report: EvalReport = evaluate_program(
            build_runnable(candidate.code),
            tests,
            limits=limits,
            run_root=run_root,
            judge=judge,
        )
        candidate.outcome = report.outcome.value
        candidate.n_tests_passed = report.n_passed
        candidate.n_tests_total = report.n_tests
        if report.outcome is Outcome.HARNESS_ERROR:
            continue
        candidate.passed = report.passed
        if not candidate.passed:
            continue

        # Passing: measure how local the repair is, and confirm the edit
        # representation can actually reach it.
        try:
            plan: EditPlan = align_texts(student_draft, candidate.code, tokenizer)
        except (ValueError, RecursionError) as exc:
            candidate.reconstructable = False
            candidate.reconstruction_error = f"alignment failed: {exc}"
            continue
        candidate.edit_cost = semantic_edit_cost(
            plan, student_draft, candidate.code
        )
        candidate.changed_ast_statements = plan.stats.get("changed_ast_statements")
        candidate.changed_tokens = plan.stats.get("n_changed_tokens")
        candidate.token_edit_distance = plan.stats.get("n_changed_tokens")
        counts = edit_mask_counts(plan)
        candidate.n_keep = counts["n_keep"]
        candidate.n_remask = counts["n_remask"]
        candidate.n_delete = counts["n_delete"]
        candidate.n_insert = counts["n_insert"]
        # Normalize by the larger side: a 30-token change is a rewrite of a
        # 30-token draft and a touch-up of a 400-token one.
        span = max(len(plan.draft_ids), len(plan.target_ids))
        if span and candidate.token_edit_distance is not None:
            candidate.normalized_edit_ratio = round(
                candidate.token_edit_distance / span, 6
            )
        candidate.repair_category = repair_category(
            candidate.normalized_edit_ratio
        )
        try:
            state = corrupted_state_for_plan(plan, mask_id=mask_id)
            verify_reconstructable(plan, state)
            candidate.reconstructable = True
        except AssertionError as exc:
            candidate.reconstructable = False
            candidate.reconstruction_error = str(exc)

    usable = [
        c
        for c in candidates
        if c.passed and c.reconstructable and c.edit_cost is not None
    ]
    passing_indices = [c.index for c in candidates if c.passed]

    if not usable:
        if all(c.code is None for c in candidates):
            reason = SkipReason.NO_CANDIDATE_EXTRACTED
        elif not passing_indices:
            reason = SkipReason.NO_PASSING_CANDIDATE
        elif any(c.reconstruction_error for c in candidates):
            reason = (
                SkipReason.ALIGNMENT_FAILED
                if any(
                    c.reconstruction_error
                    and c.reconstruction_error.startswith("alignment failed")
                    for c in candidates
                )
                else SkipReason.UNREACHABLE_TARGET
            )
        else:
            reason = SkipReason.NO_PASSING_CANDIDATE
        return ValidatedRepair(
            state_id=state_id,
            task_id=task_id,
            accepted_repair=None,
            accepted_index=None,
            edit_cost=None,
            skip_reason=reason,
            candidates=candidates,
            passing_indices=passing_indices,
        )

    best_cost = min(c.edit_cost for c in usable)
    # Ties are sampled uniformly; the RNG is seeded by the caller so
    # the choice is reproducible from the manifest.
    tied = [c for c in usable if c.edit_cost <= best_cost + 1e-9]
    winner = tied[0] if len(tied) == 1 else rng.choice(tied)

    return ValidatedRepair(
        state_id=state_id,
        task_id=task_id,
        accepted_repair=winner.code,
        accepted_index=winner.index,
        edit_cost=winner.edit_cost,
        skip_reason=SkipReason.NONE,
        candidates=candidates,
        passing_indices=passing_indices,
    )


# --------------------------------------------------------------------------
# coverage reporting
# --------------------------------------------------------------------------


@dataclass
class CoverageReport:
    """Teacher coverage over a round's failing states."""

    n_states: int = 0
    n_accepted: int = 0
    n_candidates: int = 0
    n_extracted: int = 0
    n_passing_candidates: int = 0
    skip_reasons: dict[str, int] = field(default_factory=dict)
    edit_cost_sum: float = 0.0
    changed_statement_sum: int = 0
    teacher_prompt_tokens: int = 0
    teacher_completion_tokens: int = 0

    def add(self, result: ValidatedRepair) -> None:
        self.n_states += 1
        self.n_candidates += len(result.candidates)
        self.n_extracted += sum(1 for c in result.candidates if c.code)
        self.n_passing_candidates += len(result.passing_indices)
        self.skip_reasons[result.skip_reason.value] = (
            self.skip_reasons.get(result.skip_reason.value, 0) + 1
        )
        if result.accepted:
            self.n_accepted += 1
            self.edit_cost_sum += float(result.edit_cost or 0.0)
            winner = result.candidates[result.accepted_index or 0]
            self.changed_statement_sum += int(winner.changed_ast_statements or 0)

    def to_json(self) -> dict[str, Any]:
        return {
            "n_states": self.n_states,
            "n_accepted": self.n_accepted,
            "accepted_repair_rate": round(
                self.n_accepted / max(1, self.n_states), 4
            ),
            "n_candidates": self.n_candidates,
            "extraction_rate": round(
                self.n_extracted / max(1, self.n_candidates), 4
            ),
            "candidate_pass_rate": round(
                self.n_passing_candidates / max(1, self.n_candidates), 4
            ),
            "mean_edit_cost": round(
                self.edit_cost_sum / max(1, self.n_accepted), 4
            ),
            "mean_changed_statements": round(
                self.changed_statement_sum / max(1, self.n_accepted), 4
            ),
            "skip_reasons": dict(sorted(self.skip_reasons.items())),
            "teacher_prompt_tokens": self.teacher_prompt_tokens,
            "teacher_completion_tokens": self.teacher_completion_tokens,
        }

    def dump(self, path) -> None:
        with open(path, "w") as handle:
            json.dump(self.to_json(), handle, indent=2)


__all__ = [
    "LARGE_SPAN_EDIT_MAX",
    "LOCAL_EDIT_MAX",
    "edit_mask_counts",
    "repair_category",
    "Candidate",
    "CoverageReport",
    "SkipReason",
    "ValidatedRepair",
    "validate_candidates",
]
