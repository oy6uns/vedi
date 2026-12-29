"""Apply a sparse edit mask to a draft, and verify the target stays reachable.

Implements edit-mask application and exact target reconstruction (Section 3.2),
criteria are stated over.

The reachability invariant
--------------------------
FlexMDM's generative process has exactly two operators: **insert a mask** and
**unmask a token**. It cannot delete. So a corrupted state can only reach the
target if, in every editable region between two frozen KEEP tokens, the number
of mask slots is *at most* the number of target tokens that region must produce.
`verify_reconstructable` checks that, plus that the KEEP tokens themselves form
the aligned subsequence of the target in order. A plan that fails either check
is unusable as a VEDI training target and must be dropped loudly, never
silently repaired.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .align import EditPlan
from .labels import GapAction, TokenAction


@dataclass(frozen=True)
class CorruptedState:
    """The partial draft an edit mask produces, ready for conditional FlexMDM.

    - `ids` is the response token sequence with REMASK/inserted positions set to
      `mask_id` and DELETE positions removed.
    - `keep_mask[i]` is True exactly at positions carrying a preserved KEEP
      token. These are frozen: the conditional sampler must never change them.
    - `source_index[i]` is the draft response index a KEEP token came from, or
      -1 for a mask slot. Used by the round-trip tests and the behavior metrics.
    - `is_seed_insert[i]` is True for mask slots created by an INSERT_MASK gap
      (as opposed to a REMASK of an existing token).
    """

    ids: tuple[int, ...]
    keep_mask: tuple[bool, ...]
    source_index: tuple[int, ...]
    is_seed_insert: tuple[bool, ...]

    def __len__(self) -> int:
        return len(self.ids)

    @property
    def n_masks(self) -> int:
        return sum(1 for keep in self.keep_mask if not keep)


def apply_edit_mask(
    draft_ids: Sequence[int],
    token_actions: Sequence[int],
    gap_actions: Sequence[int],
    *,
    mask_id: int,
) -> CorruptedState:
    """Build the corrupted state from a draft and a sparse edit mask.

    Emission order inside the loop is "gap before token `i`, then token `i`",
    which makes the serialization deterministic for multi-location edits: the
    output is a pure function of `(draft_ids, token_actions, gap_actions)` with
    no dependence on the order edits were discovered in.
    """
    n = len(draft_ids)
    if len(token_actions) != n:
        raise ValueError(
            f"token_actions has length {len(token_actions)}, expected {n}"
        )
    if len(gap_actions) != n + 1:
        raise ValueError(
            f"gap_actions has length {len(gap_actions)}, expected {n + 1}"
        )

    ids: list[int] = []
    keep_mask: list[bool] = []
    source_index: list[int] = []
    is_seed_insert: list[bool] = []

    def emit_mask(seed: bool) -> None:
        ids.append(int(mask_id))
        keep_mask.append(False)
        source_index.append(-1)
        is_seed_insert.append(seed)

    for i in range(n):
        if gap_actions[i] == GapAction.INSERT_MASK:
            emit_mask(True)
        action = token_actions[i]
        if action == TokenAction.KEEP:
            ids.append(int(draft_ids[i]))
            keep_mask.append(True)
            source_index.append(i)
            is_seed_insert.append(False)
        elif action == TokenAction.REMASK:
            emit_mask(False)
        elif action == TokenAction.DELETE:
            continue
        else:
            raise ValueError(f"unknown token action {action!r} at position {i}")
    if gap_actions[n] == GapAction.INSERT_MASK:
        emit_mask(True)

    return CorruptedState(
        ids=tuple(ids),
        keep_mask=tuple(keep_mask),
        source_index=tuple(source_index),
        is_seed_insert=tuple(is_seed_insert),
    )


def corrupted_state_for_plan(plan: EditPlan, *, mask_id: int) -> CorruptedState:
    return apply_edit_mask(
        plan.draft_ids, plan.token_actions, plan.gap_actions, mask_id=mask_id
    )


@dataclass(frozen=True)
class Reconstruction:
    """Per-region target assignment proving the target is reachable.

    `regions` is one entry per maximal run of mask slots in the corrupted state:
    `(state_start, n_mask_slots, target_start, n_target_tokens)`. Reachability
    means `n_mask_slots <= n_target_tokens` for every region.
    """

    regions: tuple[tuple[int, int, int, int], ...]
    target_keep_mask: tuple[bool, ...]

    @property
    def n_insertions_needed(self) -> int:
        return sum(n_t - n_m for _, n_m, _, n_t in self.regions)


def verify_reconstructable(
    plan: EditPlan, state: CorruptedState
) -> Reconstruction:
    """Check the corrupted state can reach `plan.target_ids`; raise if not.

    Returns the per-region target assignment, plus `target_keep_mask` -- the
    frozen mask in *target* coordinates, which is what the FlexMDM likelihood
    term needs as its `mask` (fixed-position) argument.
    """
    target = plan.target_ids
    keep_by_draft = dict(plan.keep_pairs)

    # 1. KEEP tokens must be the aligned subsequence of the target, in order.
    target_keep = [False] * len(target)
    last_target = -1
    for pos, (keep, src) in enumerate(zip(state.keep_mask, state.source_index)):
        if not keep:
            continue
        if src not in keep_by_draft:
            raise AssertionError(
                f"state position {pos} preserves draft token {src}, which the "
                "plan does not align to any target token."
            )
        t_idx = keep_by_draft[src]
        if t_idx <= last_target:
            raise AssertionError(
                f"KEEP alignment is not strictly increasing: draft {src} maps "
                f"to target {t_idx}, but the previous KEEP mapped to "
                f"{last_target}."
            )
        if target[t_idx] != state.ids[pos]:
            raise AssertionError(
                f"KEEP token mismatch at state position {pos}: state has "
                f"{state.ids[pos]}, target[{t_idx}] has {target[t_idx]}."
            )
        target_keep[t_idx] = True
        last_target = t_idx

    # 2. Each maximal mask run must have no more slots than target tokens.
    regions: list[tuple[int, int, int, int]] = []
    target_cursor = 0
    pos = 0
    n_state = len(state)
    while pos < n_state:
        if state.keep_mask[pos]:
            target_cursor = keep_by_draft[state.source_index[pos]] + 1
            pos += 1
            continue
        run_start = pos
        while pos < n_state and not state.keep_mask[pos]:
            pos += 1
        n_slots = pos - run_start
        # The target span for this region runs from the cursor to the next
        # KEEP's target index (or the end of the target).
        if pos < n_state:
            next_target = keep_by_draft[state.source_index[pos]]
        else:
            next_target = len(target)
        n_target = next_target - target_cursor
        if n_target < 0:
            raise AssertionError(
                f"region at state[{run_start}:{pos}] has a negative target span "
                f"({target_cursor}..{next_target}); the alignment is inconsistent."
            )
        if n_slots > n_target:
            raise AssertionError(
                f"region at state[{run_start}:{pos}] has {n_slots} mask slots "
                f"but only {n_target} target tokens. FlexMDM cannot delete, so "
                "the target is unreachable from this corrupted state."
            )
        regions.append((run_start, n_slots, target_cursor, n_target))
        target_cursor = next_target

    # 3. The KEEP count must account for exactly the aligned target positions.
    n_state_keeps = sum(1 for keep in state.keep_mask if keep)
    n_target_keeps = sum(1 for keep in target_keep if keep)
    if n_state_keeps != n_target_keeps:
        raise AssertionError(
            f"{n_state_keeps} KEEP tokens in the state but {n_target_keeps} "
            "marked in the target; the alignment double-counts."
        )

    # 4. KEEPs plus region spans must tile the target exactly. Without this, a
    # target prefix or suffix with no mask region to land in would be silently
    # dropped -- e.g. a state whose first KEEP aligns to target index 3 while no
    # region covers targets 0..2, which means the opcode list failed to emit an
    # insertion for them.
    covered = n_state_keeps + sum(n_t for _, _, _, n_t in regions)
    if covered != len(target):
        raise AssertionError(
            f"target coverage is {covered} of {len(target)} tokens: "
            f"{n_state_keeps} KEEP + {covered - n_state_keeps} in "
            f"{len(regions)} editable region(s). Some target tokens have no "
            "mask region to be generated into."
        )

    return Reconstruction(
        regions=tuple(regions), target_keep_mask=tuple(target_keep)
    )


def reconstruct_target(plan: EditPlan, state: CorruptedState) -> tuple[int, ...]:
    """Fill the corrupted state's mask regions from the target (oracle fill).

    This is the round-trip witness verifying E(s, Δ*) = r*: the
    result must equal `plan.target_ids` exactly. It models what a *perfect*
    conditional FlexMDM sampler would produce -- inserting the deficit tokens and
    unmasking the rest -- so a mismatch localizes the bug to the edit
    representation rather than the model.
    """
    reconstruction = verify_reconstructable(plan, state)
    out: list[int] = []
    pos = 0
    region_iter = iter(reconstruction.regions)
    n_state = len(state)
    while pos < n_state:
        if state.keep_mask[pos]:
            out.append(state.ids[pos])
            pos += 1
            continue
        _, n_slots, target_start, n_target = next(region_iter)
        out.extend(plan.target_ids[target_start : target_start + n_target])
        pos += n_slots
    return tuple(out)


__all__ = [
    "CorruptedState",
    "Reconstruction",
    "apply_edit_mask",
    "corrupted_state_for_plan",
    "reconstruct_target",
    "verify_reconstructable",
]
