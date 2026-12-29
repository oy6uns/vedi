"""Student batch collation for VEDI (Section 3.3).

Turns `StateRecord`s into the tensors consumed by `edit_transition_nll` and
`edit_transition_nll_dreamon`:

- **selector** group: the student's draft `s` (for edit-location prediction),
- **target** group: the selected repair `r*` with its frozen prompt ∪ KEEP mask
  (for local reconstruction).

Only `record.student_view()` enters input tensors; privileged fields
(execution feedback, teacher metadata) never enter student inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from ..editing.align import EditPlan, align_texts
from ..editing.labels import GapAction, TokenAction
from ..editing.mask import corrupted_state_for_plan, verify_reconstructable
from .schemas import StateRecord, assert_no_privileged_fields


@dataclass
class VEDIBatch:
    """One training batch. Every tensor is student-derivable or a target."""

    # --- selector inputs: the draft state s (prompt + draft response) ---
    selector_input_ids: torch.Tensor       # (B, L_s)
    selector_attention_mask: torch.Tensor  # (B, L_s)
    selector_response_mask: torch.Tensor   # (B, L_s) True on response positions
    # --- edit-mask targets, in response coordinates ---
    token_targets: torch.Tensor            # (B, L_s)
    token_valid: torch.Tensor              # (B, L_s)
    gap_targets: torch.Tensor              # (B, L_s + 1)
    gap_valid: torch.Tensor                # (B, L_s + 1)
    # --- reconstruction targets: the repair r* ---
    repair_ids: torch.Tensor               # (B, L_r)
    repair_attention_mask: torch.Tensor    # (B, L_r)
    frozen_mask: torch.Tensor              # (B, L_r) prompt + KEEP
    prompt_prefix_mask: torch.Tensor       # (B, L_r) prompt only
    # --- bookkeeping (no privileged content) ---
    state_ids: list[str]
    task_ids: list[str]
    is_stop: torch.Tensor                  # (B,) True for identity (passing) targets

    def to(self, device: torch.device | str) -> "VEDIBatch":
        moved = {}
        for key, value in self.__dict__.items():
            moved[key] = value.to(device) if isinstance(value, torch.Tensor) else value
        return VEDIBatch(**moved)


# Returned by _recon_frozen when a row cannot be encoded under budgeted modes.
DROP_ROW = object()


class VEDICollator:
    """Builds `VEDIBatch`es from records that already have accepted repairs."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        mask_id: int,
        pad_id: int,
        max_length: int = 768,
        verify: bool = True,
        alignment_mode: str = "ast_hybrid",
        recon_region: str = "edit",
        recon_seed: int = 20260914,
        recon_budget: int = 24,
    ):
        self.tokenizer = tokenizer
        self.mask_id = int(mask_id)
        self.pad_id = int(pad_id)
        self.max_length = int(max_length)
        self.verify = verify
        # Alignment mode: "exact_lcs" (main paper), "ast_hybrid" (Appendix B.2), "positional" (Table 2).
        from ..editing.align_lcs import ALIGNMENT_MODES
        if alignment_mode not in ALIGNMENT_MODES:
            raise ValueError(f"alignment_mode {alignment_mode!r} not in {ALIGNMENT_MODES}")
        self.alignment_mode = alignment_mode
        # Reconstruction region: "edit" (true edit region) or "random" (size-matched random spans, Fig. 5).
        MODES = ("edit", "random", "budget_inside", "budget_outside")
        if recon_region not in MODES:
            raise ValueError(f"recon_region {recon_region!r} must be one of {MODES}")
        self.recon_region = recon_region
        self.recon_seed = int(recon_seed)
        self.recon_budget = int(recon_budget)
        self.recon_stats: list[dict] = []
        self.recon_dropped = 0

    # ---- per-record encoding -------------------------------------------

    def encode_one(self, record: StateRecord) -> dict[str, Any] | None:
        """Encode one record, or return None when it cannot be represented.

        Returning None (rather than raising) is reserved for the one case the
        caller cannot predict in advance: prompt + draft, or prompt + repair,
        exceeding `max_length`. The reason is returned so it can be counted.
        """
        if not record.has_target:
            raise ValueError(
                f"{record.state_id}: no accepted repair; filter on has_target "
                "and record the skip reason before collating."
            )

        view = record.student_view()
        prompt_ids = self.tokenizer(
            view["prompt"], add_special_tokens=False
        )["input_ids"]

        synthetic = (record.provenance or {}).get("synthetic_plan")
        if synthetic is not None:
            # Synthetic-State arm: the plan is not *derived* from an alignment,
            # it IS the ground truth -- the corruption that produced the source
            # state defines exactly which positions were masked and where
            # tokens were dropped. Re-aligning with Myers would replace that
            # ground truth with an approximation of it.
            item = self._encode_synthetic(record, prompt_ids, synthetic)
            if item is None:
                return None
            return item

        if self.alignment_mode == "ast_hybrid":
            plan: EditPlan = align_texts(
                view["student_draft"], record.accepted_repair, self.tokenizer
            )
        else:
            from ..editing.align_lcs import align_texts_mode
            plan = align_texts_mode(self.alignment_mode, view["student_draft"], record.accepted_repair, self.tokenizer)

        if self.verify:
            state = corrupted_state_for_plan(plan, mask_id=self.mask_id)
            verify_reconstructable(plan, state)

        n_prompt = len(prompt_ids)
        if n_prompt + plan.n_draft > self.max_length:
            return None
        if n_prompt + len(plan.target_ids) > self.max_length:
            return None

        override = self._recon_frozen(record.state_id, len(plan.target_ids),
                                      [t for _, t in plan.keep_pairs])
        if override is DROP_ROW:
            return None

        return {
            "state_id": record.state_id,
            "task_id": record.task_id,
            "prompt_ids": prompt_ids,
            "draft_ids": list(plan.draft_ids),
            "repair_ids": list(plan.target_ids),
            "token_actions": plan.token_actions,
            "gap_actions": plan.gap_actions,
            "keep_pairs": plan.keep_pairs,
            "frozen_override": override,
            "is_stop": plan.is_stop,
        }

    def _recon_frozen(self, state_id, n_repair, keep_targets):
        """Repair-relative indices to freeze, None under the edit arm, or DROP_ROW.

        Returns the COMPLEMENT of the reconstruction set, so a row whose true editable set is empty
        (all-KEEP STOP rows) stays all-frozen under every arm, exactly as the plan requires."""
        if self.recon_region == "edit":
            return None
        true_editable = sorted(set(range(n_repair)) - set(keep_targets))
        if self.recon_region == "random":
            from ..editing.recon_region import random_editable
            placed, stat = random_editable(n_repair, true_editable, state_id or "", self.recon_seed)
        else:
            from ..editing.recon_region import budget_editable
            side = "inside" if self.recon_region == "budget_inside" else "outside"
            placed, stat = budget_editable(n_repair, true_editable, self.recon_budget, side,
                                           state_id or "", self.recon_seed)
            if placed is None:
                # dropped identically under both budget arms: the decision depends only on the row's shape
                self.recon_dropped += 1
                stat["state_id"] = state_id
                self.recon_stats.append(stat)
                return DROP_ROW
        stat["state_id"] = state_id
        self.recon_stats.append(stat)
        return sorted(set(range(n_repair)) - set(placed))

    def _encode_synthetic(self, record, prompt_ids, plan):
        """Encode a stored synthetic plan, verifying its own invariants.

        KEEP tokens must literally equal the target token they map to -- the
        corruption never rewrites a kept token, so a mismatch means the stored
        plan is corrupt, and that is a raise, not a skip.
        """
        draft_ids = list(plan["draft_ids"])
        target_ids = list(plan["target_ids"])
        token_actions = list(plan["token_actions"])
        gap_actions = list(plan["gap_actions"])
        kept_pos = list(plan["kept_target_positions"])
        if len(token_actions) != len(draft_ids) or len(gap_actions) != len(draft_ids) + 1:
            raise ValueError(f"{record.state_id}: malformed synthetic plan shape")
        if len(kept_pos) != len(draft_ids):
            raise ValueError(
                f"{record.state_id}: kept positions ({len(kept_pos)}) must map "
                f"1:1 onto draft tokens ({len(draft_ids)})"
            )
        keep_pairs = []
        for j, (tok, action) in enumerate(zip(draft_ids, token_actions)):
            target_pos = kept_pos[j]
            if action == 0:  # KEEP
                if target_ids[target_pos] != tok:
                    raise ValueError(
                        f"{record.state_id}: KEEP token {j} != target token "
                        f"{target_pos}; stored synthetic plan is corrupt"
                    )
                keep_pairs.append((j, target_pos))
            elif tok != self.mask_id:
                raise ValueError(
                    f"{record.state_id}: REMASK draft token {j} must be the "
                    "mask id in a synthetic state"
                )
        n_prompt = len(prompt_ids)
        if n_prompt + len(draft_ids) > self.max_length:
            return None
        if n_prompt + len(target_ids) > self.max_length:
            return None
        return {
            "state_id": record.state_id,
            "task_id": record.task_id,
            "prompt_ids": prompt_ids,
            "draft_ids": draft_ids,
            "repair_ids": target_ids,
            "token_actions": token_actions,
            "gap_actions": gap_actions,
            "keep_pairs": keep_pairs,
            "is_stop": False,
        }

    # ---- batching ------------------------------------------------------

    def collate(self, records: Sequence[StateRecord]) -> tuple[VEDIBatch, list[str]]:
        """Returns the batch plus the ids of records that did not fit."""
        encoded, dropped = [], []
        for record in records:
            item = self.encode_one(record)
            if item is None:
                dropped.append(record.state_id)
            else:
                encoded.append(item)
        return self.collate_encoded(encoded), dropped

    def collate_encoded(self, encoded: Sequence[dict]) -> VEDIBatch:
        """Batch pre-encoded items. Encoding (tokenize + align) is the
        expensive CPU half; batching is cheap tensor padding. Splitting them
        lets a trainer encode the corpus once at startup and keep the GPU fed
        with back-to-back tensor work -- inline per-step alignment measured out
        at 19% GPU utilization."""
        if not encoded:
            raise ValueError("no record in this batch fits max_length")

        selector_len = max(len(e["prompt_ids"]) + len(e["draft_ids"]) for e in encoded)
        repair_len = max(len(e["prompt_ids"]) + len(e["repair_ids"]) for e in encoded)
        batch = len(encoded)

        selector_ids = torch.full((batch, selector_len), self.pad_id, dtype=torch.long)
        selector_attn = torch.zeros((batch, selector_len), dtype=torch.bool)
        response_mask = torch.zeros((batch, selector_len), dtype=torch.bool)
        token_targets = torch.zeros((batch, selector_len), dtype=torch.long)
        token_valid = torch.zeros((batch, selector_len), dtype=torch.bool)
        gap_targets = torch.zeros((batch, selector_len + 1), dtype=torch.long)
        gap_valid = torch.zeros((batch, selector_len + 1), dtype=torch.bool)

        repair_ids = torch.full((batch, repair_len), self.pad_id, dtype=torch.long)
        repair_attn = torch.zeros((batch, repair_len), dtype=torch.bool)
        frozen = torch.zeros((batch, repair_len), dtype=torch.bool)
        prompt_prefix = torch.zeros((batch, repair_len), dtype=torch.bool)
        is_stop = torch.zeros(batch, dtype=torch.bool)

        for row, item in enumerate(encoded):
            n_prompt = len(item["prompt_ids"])
            draft = item["draft_ids"]
            repair = item["repair_ids"]

            # selector side: prompt then draft
            sequence = item["prompt_ids"] + draft
            selector_ids[row, : len(sequence)] = torch.tensor(sequence)
            selector_attn[row, : len(sequence)] = True
            response_mask[row, n_prompt : n_prompt + len(draft)] = True

            # Edit labels live in response coordinates; place them at the
            # response offset so the selector's per-position logits line up.
            if draft:
                token_targets[row, n_prompt : n_prompt + len(draft)] = torch.tensor(
                    item["token_actions"], dtype=torch.long
                )
                token_valid[row, n_prompt : n_prompt + len(draft)] = True
            # gap g of the response is the gap before response token g, which is
            # selector gap index (n_prompt + g).
            gaps = item["gap_actions"]
            gap_targets[row, n_prompt : n_prompt + len(gaps)] = torch.tensor(
                gaps, dtype=torch.long
            )
            gap_valid[row, n_prompt : n_prompt + len(gaps)] = True

            # target side: prompt then repair
            target_sequence = item["prompt_ids"] + repair
            repair_ids[row, : len(target_sequence)] = torch.tensor(target_sequence)
            repair_attn[row, : len(target_sequence)] = True
            prompt_prefix[row, :n_prompt] = True
            frozen[row, :n_prompt] = True
            override = item.get("frozen_override")
            if override is None:
                # KEEP tokens are frozen in *repair* coordinates.
                for _, target_index in item["keep_pairs"]:
                    frozen[row, n_prompt + target_index] = True
            else:
                # Relocated reconstruction region: freeze everything outside the target spans.
                for target_index in override:
                    frozen[row, n_prompt + target_index] = True

            is_stop[row] = bool(item["is_stop"])

        result = VEDIBatch(
            selector_input_ids=selector_ids,
            selector_attention_mask=selector_attn,
            selector_response_mask=response_mask,
            token_targets=token_targets,
            token_valid=token_valid,
            gap_targets=gap_targets,
            gap_valid=gap_valid,
            repair_ids=repair_ids,
            repair_attention_mask=repair_attn,
            frozen_mask=frozen,
            prompt_prefix_mask=prompt_prefix,
            state_ids=[e["state_id"] for e in encoded],
            task_ids=[e["task_id"] for e in encoded],
            is_stop=is_stop,
        )
        assert_no_privileged_fields(
            {"state_ids": result.state_ids, "task_ids": result.task_ids},
            where="VEDICollator.collate",
        )
        return result


__all__ = ["VEDIBatch", "VEDICollator"]
