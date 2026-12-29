"""The joint VEDI edit-transition objective (Section 3.3).

VEDI factorizes the edit-transition likelihood as:

    P_theta,phi(m*, r* | x, s) = P_theta,phi(m* | x, s) * P_theta(r* | x, s, m*)

giving two losses summed with unit weight:

1. **Edit selection** (`edit_mask_nll`): per-token (KEEP/REMASK/DELETE) and
   per-gap (NO_INSERT/INSERT_MASK) cross-entropy, group-normalized over edited
   decisions S+ and preserved decisions S- so abundant KEEP labels do not drown
   out the edit signal (Equation 3).

2. **Local reconstruction** (`VEDIEditProcess`): FlexMDM's native insertion and
   unmasking ELBO applied to the selected repair `r*` with prompt and KEEP
   positions frozen (Equation 4, Appendix A.1). `VEDIEditProcess` overrides
   `FlexMDMProcess.gaps_and_masks` so the insertion boundary tracks the true
   prompt prefix rather than `|prompt ∪ KEEP|`.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..editing.labels import GapAction, TokenAction

_FLEXMDM_ROOT = (
    Path(__file__).resolve().parents[3] / "third_party" / "genuine-any-order" / "FlexMDM"
)
if _FLEXMDM_ROOT.is_dir() and str(_FLEXMDM_ROOT) not in sys.path:
    sys.path.insert(0, str(_FLEXMDM_ROOT))

try:
    from flexmdm.trainer import FlexMDMProcess as _FlexMDMProcess  # noqa: E402
except ImportError:  # Allow CPU tests / DreamOn / fixed-length use without FlexMDM installed
    _FlexMDMProcess = object  # type: ignore[assignment,misc]


class VEDIEditProcess(_FlexMDMProcess):  # type: ignore[misc]
    """`FlexMDMProcess` with a fixed mask that need not be a contiguous prefix.

    Call `set_prompt_prefix_mask` with the true prompt mask before `loss`; the
    fixed mask passed as `loss`'s `mask` argument is then free to include
    scattered KEEP positions without corrupting the insertion supervision.
    """

    def __init__(self, *args: Any, **kwargs: Any):
        if _FlexMDMProcess is object:
            raise ImportError(
                "FlexMDM (`flexmdm`) is required for VEDIEditProcess. "
                "See third_party/README.md for setup instructions."
            )
        super().__init__(*args, **kwargs)
        self._prompt_prefix_mask: torch.Tensor | None = None

    def set_prompt_prefix_mask(self, prompt_prefix_mask: torch.Tensor) -> None:
        self._prompt_prefix_mask = prompt_prefix_mask.bool()

    def gaps_and_masks(
        self,
        x1: torch.Tensor,
        st: torch.Tensor,
        prompt_mask: torch.BoolTensor,
        x1_attention_mask: torch.BoolTensor,
        xt_attention_mask: torch.BoolTensor,
    ):
        """Same as upstream, but the insertion boundary is the prompt prefix."""
        boundary = self._prompt_prefix_mask
        if boundary is None:
            raise RuntimeError(
                "VEDIEditProcess.set_prompt_prefix_mask must be called before "
                "loss(); without it the insertion boundary would be derived "
                "from |prompt ∪ KEEP|, which is not a position."
            )
        if boundary.shape != prompt_mask.shape:
            raise ValueError(
                f"prompt prefix mask {tuple(boundary.shape)} does not match "
                f"the fixed mask {tuple(prompt_mask.shape)}"
            )
        return super().gaps_and_masks(
            x1, st, boundary, x1_attention_mask, xt_attention_mask
        )


# --------------------------------------------------------------------------
# first factor: the sparse edit-mask NLL
# --------------------------------------------------------------------------


@dataclass
class MaskLossOutput:
    loss: torch.Tensor
    edited_nll: torch.Tensor
    kept_nll: torch.Tensor
    n_edited: torch.Tensor
    n_kept: torch.Tensor
    # Per-operation diagnostics (counts and each operation's share of the edited term,
    # measured before any exclusion). None unless `edit_mask_nll(..., op_stats=True)`.
    op_stats: dict | None = None


# Operation names for label-exclusion ablations (Table 2).
SELECTOR_OPS = ("insert", "delete", "remask")


def _grouped_state_means(
    nll: torch.Tensor,
    valid: torch.Tensor,
    edited: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-example means of `nll` over edited and kept positions.

    Returns `(edited_mean, kept_mean, n_edited, n_kept)`, each `(B,)`. An
    example with no edited positions -- a STOP state -- contributes 0 to the
    edited term rather than a NaN, and its count is reported so the caller can
    average over the examples that actually have such positions.
    """
    edited_valid = valid & edited
    kept_valid = valid & ~edited
    n_edited = edited_valid.sum(dim=1)
    n_kept = kept_valid.sum(dim=1)
    edited_sum = (nll * edited_valid).sum(dim=1)
    kept_sum = (nll * kept_valid).sum(dim=1)
    edited_mean = edited_sum / n_edited.clamp(min=1)
    kept_mean = kept_sum / n_kept.clamp(min=1)
    return edited_mean, kept_mean, n_edited, n_kept


def edit_mask_nll(
    token_logits: torch.Tensor,
    gap_logits: torch.Tensor,
    token_targets: torch.Tensor,
    gap_targets: torch.Tensor,
    token_valid: torch.Tensor,
    gap_valid: torch.Tensor,
    *,
    exclude_ops: frozenset[str] | None = None,
    op_stats: bool = False,
) -> MaskLossOutput:
    """`-log P_theta,phi(m* | x, s)` with group normalization over edited and kept positions (Equation 3).

    Token and gap positions are pooled into the same edited/kept partition.
    Shapes: `token_*` are `(B, L)` / `(B, L, 3)`, `gap_*` are `(B, L+1)` /
    `(B, L+1, 2)`. All averages are per example, then averaged over the batch.

    When `exclude_ops` (a subset of `SELECTOR_OPS`) is specified, the cross-entropy
    at valid positions whose gold label is an excluded operation is set to 0 while
    holding the labels, edited/kept partition, denominators |S+| and |S-|, and
    averaged example sets fixed (Table 2 edit-label ablations).
    """
    exclude_ops = frozenset(exclude_ops or ())
    unknown = exclude_ops - set(SELECTOR_OPS)
    if unknown:
        raise ValueError(f"unknown selector operation(s) {sorted(unknown)}; choose from {SELECTOR_OPS}")
    token_nll = F.cross_entropy(
        token_logits.reshape(-1, token_logits.shape[-1]).float(),
        token_targets.reshape(-1),
        reduction="none",
    ).view_as(token_targets)
    gap_nll = F.cross_entropy(
        gap_logits.reshape(-1, gap_logits.shape[-1]).float(),
        gap_targets.reshape(-1),
        reduction="none",
    ).view_as(gap_targets)

    token_valid = token_valid.bool()
    gap_valid = gap_valid.bool()
    token_edited = token_targets != int(TokenAction.KEEP)
    gap_edited = gap_targets != int(GapAction.NO_INSERT)

    nll = torch.cat([token_nll, gap_nll], dim=1)
    valid = torch.cat([token_valid, gap_valid], dim=1)
    edited = torch.cat([token_edited, gap_edited], dim=1)

    excluded = None
    if exclude_ops:
        zt, zg = torch.zeros_like(token_valid), torch.zeros_like(gap_valid)
        ex_tok = ((token_targets == int(TokenAction.REMASK)) if "remask" in exclude_ops else zt) \
            | ((token_targets == int(TokenAction.DELETE)) if "delete" in exclude_ops else zt)
        ex_gap = (gap_targets == int(GapAction.INSERT_MASK)) if "insert" in exclude_ops else zg
        excluded = torch.cat([ex_tok, ex_gap], dim=1) & valid & edited
        # masked_fill: the excluded positions carry neither loss nor gradient; the partition (hence |E|, |K|) is
        # computed from the unchanged labels below.
        nll_used = nll.masked_fill(excluded, 0.0)
    else:
        nll_used = nll

    edited_mean, kept_mean, n_edited, n_kept = _grouped_state_means(
        nll_used, valid, edited
    )

    # Average each term over the examples that have such positions, so a batch
    # of mostly-STOP states does not shrink the edited term toward zero.
    has_edited = (n_edited > 0).float()
    has_kept = (n_kept > 0).float()
    edited_term = (edited_mean * has_edited).sum() / has_edited.sum().clamp(min=1)
    kept_term = (kept_mean * has_kept).sum() / has_kept.sum().clamp(min=1)

    stats = None
    if op_stats:
        stats = _op_stats(nll.detach(), valid, edited, n_edited, has_edited, token_targets, gap_targets,
                          token_valid.shape[1], excluded)

    return MaskLossOutput(
        loss=edited_term + kept_term,
        edited_nll=edited_term.detach(),
        kept_nll=kept_term.detach(),
        n_edited=n_edited.detach(),
        n_kept=n_kept.detach(),
        op_stats=stats,
    )


@torch.no_grad()
def _op_stats(nll, valid, edited, n_edited, has_edited, token_targets, gap_targets, n_tok, excluded) -> dict:
    """Per-operation diagnostics on the pre-exclusion edited selector term."""
    out = {}
    denom = has_edited.sum().clamp(min=1)
    full = (((nll * (valid & edited)).sum(dim=1) / n_edited.clamp(min=1)) * has_edited).sum() / denom
    out["ops/edited_term_full"] = float(full)
    B = nll.shape[0]
    z_t = torch.zeros((B, n_tok), dtype=torch.bool, device=nll.device)
    z_g = torch.zeros((B, nll.shape[1] - n_tok), dtype=torch.bool, device=nll.device)
    masks = {
        "remask": torch.cat([token_targets == int(TokenAction.REMASK), z_g], dim=1),
        "delete": torch.cat([token_targets == int(TokenAction.DELETE), z_g], dim=1),
        "insert": torch.cat([z_t, gap_targets == int(GapAction.INSERT_MASK)], dim=1),
    }
    for op, m in masks.items():
        m = m & valid & edited
        out[f"ops/n_{op}"] = float(m.sum())
        out[f"ops/share_{op}"] = float((((nll * m).sum(dim=1) / n_edited.clamp(min=1)) * has_edited).sum() / denom)
    if excluded is not None:
        out["ops/excluded_positions"] = float(excluded.sum())
        out["ops/excluded_share"] = float((((nll * excluded).sum(dim=1) / n_edited.clamp(min=1)) * has_edited).sum() / denom)
    else:
        out["ops/excluded_positions"] = 0.0
        out["ops/excluded_share"] = 0.0
    return out


# --------------------------------------------------------------------------
# the joint objective
# --------------------------------------------------------------------------


@dataclass
class TransitionLossOutput:
    total: torch.Tensor
    mask_loss: torch.Tensor
    unmask_loss: torch.Tensor
    insertion_loss: torch.Tensor
    metrics: dict[str, float]


def edit_transition_nll(
    model: nn.Module,
    process: VEDIEditProcess,
    *,
    selector: nn.Module,
    selector_hidden: torch.Tensor,
    token_targets: torch.Tensor,
    gap_targets: torch.Tensor,
    token_valid: torch.Tensor,
    gap_valid: torch.Tensor,
    repair_ids: torch.Tensor,
    repair_attention_mask: torch.Tensor,
    frozen_mask: torch.Tensor,
    prompt_prefix_mask: torch.Tensor,
    selector_attention_mask: torch.Tensor | None = None,
    t: torch.Tensor | None = None,
    mask_exclude_ops: frozenset[str] | None = None,
    mask_op_stats: bool = False,
) -> TransitionLossOutput:
    """Joint VEDI loss on FlexMDM: `L_select + L_local` (Equation 5).

    Args:
        model: FlexMDM wrapper (backbone + insertion head).
        process: `VEDIEditProcess` for local reconstruction.
        selector: `EditSelector` head.
        selector_hidden: `(B, L_s, H)` hidden states of the failed draft `s`.
        repair_ids / repair_attention_mask: selected repair `r*`.
        frozen_mask: prompt ∪ KEEP positions in `r*` coordinates (never corrupted).
        prompt_prefix_mask: prompt-only mask in `r*` coordinates.
        mask_exclude_ops: optional subset of `SELECTOR_OPS` to exclude from selector CE (Table 2).
        mask_op_stats: log per-operation selector diagnostics.
    """
    selector_out = selector(selector_hidden, selector_attention_mask)
    if mask_exclude_ops or mask_op_stats:
        mask_out = edit_mask_nll(
            selector_out["token_logits"],
            selector_out["gap_logits"],
            token_targets,
            gap_targets,
            token_valid,
            gap_valid,
            exclude_ops=mask_exclude_ops,
            op_stats=mask_op_stats,
        )
    else:
        mask_out = edit_mask_nll(
            selector_out["token_logits"],
            selector_out["gap_logits"],
            token_targets,
            gap_targets,
            token_valid,
            gap_valid,
        )

    process.set_prompt_prefix_mask(prompt_prefix_mask)
    unmask_loss, insertion_loss = process.loss(
        model,
        repair_ids,
        frozen_mask.bool(),
        repair_attention_mask.bool(),
        t=t,
    )

    total = mask_out.loss + unmask_loss + insertion_loss
    return TransitionLossOutput(
        total=total,
        mask_loss=mask_out.loss,
        unmask_loss=unmask_loss,
        insertion_loss=insertion_loss,
        metrics={
            "loss/total": float(total.detach()),
            "loss/mask": float(mask_out.loss.detach()),
            "loss/mask_edited": float(mask_out.edited_nll),
            "loss/mask_kept": float(mask_out.kept_nll),
            "loss/unmask": float(unmask_loss.detach()),
            "loss/insertion": float(insertion_loss.detach()),
            "stats/mean_edited_positions": float(
                mask_out.n_edited.float().mean()
            ),
            "stats/mean_kept_positions": float(mask_out.n_kept.float().mean()),
            **(mask_out.op_stats or {}),
        },
    )


__all__ = [
    "MaskLossOutput",
    "SELECTOR_OPS",
    "TransitionLossOutput",
    "VEDIEditProcess",
    "edit_mask_nll",
    "edit_transition_nll",
]
