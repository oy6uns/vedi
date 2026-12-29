"""VEDI transition objective on DreamOn and fixed-length Dream backbones (Section 3.3, Appendix A.1, B.5).

Uses the same factorized objective as `objective.py`:
- Factor 1 (`edit_mask_nll`): EditSelector loss on hidden states of the failed draft `s`.
- Factor 2 (`dreamon_masked_recon_loss`): shifted masked-LM denoising loss with 1/t
  weighting over editable positions of the repair-length canvas `r*`, keeping prompt
  and KEEP tokens unmasked.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn

from .objective import TransitionLossOutput, edit_mask_nll


def attention_4d(attention_mask: torch.Tensor) -> torch.Tensor:
    """(B, L) bool -> (B, 1, L, L) bool, key AND query valid -- the form
    DreamOn's generation loop builds and DreamBaseModel forwards to its layers
    unchanged (it performs no 2D->4D conversion itself)."""
    a = attention_mask.bool()
    return a[:, None, None, :] & a[:, None, :, None]


def attention_arg(attention_mask: torch.Tensor, unpadded_flash: bool = False) -> Optional[torch.Tensor]:
    """`attention_4d(mask)`, or None when the batch is one unpadded row (enables Flash SDPA)."""
    if unpadded_flash and attention_mask.shape[0] == 1 and bool(attention_mask.all()):
        return None
    return attention_4d(attention_mask)


def encode_draft_dreamon(model: nn.Module, input_ids: torch.Tensor,
                         attention_mask: torch.Tensor, *, unpadded_flash: bool = False) -> torch.Tensor:
    """Last hidden states of the draft (B, L, H) from the DreamOn base model.

    No time conditioning exists in DreamOn (no AdaLN), so unlike the FlexMDM
    `encode_draft` there is no `_temb` to pin. Runs uncheckpointed for the same
    reason as the FlexMDM path (the recon forward may run checkpointed; mixing
    a checkpointed segment here produced CheckpointErrors on FlexMDM).
    """
    base = model.model  # DreamBaseModel
    was_ckpt = getattr(base, "gradient_checkpointing", False)
    if was_ckpt and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    try:
        out = base(input_ids=input_ids, attention_mask=attention_arg(attention_mask, unpadded_flash),
                   return_dict=True, use_cache=False)
    finally:
        if was_ckpt and hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})
    return out.last_hidden_state


def shift_logits(logits: torch.Tensor) -> torch.Tensor:
    """DreamOn convention: position i is predicted from logits at i-1."""
    return torch.cat([logits[:, :1], logits[:, :-1]], dim=1)


def dreamon_masked_recon_loss(
    model: nn.Module,
    x1: torch.Tensor,             # (B, L) clean target (prompt + repair) in repair coordinates
    frozen: torch.Tensor,         # (B, L) bool: prompt ∪ KEEP -- never corrupted
    attention_mask: torch.Tensor, # (B, L) bool
    *,
    mask_id: int,
    t: Optional[torch.Tensor] = None,   # (B,) in (0, 1]; sampled if None
    generator: Optional[torch.Generator] = None,
    masked_head: bool = False,
    unpadded_flash: bool = False,
) -> tuple[torch.Tensor, dict]:
    """-log P(r | frozen context) under Dream's masked-LM ELBO (1/t weighted).

    The body lives in `proseco.dreamon_recon_with_trace`, which returns this loss unchanged plus the tensors a
    correction pass needs. Keeping one implementation means a ProSeCo correction arm and every existing SFT arm
    cannot drift apart in the forward process, the masking RNG, or the normalisation.
    """
    from .proseco import dreamon_recon_with_trace

    loss, stats, _ = dreamon_recon_with_trace(
        model, x1, frozen, attention_mask, mask_id=mask_id, t=t, generator=generator,
        masked_head=masked_head, unpadded_flash=unpadded_flash,
    )
    return loss, stats


def edit_transition_nll_dreamon(
    model: nn.Module,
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
    mask_id: int,
    selector_attention_mask: Optional[torch.Tensor] = None,
    t: Optional[torch.Tensor] = None,
    masked_head: bool = False,
    unpadded_flash: bool = False,
    mask_exclude_ops: Optional[frozenset] = None,
    mask_op_stats: bool = False,
) -> TransitionLossOutput:
    """Two factors, summed with no coefficient. Same output schema as the
    FlexMDM `edit_transition_nll` (insertion_loss reported as 0).

    `mask_exclude_ops` / `mask_op_stats` go to `edit_mask_nll` (operation ablation of the selector factor and
    its per-operation diagnostics). The reconstruction factor never sees them. Both off = the original call."""
    selector_out = selector(selector_hidden, selector_attention_mask)
    if mask_exclude_ops or mask_op_stats:
        mask_out = edit_mask_nll(
            selector_out["token_logits"], selector_out["gap_logits"],
            token_targets, gap_targets, token_valid, gap_valid,
            exclude_ops=mask_exclude_ops, op_stats=mask_op_stats,
        )
    else:
        mask_out = edit_mask_nll(
            selector_out["token_logits"], selector_out["gap_logits"],
            token_targets, gap_targets, token_valid, gap_valid,
        )
    recon_loss, rstats = dreamon_masked_recon_loss(
        model, repair_ids, frozen_mask.bool(), repair_attention_mask.bool(),
        mask_id=mask_id, t=t, masked_head=masked_head, unpadded_flash=unpadded_flash,
    )
    zero = recon_loss.detach() * 0.0
    total = mask_out.loss + recon_loss
    return TransitionLossOutput(
        total=total, mask_loss=mask_out.loss, unmask_loss=recon_loss, insertion_loss=zero,
        metrics={
            "loss/total": float(total.detach()),
            "loss/mask": float(mask_out.loss.detach()),
            "loss/mask_edited": float(mask_out.edited_nll),
            "loss/mask_kept": float(mask_out.kept_nll),
            "loss/unmask": float(recon_loss.detach()),
            "loss/insertion": 0.0,
            "stats/mean_edited_positions": float(mask_out.n_edited.float().mean()),
            "stats/mean_kept_positions": float(mask_out.n_kept.float().mean()),
            **{k: float(v) for k, v in rstats.items()},
            **(mask_out.op_stats or {}),
        },
    )


__all__ = ["attention_4d", "attention_arg", "encode_draft_dreamon", "shift_logits",
           "dreamon_masked_recon_loss", "edit_transition_nll_dreamon"]
