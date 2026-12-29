"""Reference ProSeCo baseline: self-prediction correction on top of masked SFT (Section 4.2, Appendix A.4).

Follows ProSeCo (Schiff et al., 2026): runs the denoiser once, feeds its argmax
predictions back as input to a second pass with tied weights (detached hand-off),
and adds the correction loss with weight 1.0.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------------------- DreamOn


@dataclass
class DreamOnTrace:
    """Everything the correction pass needs from the native forward, so it need not be redone."""
    t: torch.Tensor            # (B,)
    xt: torch.Tensor           # (B, L) the corrupted input the native pass saw
    attn: torch.Tensor         # (B, L) bool
    logits: torch.Tensor       # (B, L, V) already shifted, as the native loss uses them
    masked: torch.Tensor       # (B, L) bool, positions the forward process masked
    editable: torch.Tensor     # (B, L) bool, attn & ~frozen -- the response


def dreamon_recon_with_trace(
    model: nn.Module,
    x1: torch.Tensor,
    frozen: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    mask_id: int,
    t: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
    masked_head: bool = False,
    unpadded_flash: bool = False,
) -> tuple[torch.Tensor, dict, DreamOnTrace]:
    """The native DreamOn masked-reconstruction loss, plus the trace. One forward.

    Speed opt-ins (both default off = the original code below): `masked_head` applies the LM head only to the masked
    positions (the only logits the loss reads; the trace then carries no logits, so it cannot feed a correction pass),
    `unpadded_flash` passes no attention mask for a single unpadded row. Masking draws are made first and identically.
    """
    from .dreamon_objective import attention_4d, attention_arg, shift_logits

    B, L = x1.shape
    attn = attention_mask.bool()
    editable = attn & ~frozen.bool()
    if t is None:
        t = torch.rand(B, device=x1.device, generator=generator).clamp_(min=1e-3)
    t = t.to(x1.device).clamp(min=1e-3, max=1.0)
    u = torch.rand(B, L, device=x1.device, generator=generator)
    masked = editable & (u < t[:, None])
    has_edit = editable.any(dim=1)
    none_masked = has_edit & ~masked.any(dim=1)
    if none_masked.any():
        first = editable.float().argmax(dim=1)
        rows = torch.nonzero(none_masked, as_tuple=True)[0]
        masked[rows, first[rows]] = True
    xt = x1.masked_fill(masked, int(mask_id))
    if masked_head:
        # DreamModel.forward is `lm_head(model(...)[0])`; take the base hidden states and evaluate the head only where
        # the loss reads it. `masked.nonzero` enumerates positions in the same row-major order as `logits[masked]`.
        hidden = model.model(input_ids=xt, attention_mask=attention_arg(attn, unpadded_flash),
                             return_dict=True, use_cache=False).last_hidden_state
        logits = None
        n_masked = int(masked.sum())
        if n_masked == 0:
            loss = hidden.sum() * 0.0
        else:
            b_idx, p_idx = masked.nonzero(as_tuple=True)
            head = model.lm_head(hidden[b_idx, (p_idx - 1).clamp_min(0)])     # shift: i from i-1, i=0 from 0
            ce = F.cross_entropy(head.float(), x1[b_idx, p_idx], reduction="none")
            w = (1.0 / t)[b_idx]
            loss = (ce * w).sum() / float(B * L)
    else:
        out = model(input_ids=xt, attention_mask=attention_arg(attn, unpadded_flash), return_dict=True, use_cache=False)
        logits = shift_logits(out.logits)
        n_masked = int(masked.sum())
        if n_masked == 0:
            loss = logits.sum() * 0.0
        else:
            ce = F.cross_entropy(logits[masked].float(), x1[masked], reduction="none")
            w = (1.0 / t)[:, None].expand(B, L)[masked]
            loss = (ce * w).sum() / float(B * L)
    stats = {"recon/n_masked": n_masked, "recon/n_editable": int(editable.sum()),
             "recon/t_mean": float(t.mean()), "recon/n_stop_rows": int((~has_edit).sum())}
    trace = DreamOnTrace(t=t, xt=xt, attn=attn, logits=logits, masked=masked, editable=editable)
    return loss, stats, trace


def dreamon_correction_loss(
    model: nn.Module,
    trace: DreamOnTrace,
    x1: torch.Tensor,
    *,
    mask_id: int,
) -> tuple[torch.Tensor, dict]:
    """Second forward: the model's own prediction goes back in, and it is trained to fix it.

    Every valid response position is replaced, not only the ones the forward process masked — the "all-output"
    variant of Algorithm 1 — so the corrector also sees, and is trained to keep, the tokens the first pass got
    right. Prompt and padding keep their original values.
    """
    from .dreamon_objective import attention_4d, shift_logits

    B, L = x1.shape
    resp = trace.editable
    if int(resp.sum()) == 0:
        # Graph-safe zero: a batch of STOP rows has no response to correct.
        return trace.logits.sum() * 0.0, {"corr/n_targets": 0, "corr/n_wrong": 0, "corr/n_right": 0}

    # MASK is not a legal prediction, so it must not win the argmax; the copy keeps the native logits intact.
    logits1 = trace.logits.detach().clone()
    logits1[:, :, int(mask_id)] = float("-inf")
    pred1 = logits1.argmax(dim=-1)                       # (B, L), detached by construction

    corrector_input = trace.xt.clone()
    corrector_input[resp] = pred1[resp]

    out2 = model(input_ids=corrector_input, attention_mask=attention_4d(trace.attn),
                 return_dict=True, use_cache=False)
    logits2 = shift_logits(out2.logits)
    ce = F.cross_entropy(logits2[resp].float(), x1[resp], reduction="none")
    w = (1.0 / trace.t)[:, None].expand(B, L)[resp]
    loss = (ce * w).sum() / float(B * L)

    wrong = (pred1 != x1) & resp
    stats = {"corr/n_targets": int(resp.sum()), "corr/n_wrong": int(wrong.sum()),
             "corr/n_right": int(resp.sum()) - int(wrong.sum())}
    return loss, stats


# --------------------------------------------------------------------------------------- FlexMDM


@dataclass
class FlexTrace:
    t: torch.Tensor
    xt: torch.Tensor                  # (B, Lp) packed corrupted input
    xt_attention_mask: torch.Tensor   # (B, Lp) bool
    st: torch.Tensor                  # (B, Lp) packed slot -> original index, -1 where invalid
    logits: torch.Tensor              # (B, Lp, V) raw (unshifted) logits of the native forward
    target_tokens: torch.Tensor       # (B, Lp) gathered_unmasked(x1, st)
    unmask_weight: torch.Tensor       # (B, Lp)
    scale_factor: float
    extras: dict = field(default_factory=dict)


def flexmdm_loss_with_trace(
    process: Any,
    model: nn.Module,
    x1: torch.Tensor,
    mask: torch.Tensor,
    attention_mask: torch.Tensor,
    t: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, FlexTrace]:
    """The native FlexMDM unmask + insertion losses, plus the trace. One forward.

    A line-for-line re-expression of `FlexMDMProcess.loss` — same corruption call, same weights, same
    `B * scale_factor` normalisation — so that `coeff == 0` reproduces the original exactly.
    """
    from flexmdm.trainer import poisson_loss, sample_linear_time

    if t is None:
        t = sample_linear_time(x1.shape[0], device=x1.device, dtype=torch.float32, eps=process.eps)
    else:
        t = t.to(device=x1.device, dtype=torch.float32)

    (xt, xt_attention_mask, st, x1p, masked_indices, gaps, insertion_mask) = process.flexmdm_process(
        x1, t, mask, attention_mask)

    out = model(xt, t, attention_mask=xt_attention_mask)
    scale_factor = x1p.shape[0] * process.scale_factor
    if isinstance(out, dict):
        logits = out["logits"]; log_length_pred = out.get("log_length", None)
    else:
        logits = out; log_length_pred = None

    insertion_weight_t, unmasking_weight_t = process.elbo_weights(t)
    unmasking_weight = unmasking_weight_t[:, None].expand_as(masked_indices)
    insertion_weight = insertion_weight_t[:, None].expand_as(insertion_mask)

    unmask_pred = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
    target_tokens = process.gathered_unmasked(x1p, st)
    unmask_loss = (unmasking_weight[masked_indices] * F.cross_entropy(
        unmask_pred[masked_indices], target_tokens[masked_indices], reduction="none")).sum() / scale_factor

    if log_length_pred is not None:
        insertion_loss = (insertion_weight[insertion_mask].float() * poisson_loss(
            gaps[insertion_mask], log_length_pred[insertion_mask])).sum() / scale_factor
    else:
        insertion_loss = logits.new_zeros(())

    trace = FlexTrace(t=t, xt=xt, xt_attention_mask=xt_attention_mask.bool(), st=st, logits=logits,
                      target_tokens=target_tokens, unmask_weight=unmasking_weight,
                      scale_factor=float(scale_factor),
                      extras={"masked_indices": masked_indices, "n_masked": int(masked_indices.sum())})
    return unmask_loss, insertion_loss, trace


def flexmdm_correction_loss(
    model: nn.Module,
    process: Any,
    trace: FlexTrace,
    fixed: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    """Second forward over the RETAINED coordinates.

    `st` maps each packed slot back to a position of the original target and is -1 where the slot is padding, so
    it is never used as an index without being masked first. Positions the forward process deleted are simply
    absent from the packed canvas: they carry no correction term here and remain the insertion head's
    responsibility. The corrector therefore learns to reach an intermediate retained state, not a finished
    program — `corr/coverage` is the fraction of the response that state covers.

    No Poisson term is attached to the second forward: no new gap targets are defined for the corrected input,
    so the only length supervision is the one the native pass already produced.
    """
    valid = trace.xt_attention_mask & (trace.st >= 0)
    idx = trace.st.clamp_min(0)
    fixed_packed = torch.gather(fixed.bool(), 1, idx) & valid
    resp = valid & ~fixed_packed
    n = int(resp.sum())
    if n == 0:
        return trace.logits.sum() * 0.0, {"corr/n_targets": 0, "corr/n_wrong": 0,
                                          "corr/n_right": 0,
                                          "corr/n_response_total": int((~fixed.bool()).sum())}

    logits1 = trace.logits.detach().clone()
    logits1[:, :, int(process.mask_id)] = float("-inf")
    pred1 = torch.cat([logits1[:, :1], logits1[:, :-1]], dim=1).argmax(dim=-1)   # same shift as the native loss

    corrector_input = trace.xt.clone()
    corrector_input[resp] = pred1[resp]

    out2 = model(corrector_input, trace.t, attention_mask=trace.xt_attention_mask)
    logits2 = out2["logits"] if isinstance(out2, dict) else out2
    pred2 = torch.cat([logits2[:, :1], logits2[:, :-1]], dim=1)

    ce = F.cross_entropy(pred2[resp].float(), trace.target_tokens[resp], reduction="none")
    loss = (trace.unmask_weight[resp] * ce).sum() / trace.scale_factor

    wrong = (pred1 != trace.target_tokens) & resp
    n_response_original = int((~fixed.bool()).sum())
    # Ratios are derived at report time from these two counters. A float accumulated across steps would be
    # meaningless, and a per-step ratio dropped by an int-only accumulator would read as zero.
    stats = {"corr/n_targets": n, "corr/n_wrong": int(wrong.sum()), "corr/n_right": n - int(wrong.sum()),
             "corr/n_response_total": n_response_original}
    return loss, stats
