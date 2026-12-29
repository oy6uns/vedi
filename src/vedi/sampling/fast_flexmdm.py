"""Opt-in faster FlexMDM sampling (`upstream`, `vec_cap`, `crop`, `fast`).

- `upstream`: upstream FlexMDM sampler unchanged.
- `vec_cap`: vectorized insertion capacity cap (bit-exact with `upstream`).
- `crop`: restricts backbone forward to the active prefix (bucketed).
- `fast`: applies LM head and sampling only at masked positions.
"""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Any, Iterator, Optional

import torch
import torch.nn.functional as F

_FLEXMDM_ROOT = (
    Path(__file__).resolve().parents[3] / "third_party" / "genuine-any-order" / "FlexMDM"
)
if str(_FLEXMDM_ROOT) not in sys.path:
    sys.path.insert(0, str(_FLEXMDM_ROOT))

from flexmdm import inference as _inf  # noqa: E402
from flexmdm.schedules import schedule_hazard_rate  # noqa: E402

LEVELS = ("upstream", "vec_cap", "crop", "fast")
BIT_EXACT_LEVELS = ("upstream", "vec_cap")
DEFAULT_BUCKET = 32
#: Fill value for log-length predictions at cropped-away pad positions. They
#: are masked out of every insertion decision; the value only has to be finite.
_PAD_LOG_LENGTH = -15.0
_UPSTREAM_CAP = _inf._cap_insertions_to_capacity


def cap_insertions_vectorized(insertions: torch.Tensor, capacity: torch.Tensor) -> torch.Tensor:
    """`_cap_insertions_to_capacity` without per-element `.item()` syncs.

    Upstream walks each row left to right, granting min(request, remaining).
    The running grant total is therefore min(capacity, prefix sum of requests),
    so gap i receives min(request_i, max(0, capacity - requests before i)).
    """
    cap = capacity.clamp_min(0).view(-1, 1).to(insertions.dtype)
    before = insertions.cumsum(dim=1) - insertions
    return torch.minimum(insertions, (cap - before).clamp_min(0))


@contextlib.contextmanager
def vectorized_cap() -> Iterator[None]:
    """Route upstream's insertion step through the vectorized cap."""
    saved = _inf._cap_insertions_to_capacity
    _inf._cap_insertions_to_capacity = cap_insertions_vectorized
    try:
        yield
    finally:
        _inf._cap_insertions_to_capacity = saved


def _cropped_width(attention_mask: torch.Tensor, bucket: int) -> int:
    width = attention_mask.shape[1]
    active = int(attention_mask.sum(dim=1).max().item())
    return min(width, -(-active // bucket) * bucket)


class CroppedForward(torch.nn.Module):
    """FlexMDM forward over the active prefix only, padded back to the buffer.

    Valid because the buffer is right-padded, positions are `arange`, and pad
    keys are masked: the active tokens' outputs do not depend on the pad tail.
    """

    def __init__(self, model: torch.nn.Module, bucket: int = DEFAULT_BUCKET):
        super().__init__()
        self.model = model
        self.bucket = int(bucket)

    def forward(self, input_ids, timesteps, attention_mask=None, **kwargs):
        if attention_mask is None:
            return self.model(input_ids, timesteps, **kwargs)
        batch, width = input_ids.shape
        cropped = _cropped_width(attention_mask, self.bucket)
        out = self.model(input_ids[:, :cropped], timesteps,
                         attention_mask=attention_mask[:, :cropped], **kwargs)
        if cropped == width:
            return out
        logits = out["logits"].new_zeros((batch, width, out["logits"].shape[-1]))
        logits[:, :cropped] = out["logits"]
        log_length = out["log_length"].new_full((batch, width), _PAD_LOG_LENGTH)
        log_length[:, :cropped] = out["log_length"]
        return {"logits": logits, "log_length": log_length}


def hidden_and_log_length(model, input_ids, timesteps, attention_mask):
    """`FlexMDM.forward` up to the last hidden state, without the LM head."""
    temb = model.timestep_embedding(timesteps.to(input_ids.device))
    device, dtype = model._module_weight_device_dtype(
        model.time_mlp, default_device=input_ids.device, default_dtype=temb.dtype)
    model._temb = model.time_mlp(temb.to(device=device, dtype=dtype))
    outputs = model.backbone.model(
        input_ids=input_ids,
        attention_mask=attention_mask.bool()[:, None, None, :],
        return_dict=True,
    )
    hidden = (outputs.last_hidden_state if hasattr(outputs, "last_hidden_state")
              else outputs[0])
    return hidden, model.insertion_head(hidden)


def _confidence(logits: torch.Tensor, *, temperature: float, method: str):
    """`_sample_x0_and_confidence` on a (N, V) subset of positions."""
    sampled = _inf.gumbel_sample(logits, temperature=temperature)
    probs = F.softmax(logits.float(), dim=-1)
    if method in {"top_k", "top_k_probability"}:
        return sampled, probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
    if method == "entropy":
        return sampled, (probs * probs.clamp_min(1e-30).log()).sum(dim=-1)
    raise ValueError(f"fast sampler does not support confidence_method={method!r}")


@torch.no_grad()
def fast_flexmdm_generate(
    model: torch.nn.Module,
    steps: int,
    input_ids: torch.Tensor,
    mask_id: int,
    pad_id: int,
    attention_mask: Optional[torch.Tensor] = None,
    prompt_mask: Optional[torch.Tensor] = None,
    temperature: float = 0.0,
    confidence_method: str = "top_k",
    trace: bool = False,
    tokenizer: Optional[Any] = None,
    eps: float = 1e-6,
    insertion_schedule: str = "linear",
    unmasking_schedule: str = "linear",
    insertion_exponent: Optional[float] = None,
    unmasking_exponent: Optional[float] = None,
    insertion_params=None,
    unmasking_params=None,
    train_insertion_schedule: Optional[str] = None,
    train_insertion_exponent: Optional[float] = None,
    train_insertion_params=None,
    insertion_count_sampler: str = _inf.POISSON_INSERTION_COUNT_SAMPLER,
    insertion_temperature: float = 1.0,
    insertion_count_theta: float = 1.0,
    use_midpoint_hazard_rate: bool = False,
    force_unmask_long_segments: bool = False,
    meaningful_replace: bool = False,
    trace_callback=None,
    bucket: int = DEFAULT_BUCKET,
    **trick_settings: Any,
):
    """`flexmdm_generate` with the backbone cropped and the LM head at masked positions only.

    Same return contract as upstream (tensor, or the trace dict when `trace`).
    The unstick tricks (force_unmask / meaningful_replace), `trace_callback`
    and the `origin` unmask rule are rejected rather than silently ignored;
    the tricks' own settings are accepted because they are inert while off.
    """
    del tokenizer
    inert = {"force_unmask_min_segment_len", "force_unmask_top_k_per_position",
             "meaningful_replace_min_segment_len", "meaningful_replace_window_len",
             "meaningful_replace_min_step", "meaningful_token_mask", "trace_every"}
    unknown = sorted(set(trick_settings) - inert)
    if unknown:
        raise TypeError(f"unexpected arguments for the fast sampler: {unknown}")
    if force_unmask_long_segments or meaningful_replace or trace_callback is not None:
        raise ValueError("fast sampler does not support force_unmask_long_segments, "
                         "meaningful_replace or trace_callback")
    if confidence_method == "origin":
        raise ValueError("fast sampler does not support confidence_method='origin'")
    if steps <= 0:
        raise ValueError(f"steps must be positive, got {steps}.")
    if input_ids.eq(mask_id).any():
        raise ValueError("input_ids should not contain mask tokens initially.")
    if train_insertion_schedule is None:
        train_insertion_schedule = insertion_schedule
    if train_insertion_exponent is None and train_insertion_schedule == insertion_schedule:
        train_insertion_exponent = insertion_exponent
    if train_insertion_params is None and train_insertion_schedule == insertion_schedule:
        train_insertion_params = insertion_params

    device = input_ids.device
    xt = input_ids.clone()
    batch, width = xt.shape
    dt = 1.0 / int(steps)
    t = torch.zeros(batch, device=device, dtype=torch.float32)
    carry = torch.zeros_like(xt, dtype=torch.float32)
    attn = (_inf._infer_prompt_attention_mask(xt, pad_id=pad_id) if attention_mask is None
            else attention_mask.to(device=device).bool())
    prompt = attn.clone() if prompt_mask is None else prompt_mask.to(device=device).bool()
    prompt_len = prompt.sum(dim=1)

    history = [] if trace else None
    attention_history = [] if trace else None
    insertion_history = [] if trace else None
    inserted = torch.zeros_like(attn)

    def record() -> None:
        if trace:
            history.append(xt.detach().clone())
            attention_history.append(attn.detach().clone())
            insertion_history.append(inserted.detach().clone())

    def finish():
        if not trace:
            return xt
        return {"sequences": xt, "attention_mask": attn, "history": history,
                "attention_mask_history": attention_history,
                "insertion_history": insertion_history}

    record()
    for step_idx in range(steps):
        model_t = _inf._map_inference_time_to_model_time(
            t,
            train_insertion_schedule=train_insertion_schedule,
            train_insertion_exponent=train_insertion_exponent,
            train_insertion_params=train_insertion_params,
            inference_insertion_schedule=insertion_schedule,
            inference_insertion_exponent=insertion_exponent,
            inference_insertion_params=insertion_params,
        )
        cropped = _cropped_width(attn, bucket)
        hidden, log_length_cropped = hidden_and_log_length(
            model, xt[:, :cropped], model_t, attn[:, :cropped])
        log_length = log_length_cropped.new_full((batch, width), _PAD_LOG_LENGTH)
        log_length[:, :cropped] = log_length_cropped

        mask_indices = xt.eq(mask_id) & attn
        rows, cols = mask_indices.nonzero(as_tuple=True)
        # Dream-style shift: position i is predicted from hidden state i - 1.
        logits = model.backbone.lm_head(hidden[rows, (cols - 1).clamp_min(0)])

        if step_idx == steps - 1:
            xt = xt.clone()
            xt[rows, cols] = logits.argmax(dim=-1)
            inserted = torch.zeros_like(attn)
            record()
            return finish()

        sampled, confidence_masked = _confidence(
            logits, temperature=temperature, method=confidence_method)
        confidence = torch.full((batch, width), torch.finfo(confidence_masked.dtype).min,
                                device=device, dtype=confidence_masked.dtype)
        confidence[rows, cols] = confidence_masked
        proposal = torch.zeros_like(xt)
        proposal[rows, cols] = sampled

        hazard_t = t + 0.5 * dt if use_midpoint_hazard_rate else t
        rate = schedule_hazard_rate(hazard_t, schedule=unmasking_schedule, eps=eps,
                                    field="unmasking hazard_rate",
                                    exponent=unmasking_exponent, params=unmasking_params)
        masked_count = mask_indices.sum(dim=1)
        unmask_count = torch.poisson(masked_count.to(dtype=rate.dtype) * rate * dt).long()
        new_xt = xt.clone()
        for row, (want, have) in enumerate(zip(unmask_count.tolist(), masked_count.tolist())):
            k = min(want, have)
            if k > 0:
                chosen = confidence[row].topk(k=k).indices
                new_xt[row, chosen] = proposal[row, chosen]
        xt = new_xt

        with vectorized_cap():
            xt, attn, inserted, carry = _inf._insertion_step(
                xt, attn, log_length, prompt_len=prompt_len, t=t, dt=dt,
                pad_id=pad_id, mask_id=mask_id, eps=eps,
                hazard_rate_schedule=insertion_schedule,
                hazard_rate_exponent=insertion_exponent,
                hazard_rate_params=insertion_params,
                insertion_count_sampler=insertion_count_sampler,
                insertion_temperature=insertion_temperature,
                insertion_count_theta=insertion_count_theta,
                insertion_carry=carry,
                flush_carry=(step_idx == steps - 2),
                use_midpoint_hazard_rate=use_midpoint_hazard_rate,
            )
        t = (t + dt).clamp_max(1.0 - eps)
        record()
    return finish()


def generate(model: torch.nn.Module, *, level: str, bucket: int = DEFAULT_BUCKET, **kwargs):
    """Drop-in for `flexmdm_generate(model, **kwargs)` at the requested level."""
    if level not in LEVELS:
        raise ValueError(f"unknown FlexMDM sampler level {level!r}; choose from {LEVELS}")
    if level == "upstream":
        return _inf.flexmdm_generate(model, **kwargs)
    if level == "fast":
        return fast_flexmdm_generate(model, bucket=bucket, **kwargs)
    with vectorized_cap():
        if level == "vec_cap":
            return _inf.flexmdm_generate(model, **kwargs)
        return _inf.flexmdm_generate(CroppedForward(model, bucket), **kwargs)


def provenance(level: str, bucket: int = DEFAULT_BUCKET) -> dict[str, Any]:
    """What every output generated at `level` must carry."""
    if level not in LEVELS:
        raise ValueError(f"unknown FlexMDM sampler level {level!r}; choose from {LEVELS}")
    return {
        "flexmdm_sampler": level,
        "flexmdm_sampler_bucket": int(bucket) if level in ("crop", "fast") else None,
        "flexmdm_sampler_bit_exact": level in BIT_EXACT_LEVELS,
    }


__all__ = [
    "BIT_EXACT_LEVELS",
    "CroppedForward",
    "DEFAULT_BUCKET",
    "LEVELS",
    "cap_insertions_vectorized",
    "fast_flexmdm_generate",
    "generate",
    "hidden_and_log_length",
    "provenance",
    "vectorized_cap",
]
