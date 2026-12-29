"""Opt-in faster DreamOn sampling (`upstream` or `crop_head`).

`crop_head` restricts each backbone forward to the live window (prompt + active
response) and applies the LM head only on positions feeding masks. Every arm in
a comparison should use the same sampler level.
"""

from __future__ import annotations

import importlib
import types
from typing import Any

import torch
import torch.nn.functional as F

LEVELS = ("upstream", "crop_head")


def install(model: torch.nn.Module, level: str) -> torch.nn.Module:
    """Make `model.diffusion_generate` use `level`; `upstream` removes any earlier install."""
    if level not in LEVELS:
        raise ValueError(f"unknown DreamOn sampler level {level!r}; choose from {LEVELS}")
    model.__dict__.pop("_sample", None)
    if level == "crop_head":
        gu = importlib.import_module(type(model).__module__.rsplit(".", 1)[0] + ".generation_utils")
        model._sample = types.MethodType(
            lambda self, *args, **kwargs: _sample_crop_head(self, gu, *args, **kwargs), model)
    return model


def provenance(level: str) -> dict[str, Any]:
    return {"dreamon_sampler": level}


@torch.no_grad()
def _sample_crop_head(self, gu, input_ids, prefix_len, start_gen_len, generation_config):
    """`DreamGenerationMixin._sample` verbatim except the marked forward block."""
    if input_ids.shape[0] != 1:
        raise ValueError("DreamOn's sampler is batch-1 (it indexes x[0]); so is crop_head")
    output_history = generation_config.output_history
    return_dict_in_generate = generation_config.return_dict_in_generate

    pad_delete_to_right = generation_config.pad_delete_to_right
    alg = generation_config.alg
    alg_temp = generation_config.alg_temp
    temperature = generation_config.temperature
    top_p = generation_config.top_p
    top_k = generation_config.top_k
    device = input_ids.device

    num_generation_tokens = start_gen_len
    max_length = generation_config.max_length
    max_gen_len = max_length - prefix_len
    expand_budget = generation_config.expand_budget
    if expand_budget is None:
        expand_budget = max_gen_len * 2

    number_transfer_tokens = generation_config.number_transfer_tokens
    eos_token_id = generation_config.eos_token_id
    delete_token_id = generation_config.delete_token_id
    expand_token_id = generation_config.expand_token_id
    mask_token_id = generation_config.mask_token_id

    histories = [] if (return_dict_in_generate and output_history) else None

    x = F.pad(input_ids, (0, max_length - input_ids.shape[1]), value=eos_token_id)

    for i in range(2 * max_gen_len + 2 * expand_budget):
        current_window_length = input_ids.shape[1] - start_gen_len + num_generation_tokens
        attention_mask = torch.ones([input_ids.shape[0], current_window_length], dtype=torch.int16).to(device)
        attention_mask = F.pad(attention_mask, (0, max_length - attention_mask.shape[1]), value=0)

        mask_index = (x == mask_token_id) & (attention_mask == 1)
        if torch.all(~mask_index[:, :current_window_length]):
            break

        tok_idx = attention_mask.long().cumsum(-1) - 1
        tok_idx.masked_fill_(attention_mask == 0, 1)

        attention_mask = torch.logical_and(
            attention_mask.unsqueeze(1).unsqueeze(-2),
            attention_mask.unsqueeze(1).unsqueeze(-1),
        )

        # --- crop_head: upstream runs self(x, attention_mask, tok_idx) over the whole canvas, shifts the logits
        # right by one and reads logits[mask_index]. Rows past the window are masked out of every attention row
        # and column, so the backbone runs on the window only; logits at position p come from hidden p-1.
        W = int(current_window_length)
        hidden = self.model(input_ids=x[:, :W], attention_mask=attention_mask[:, :, :W, :W],
                            position_ids=tok_idx[:, :W])[0]
        rows = mask_index[0, :W].nonzero(as_tuple=False).squeeze(1)
        logits = self.lm_head(hidden[0, (rows - 1).clamp_min(0)])
        # --- end crop_head

        if current_window_length == max_length or expand_budget == 0:
            logits[:, expand_token_id] -= 1e9

        if alg == 'maskgit_plus':
            confidence, x0 = gu.sample_tokens(logits, temperature=temperature, top_p=top_p, top_k=top_k)
        elif alg == 'topk_margin':
            confidence, x0 = gu.sample_tokens(logits, temperature=temperature, top_p=top_p, top_k=top_k,
                                              margin_confidence=True)
        elif alg == 'entropy':
            confidence, x0 = gu.sample_tokens(logits, temperature=temperature, top_p=top_p, top_k=top_k,
                                              neg_entropy=True)
        else:
            raise RuntimeError(f"Unknown alg: {alg}")

        if alg_temp is None or alg_temp == 0:
            _, transfer_index = torch.topk(confidence, number_transfer_tokens)
        else:
            confidence = confidence / alg_temp
            confidence = F.softmax(confidence, dim=-1)
            transfer_index = torch.multinomial(confidence, num_samples=number_transfer_tokens)
        x0_ = torch.zeros_like(x0, device=device, dtype=torch.long) + mask_token_id
        x0_[transfer_index] = x0[transfer_index].clone()
        x[mask_index] = x0_

        if histories is not None:
            histories.append(x[0, :current_window_length].clone())

        if pad_delete_to_right:
            x_seq = x[0]
            delete_indices = (x_seq == delete_token_id).nonzero(as_tuple=True)
            if len(delete_indices[0]) > 0:
                first_delete_idx = delete_indices[0][0].item()
                position_mask = torch.arange(x_seq.size(0), device=device) >= first_delete_idx
                replace_mask = position_mask & mask_index[0]
                x_seq.masked_fill_(replace_mask, delete_token_id)
                x = x_seq.unsqueeze(0)

        delete_indices = ((x[0] == delete_token_id) & (mask_index[0] == 1)).nonzero(as_tuple=False).squeeze(1)
        if delete_indices.numel() > 0:
            for idx in sorted(delete_indices.tolist(), reverse=True):
                x = torch.cat((
                    x[:, :idx],
                    x[:, idx + 1:],
                    torch.tensor([[mask_token_id]], device=device)
                ), dim=1)
                num_generation_tokens -= 1
            if histories is not None:
                current_window_length = input_ids.shape[1] - start_gen_len + num_generation_tokens
                histories.append(x[0, :current_window_length].clone())

        expand_indices = (x[0] == expand_token_id).nonzero(as_tuple=False).squeeze(1)
        if expand_indices.numel() > 0:
            for idx in sorted(expand_indices.tolist(), reverse=True):
                x = torch.cat((
                    x[:, :idx],
                    torch.tensor([[mask_token_id, mask_token_id]], device=device),
                    x[:, idx + 1:]
                ), dim=1)
                num_generation_tokens += 1
                expand_budget -= 1
                if x.shape[1] > max_length:
                    x = x[:, :max_length]
            if histories is not None:
                current_window_length = input_ids.shape[1] - start_gen_len + num_generation_tokens
                histories.append(x[0, :current_window_length].clone())

    if return_dict_in_generate:
        return gu.DreamModelOutput(sequences=x, history=histories)
    return x
