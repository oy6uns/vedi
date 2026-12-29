"""Fixed-length backbone target helpers for Dream-Coder and DiffuCoder (Appendix B.5)."""
from __future__ import annotations

import torch


def eos_tail_len(n_prompt: int, n_target: int, *, eos_pad_to: int, max_length: int) -> int:
    if not eos_pad_to:
        return 0
    return max(0, min(max(1, eos_pad_to - n_target), max_length - n_prompt - n_target))


def with_frozen_eos_tail(batch, *, eos_id: int, pad_id: int, eos_pad_to: int, max_length: int):
    """Append each row's EOS tail to a VEDIBatch's repair-coordinate target as frozen positions.
    CPU tensors in, CPU tensors out; returns (batch, total tail tokens)."""
    lens = [int(a.sum()) for a in batch.repair_attention_mask]
    n_prompts = [int(p.sum()) for p in batch.prompt_prefix_mask]
    tails = [eos_tail_len(p, n - p, eos_pad_to=eos_pad_to, max_length=max_length) for p, n in zip(n_prompts, lens)]
    L = max(n + t for n, t in zip(lens, tails))
    B = batch.repair_ids.shape[0]
    ids = torch.full((B, L), pad_id, dtype=batch.repair_ids.dtype)
    attn = torch.zeros((B, L), dtype=torch.bool)
    frozen = torch.zeros((B, L), dtype=torch.bool)
    prefix = torch.zeros((B, L), dtype=torch.bool)
    for i, (n, t) in enumerate(zip(lens, tails)):
        assert bool(batch.repair_attention_mask[i, :n].all()), "repair attention must be a contiguous prefix"
        ids[i, :n] = batch.repair_ids[i, :n]
        ids[i, n:n + t] = eos_id
        attn[i, :n + t] = True
        frozen[i, :n] = batch.frozen_mask[i, :n].bool()
        frozen[i, n:n + t] = True
        prefix[i, :n] = batch.prompt_prefix_mask[i, :n].bool()
    batch.repair_ids, batch.repair_attention_mask, batch.frozen_mask, batch.prompt_prefix_mask = ids, attn, frozen, prefix
    return batch, sum(tails)


__all__ = ["eos_tail_len", "with_frozen_eos_tail"]


# ---- Single terminal EOS protocol (Appendix B.5) ----
def with_terminal_eos(batch, *, eos_id: int, pad_id: int):
    """Append one terminal EOS to each row's repair target as an editable reconstruction target."""
    lens = [int(a.sum()) for a in batch.repair_attention_mask]
    L = max(lens) + 1
    B = batch.repair_ids.shape[0]
    ids = torch.full((B, L), pad_id, dtype=batch.repair_ids.dtype)
    attn = torch.zeros((B, L), dtype=torch.bool)
    frozen = torch.zeros((B, L), dtype=torch.bool)
    prefix = torch.zeros((B, L), dtype=torch.bool)
    for i, n in enumerate(lens):
        assert bool(batch.repair_attention_mask[i, :n].all()), "repair attention must be a contiguous prefix"
        ids[i, :n] = batch.repair_ids[i, :n]
        ids[i, n] = eos_id
        attn[i, :n + 1] = True
        frozen[i, :n] = batch.frozen_mask[i, :n].bool()      # position n (the EOS) stays editable
        prefix[i, :n] = batch.prompt_prefix_mask[i, :n].bool()
    batch.repair_ids, batch.repair_attention_mask, batch.frozen_mask, batch.prompt_prefix_mask = ids, attn, frozen, prefix
    return batch, B


__all__ += ["with_terminal_eos"]


def backtick_token_ids(tokenizer) -> set:
    """Token ids whose decoded text is non-empty and made only of backticks (e.g. ``` and ``)."""
    out = set()
    for tid in range(len(tokenizer)):
        s = tokenizer.decode([tid])
        if s and set(s) == {"`"}:
            out.add(tid)
    return out


def unfreeze_terminal_fence(batch, *, backtick_ids: set):
    """Optionally make closing backtick fence tokens immediately before terminal EOS editable. Call after with_terminal_eos."""
    n_tok, n_rows = 0, 0
    for i in range(batch.repair_ids.shape[0]):
        n = int(batch.repair_attention_mask[i].sum())       # positions 0..n-1 attended; n-1 is the terminal EOS
        j = n - 2
        hit = 0
        while j >= 0 and int(batch.repair_ids[i, j]) in backtick_ids and not bool(batch.prompt_prefix_mask[i, j]):
            batch.frozen_mask[i, j] = False
            hit += 1
            j -= 1
        n_tok += hit
        n_rows += hit > 0
    return batch, n_tok, n_rows


__all__ += ["backtick_token_ids", "unfreeze_terminal_fence"]
