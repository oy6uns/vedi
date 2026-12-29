"""The EditSelector head (Section 3.3).

A lightweight head attached to the backbone's final hidden states during
training and discarded at inference:

    LayerNorm
      |- token edit head: Linear(hidden, 3)      # KEEP / REMASK / DELETE
      |- gap edit head:   MLP([h_i; h_{i+1}; h_i * h_{i+1}]) -> 2

`gap_logits[:, i]` scores the gap before token `i`, using learned left/right
boundary embeddings at the two sequence ends (`L + 1` gaps for `L` tokens).
"""

from __future__ import annotations

import torch
from torch import nn

from ..editing.labels import N_GAP_ACTIONS, N_TOKEN_ACTIONS


class EditSelector(nn.Module):
    """Per-token and per-gap edit distributions over backbone hidden states."""

    def __init__(self, hidden_size: int, gap_hidden: int | None = None):
        super().__init__()
        self.hidden_size = int(hidden_size)
        gap_hidden = int(gap_hidden or hidden_size)

        self.norm = nn.LayerNorm(self.hidden_size)
        self.token_head = nn.Linear(self.hidden_size, N_TOKEN_ACTIONS)
        self.gap_head = nn.Sequential(
            nn.Linear(3 * self.hidden_size, gap_hidden),
            nn.GELU(),
            nn.Linear(gap_hidden, N_GAP_ACTIONS),
        )
        # Learned stand-ins for the missing neighbor at each sequence boundary.
        self.left_boundary = nn.Parameter(torch.zeros(self.hidden_size))
        self.right_boundary = nn.Parameter(torch.zeros(self.hidden_size))

        self._init_biases()

    def _init_biases(self) -> None:
        """Start the policy at STOP: near-certain KEEP and NO_INSERT.

        A randomly initialized selector edits roughly a third of every draft on
        its first rollout, which destroys the passing drafts it is supposed to
        leave alone and poisons round 1's state distribution. Biasing toward the
        identity edit means the model starts from "change nothing" and learns
        where to intervene.
        """
        nn.init.normal_(self.token_head.weight, std=1e-3)
        nn.init.constant_(self.token_head.bias, 0.0)
        with torch.no_grad():
            self.token_head.bias[0] = 4.0  # KEEP
        final_gap = self.gap_head[-1]
        nn.init.normal_(final_gap.weight, std=1e-3)
        nn.init.constant_(final_gap.bias, 0.0)
        with torch.no_grad():
            final_gap.bias[0] = 4.0  # NO_INSERT

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Score every token and every gap.

        Args:
            hidden_states: `(B, L, H)` final hidden states.
            attention_mask: `(B, L)` bool; positions outside it are padding.

        Returns:
            `token_logits` `(B, L, 3)` and `gap_logits` `(B, L + 1, 2)`.
        """
        if hidden_states.dim() != 3:
            raise ValueError(
                f"hidden_states must be (B, L, H), got {tuple(hidden_states.shape)}"
            )
        normed = self.norm(hidden_states)
        token_logits = self.token_head(normed)

        batch, length, hidden = normed.shape
        left = self.left_boundary.to(normed.dtype).view(1, 1, hidden)
        right = self.right_boundary.to(normed.dtype).view(1, 1, hidden)

        # gap i is built from (h_{i-1}, h_i); i ranges over 0..L inclusive.
        prev_h = torch.cat([left.expand(batch, 1, hidden), normed], dim=1)
        next_h = torch.cat([normed, right.expand(batch, 1, hidden)], dim=1)
        gap_features = torch.cat([prev_h, next_h, prev_h * next_h], dim=-1)
        gap_logits = self.gap_head(gap_features)

        if attention_mask is not None:
            mask = attention_mask.bool()
            neg_inf = torch.finfo(token_logits.dtype).min
            token_logits = token_logits.masked_fill(
                ~mask.unsqueeze(-1), neg_inf
            )
            # A gap is scorable when at least one of its two neighbors is real,
            # so gap L (after the final token) stays available for appends.
            prev_valid = torch.cat(
                [torch.ones_like(mask[:, :1]), mask], dim=1
            )
            next_valid = torch.cat(
                [mask, torch.zeros_like(mask[:, :1])], dim=1
            )
            gap_valid = prev_valid & next_valid
            # The gap just past the last real token is valid too (append point).
            lengths = mask.sum(dim=1)
            gap_valid = gap_valid.clone()
            gap_valid.scatter_(1, lengths.clamp(max=length).unsqueeze(1), True)
            gap_logits = gap_logits.masked_fill(~gap_valid.unsqueeze(-1), neg_inf)

        return {"token_logits": token_logits, "gap_logits": gap_logits}


__all__ = ["EditSelector"]
