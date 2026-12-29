"""Label vocabulary for VEDI sparse edit actions (Section 3.2).

An action ``a_t = (m_t, \\tilde s_t)`` factorizes into an edit specification
``m_t`` -- one label per draft token plus one label per token gap -- and the
revised draft ``\\tilde s_t`` produced by conditional FlexMDM regeneration in the
editable regions.

Gap indexing convention
-----------------------
``gap_actions[i]`` for ``i in [0, n]`` is the gap *before* draft response token
``i``; ``gap_actions[n]`` is the gap after the last response token. This is the
natural coordinate for diff-derived insertions ("insert before position i").

FlexMDM's insertion head instead uses *after-token* absolute coordinates, where
index ``j`` means "insert after absolute token ``j``". The two are related by

    after_token_index(i) = prompt_len - 1 + i

so gap ``0`` (insert at the very start of the response) maps to "after the last
prompt token", which is exactly the first gap ``_valid_insertion_gaps`` allows.
"""

from __future__ import annotations

from enum import IntEnum


class TokenAction(IntEnum):
    """Per-token edit label."""

    KEEP = 0
    REMASK = 1
    DELETE = 2


class GapAction(IntEnum):
    """Per-gap edit label."""

    NO_INSERT = 0
    INSERT_MASK = 1


N_TOKEN_ACTIONS = len(TokenAction)
N_GAP_ACTIONS = len(GapAction)

__all__ = ["TokenAction", "GapAction", "N_TOKEN_ACTIONS", "N_GAP_ACTIONS"]
