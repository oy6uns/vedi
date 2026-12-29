"""Exact token-LCS alignment (`exact_lcs`) and position-correspondence ablation (`positional`).

`exact_lcs` computes a deterministic Hunt-Szymanski longest common subsequence over
student token IDs and compiles an `EditPlan` via `plan_from_opcodes` (Section 3.2,
Appendix B.2). Between consecutive LCS anchors:
  - equal tokens -> KEEP
  - both sides non-empty -> replace (REMASK 1:1, surplus draft -> DELETE, surplus target -> INSERT_MASK gap)
  - draft-only surplus -> DELETE
  - target-only surplus -> INSERT_MASK at that gap

`positional` implements the w/o-alignment ablation (Table 2, Appendix C.1): leading
whitespace-only tokens are paired by index, and the remaining tokens are paired by
index from the first non-whitespace token without insertion-aware matching.
"""
from __future__ import annotations
from bisect import bisect_left
from collections import defaultdict
from typing import Any, Sequence

from .align import EditPlan, OpCode, plan_from_opcodes, statement_segments
from .tokenization import byte_offsets, byte_offsets_for_ids

ALIGNMENT_MODES = ("ast_hybrid", "exact_lcs", "positional")


def lcs_pairs(a: Sequence[int], b: Sequence[int]) -> list[tuple[int, int]]:
    """Exact Hunt-Szymanski LCS with deterministic leftmost tie handling. Returns (i, j) anchor pairs, increasing in both."""
    positions: dict[int, list[int]] = defaultdict(list)
    for j, token in enumerate(b):
        positions[token].append(j)
    tails: list[int] = []
    tail_nodes: list[int] = []
    nodes: list[tuple[int, int, int]] = []  # draft i, target j, predecessor
    for i, token in enumerate(a):
        for j in reversed(positions.get(token, ())):
            k = bisect_left(tails, j)
            pred = tail_nodes[k - 1] if k else -1
            node = len(nodes)
            nodes.append((i, j, pred))
            if k == len(tails):
                tails.append(j); tail_nodes.append(node)
            elif j < tails[k] or (j == tails[k] and i < nodes[tail_nodes[k]][0]):
                tails[k] = j; tail_nodes[k] = node
    if not tail_nodes:
        return []
    out: list[tuple[int, int]] = []
    node = tail_nodes[-1]
    while node >= 0:
        i, j, node = nodes[node]
        out.append((i, j))
    out.reverse()
    return out


def _append_gap_op(ops: list[OpCode], i1: int, i2: int, j1: int, j2: int) -> None:
    da, db = i2 - i1, j2 - j1
    if da and db:
        ops.append(("replace", i1, i2, j1, j2))
    elif da:
        ops.append(("delete", i1, i2, j1, j1))
    elif db:
        ops.append(("insert", i1, i1, j1, j2))


def lcs_opcodes(a: Sequence[int], b: Sequence[int]) -> list[OpCode]:
    """difflib-style opcodes tiling the draft (equal / replace / delete / insert) from the exact LCS anchors."""
    pairs = lcs_pairs(a, b)
    ops: list[OpCode] = []
    pi = pj = 0
    run_i = run_j = None
    run_len = 0
    for i, j in pairs:
        _append_gap_op(ops, pi, i, pj, j)
        if run_i is not None and i == run_i + run_len and j == run_j + run_len:
            run_len += 1
        else:
            if run_i is not None:
                ops.append(("equal", run_i, run_i + run_len, run_j, run_j + run_len))
            run_i, run_j, run_len = i, j, 1
        pi, pj = i + 1, j + 1
    if run_i is not None:
        ops.append(("equal", run_i, run_i + run_len, run_j, run_j + run_len))
    _append_gap_op(ops, pi, len(a), pj, len(b))
    ops.sort(key=lambda x: (x[1], x[3], 0 if x[0] == "equal" else 1))
    return ops


def align_texts_lcs(draft_text: str, repair_text: str, tokenizer: Any, draft_ids: Sequence[int] | None = None) -> EditPlan:
    """Drop-in alternative to `align_texts`: exact token LCS, no AST seeding. `parsed_*` are still recorded for statistics."""
    draft = byte_offsets_for_ids(tokenizer, draft_text, list(draft_ids)) if draft_ids is not None else byte_offsets(tokenizer, draft_text)
    target = byte_offsets(tokenizer, repair_text)
    ds, ts = statement_segments(draft_text), statement_segments(repair_text)
    plan = plan_from_opcodes(draft.ids, target.ids, lcs_opcodes(list(draft.ids), list(target.ids)),
                             parsed_draft=ds is not None, parsed_target=ts is not None)
    plan.stats["alignment_mode"] = "exact_lcs"
    plan.stats["n_draft_segments"] = len(ds or []); plan.stats["n_target_segments"] = len(ts or [])
    return plan


def positional_opcodes(a: Sequence[int], b: Sequence[int], i0: int = 0, j0: int = 0) -> list[OpCode]:
    """Positional index pairing of one segment (draft ids `a` starting at draft index i0, repair ids `b` at repair index j0):
    runs of equal ids -> `equal`, runs of different ids -> same-length `replace` (REMASK 1:1); draft surplus tail ->
    `delete`; repair surplus tail -> `insert` at the segment's end gap. No search, no shift."""
    n = min(len(a), len(b))
    ops: list[OpCode] = []
    i = 0
    while i < n:
        same = a[i] == b[i]
        k = i
        while k < n and (a[k] == b[k]) == same:
            k += 1
        ops.append(("equal" if same else "replace", i0 + i, i0 + k, j0 + i, j0 + k))
        i = k
    if len(a) > n:
        ops.append(("delete", i0 + n, i0 + len(a), j0 + n, j0 + n))
    elif len(b) > n:
        ops.append(("insert", i0 + n, i0 + n, j0 + n, j0 + len(b)))
    return ops


def leading_whitespace_tokens(tt) -> int:
    """Number of leading tokens of a TokenizedText whose bytes are all whitespace."""
    k = 0
    for s, e in tt.spans:
        if e > s and tt.raw[s:e].isspace():
            k += 1
        else:
            break
    return k


def positional_segment_opcodes(a: Sequence[int], b: Sequence[int], la: int, lb: int) -> list[OpCode]:
    """Positional alignment rule: leading whitespace segments a[:la] / b[:lb] paired by index, then a[la:] / b[lb:] paired by index."""
    return positional_opcodes(a[:la], b[:lb], 0, 0) + positional_opcodes(a[la:], b[lb:], la, lb)


def align_texts_positional(draft_text: str, repair_text: str, tokenizer: Any, draft_ids: Sequence[int] | None = None) -> EditPlan:
    """Positional alignment: same inputs/outputs as `align_texts_lcs`, opcodes from `positional_segment_opcodes` (response tokens only)."""
    draft = byte_offsets_for_ids(tokenizer, draft_text, list(draft_ids)) if draft_ids is not None else byte_offsets(tokenizer, draft_text)
    target = byte_offsets(tokenizer, repair_text)
    ds, ts = statement_segments(draft_text), statement_segments(repair_text)
    la, lb = leading_whitespace_tokens(draft), leading_whitespace_tokens(target)
    plan = plan_from_opcodes(draft.ids, target.ids, positional_segment_opcodes(list(draft.ids), list(target.ids), la, lb),
                             parsed_draft=ds is not None, parsed_target=ts is not None)
    plan.stats["alignment_mode"] = "positional"
    plan.stats["leading_ws_tokens"] = [la, lb]
    plan.stats["n_draft_segments"] = len(ds or []); plan.stats["n_target_segments"] = len(ts or [])
    return plan


def align_texts_mode(mode: str, draft_text: str, repair_text: str, tokenizer: Any, draft_ids: Sequence[int] | None = None) -> EditPlan:
    if mode == "ast_hybrid":
        from .align import align_texts
        return align_texts(draft_text, repair_text, tokenizer, draft_ids)
    if mode == "exact_lcs":
        return align_texts_lcs(draft_text, repair_text, tokenizer, draft_ids)
    if mode == "positional":
        return align_texts_positional(draft_text, repair_text, tokenizer, draft_ids)
    raise ValueError(f"unknown alignment mode {mode!r}; expected one of {ALIGNMENT_MODES}")
