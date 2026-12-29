"""AST + token hybrid alignment of a student draft to a passing teacher repair.

Five-step hybrid alignment:

1. Python parse succeeds -> extract AST statement spans.
2. Statement-level alignment on structural keys.
3. Token-level Myers diff inside each aligned statement.
4. Parse failure -> whole-sequence token-level Myers diff.
5. Convert the alignment into KEEP/REMASK/DELETE plus gap insertion labels.

Step 6 (serialization round-trip) lives in `mask.py`, which consumes the
`EditPlan` produced here.

Why statement-seeded rather than one global token diff
-----------------------------------------------------
A raw token-level Myers diff over two programs happily matches stray
indentation, `):`, or `return` tokens across *unrelated* statements, because
those tokens are individually identical. The resulting "edit" is then scattered
over the whole file and is neither minimal nor localized -- which would corrupt
both the sparse-edit supervision and the changed-AST-statement metric. Seeding
the diff with a statement-level alignment confines every token-level match to a
statement pair that is already structurally aligned.

`difflib.SequenceMatcher` is Myers-family (it computes a longest matching
subsequence and recurses); `autojunk` is disabled because the popularity
heuristic silently refuses to match common code tokens in long sequences.
"""

from __future__ import annotations

import ast
import difflib
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

from .labels import GapAction, TokenAction
from .tokenization import TokenizedText, byte_offsets

# difflib opcode tuple: (tag, i1, i2, j1, j2) over draft/target token indices.
OpCode = tuple[str, int, int, int, int]


# --------------------------------------------------------------------------
# statement segmentation
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    """A non-overlapping byte range of the source with a structural key."""

    start: int  # byte offset, inclusive
    end: int  # byte offset, exclusive
    key: str  # structural identity used for statement-level matching
    kind: str  # "stmt" | "header" | "filler"


def _line_starts(raw: bytes) -> list[int]:
    """Byte offset of the first byte of each 1-indexed line (index 0 unused)."""
    starts = [0, 0]
    for i, byte in enumerate(raw):
        if byte == 0x0A:  # b"\n"
            starts.append(i + 1)
    return starts


def _node_byte_span(
    node: ast.AST, line_starts: list[int], raw: bytes
) -> tuple[int, int] | None:
    """Byte span of an AST node from its (line, col) attributes.

    `col_offset` is documented as a UTF-8 byte offset, so it composes directly
    with the line's byte start.
    """
    lineno = getattr(node, "lineno", None)
    end_lineno = getattr(node, "end_lineno", None)
    if lineno is None or end_lineno is None:
        return None
    if lineno >= len(line_starts) or end_lineno >= len(line_starts):
        return None
    start = line_starts[lineno] + int(getattr(node, "col_offset", 0))
    end = line_starts[end_lineno] + int(getattr(node, "end_col_offset", 0))
    return (max(0, min(start, len(raw))), max(0, min(end, len(raw))))


_BODY_FIELDS = ("body", "orelse", "finalbody", "handlers", "cases")


def _child_statements(node: ast.AST) -> list[ast.AST]:
    out: list[ast.AST] = []
    for field_name in _BODY_FIELDS:
        value = getattr(node, field_name, None)
        if isinstance(value, list):
            out.extend(
                child
                for child in value
                if isinstance(child, (ast.stmt, ast.excepthandler))
                or child.__class__.__name__ == "match_case"
            )
    return out


def _structural_key(node: ast.AST, *, header_only: bool) -> str:
    """Formatting-insensitive identity for a statement.

    `ast.dump` without attributes ignores whitespace, comments, and line
    numbers, so two statements share a key exactly when they are the same code
    modulo formatting. For a compound statement's header we blank the body
    fields first, so `for i in range(n):` matches regardless of what its body
    became.
    """
    if not header_only:
        try:
            return f"{node.__class__.__name__}|{ast.dump(node, annotate_fields=False)}"
        except (RecursionError, ValueError):
            return f"{node.__class__.__name__}|<undumpable>"

    # Temporarily blank the body fields on `node` itself (restored in `finally`)
    # rather than deep-copying the subtree, which is hot-path expensive.
    saved: dict[str, Any] = {}
    for field_name in _BODY_FIELDS:
        if hasattr(node, field_name):
            saved[field_name] = getattr(node, field_name)
            setattr(node, field_name, [])
    try:
        dumped = ast.dump(node, annotate_fields=False)
    except (RecursionError, ValueError):
        dumped = "<undumpable>"
    finally:
        for field_name, value in saved.items():
            setattr(node, field_name, value)
    return f"{node.__class__.__name__}|header|{dumped}"


def statement_segments(source: str) -> list[Segment] | None:
    """Partition `source`'s bytes into statement / header / filler segments.

    Returns `None` when the source does not parse as Python 3, which is the
    signal to fall back to a whole-sequence token diff.

    Compound statements contribute a *header* segment (from the statement start
    to the start of its first child) plus recursive segments for their children;
    the bytes between children -- `else:`, `except ...:`, blank lines, comments
    -- become filler segments keyed on their stripped text, so that the
    segmentation always tiles the whole file with no gaps.
    """
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None

    raw = source.encode("utf-8")
    line_starts = _line_starts(raw)
    spans: list[Segment] = []

    def visit(node: ast.AST) -> None:
        span = _node_byte_span(node, line_starts, raw)
        if span is None:
            return
        start, end = span
        children = [
            child
            for child in _child_statements(node)
            if _node_byte_span(child, line_starts, raw) is not None
        ]
        if not children:
            spans.append(
                Segment(start, end, _structural_key(node, header_only=False), "stmt")
            )
            return
        children.sort(key=lambda c: _node_byte_span(c, line_starts, raw)[0])  # type: ignore[index]
        first_start = _node_byte_span(children[0], line_starts, raw)[0]  # type: ignore[index]
        if first_start > start:
            spans.append(
                Segment(
                    start,
                    first_start,
                    _structural_key(node, header_only=True),
                    "header",
                )
            )
        for child in children:
            visit(child)

    for stmt in tree.body:
        visit(stmt)

    spans.sort(key=lambda s: (s.start, s.end))
    # Drop any span fully covered by an earlier one (defensive: overlapping
    # decorator / walrus spans), then fill the holes with filler segments so the
    # result tiles [0, len(raw)).
    tiled: list[Segment] = []
    cursor = 0
    for seg in spans:
        if seg.end <= cursor:
            continue
        start = max(seg.start, cursor)
        if start > cursor:
            tiled.append(_filler(raw, cursor, start))
        if seg.end > start:
            tiled.append(Segment(start, seg.end, seg.key, seg.kind))
            cursor = seg.end
    if cursor < len(raw):
        tiled.append(_filler(raw, cursor, len(raw)))
    return tiled


def _filler(raw: bytes, start: int, end: int) -> Segment:
    text = raw[start:end].decode("utf-8", errors="replace").strip()
    return Segment(start, end, f"filler|{text}", "filler")


# --------------------------------------------------------------------------
# token-level diff
# --------------------------------------------------------------------------


def _token_opcodes(
    draft_ids: Sequence[int],
    target_ids: Sequence[int],
    *,
    draft_offset: int = 0,
    target_offset: int = 0,
) -> list[OpCode]:
    """Myers-family opcodes over two token-id windows, shifted to global indices."""
    matcher = difflib.SequenceMatcher(
        a=list(draft_ids), b=list(target_ids), autojunk=False
    )
    out: list[OpCode] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        out.append(
            (
                tag,
                i1 + draft_offset,
                i2 + draft_offset,
                j1 + target_offset,
                j2 + target_offset,
            )
        )
    return out


def _segment_token_ranges(
    tokenized: TokenizedText, segments: Sequence[Segment]
) -> list[tuple[int, int]]:
    """Map each byte segment to a whole-token range, tiling all token indices.

    A token is owned by the segment containing the token's first byte, so a
    token that straddles a boundary stays with the earlier segment and no token
    is assigned twice.
    """
    ranges: list[tuple[int, int]] = []
    cursor = 0
    n_tokens = len(tokenized)
    for idx, seg in enumerate(segments):
        if idx == len(segments) - 1:
            end = n_tokens
        else:
            end = tokenized.snap_to_token_start(segments[idx + 1].start)
        end = max(cursor, min(end, n_tokens))
        ranges.append((cursor, end))
        cursor = end
    if ranges:
        ranges[-1] = (ranges[-1][0], n_tokens)
    return ranges


def _hybrid_opcodes(
    draft: TokenizedText,
    target: TokenizedText,
    draft_segments: Sequence[Segment],
    target_segments: Sequence[Segment],
) -> list[OpCode]:
    """Statement-seeded token opcodes."""
    draft_ranges = _segment_token_ranges(draft, draft_segments)
    target_ranges = _segment_token_ranges(target, target_segments)

    matcher = difflib.SequenceMatcher(
        a=[s.key for s in draft_segments],
        b=[s.key for s in target_segments],
        autojunk=False,
    )

    ops: list[OpCode] = []
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        d_lo = draft_ranges[a1][0] if a1 < len(draft_ranges) else len(draft)
        d_hi = draft_ranges[a2 - 1][1] if a2 > a1 else d_lo
        t_lo = target_ranges[b1][0] if b1 < len(target_ranges) else len(target)
        t_hi = target_ranges[b2 - 1][1] if b2 > b1 else t_lo

        if tag == "delete":
            if d_hi > d_lo:
                ops.append(("delete", d_lo, d_hi, t_lo, t_lo))
        elif tag == "insert":
            if t_hi > t_lo:
                ops.append(("insert", d_lo, d_lo, t_lo, t_hi))
        elif tag == "equal":
            # Structurally identical statements can still differ in formatting
            # (indentation, spacing), so diff inside rather than assuming KEEP.
            for offset in range(a2 - a1):
                dr = draft_ranges[a1 + offset]
                tr = target_ranges[b1 + offset]
                ops.extend(
                    _token_opcodes(
                        draft.ids[dr[0] : dr[1]],
                        target.ids[tr[0] : tr[1]],
                        draft_offset=dr[0],
                        target_offset=tr[0],
                    )
                )
        else:  # replace: diff the whole replaced block at token level
            ops.extend(
                _token_opcodes(
                    draft.ids[d_lo:d_hi],
                    target.ids[t_lo:t_hi],
                    draft_offset=d_lo,
                    target_offset=t_lo,
                )
            )
    return _merge_adjacent(ops)


def _merge_adjacent(ops: Iterable[OpCode]) -> list[OpCode]:
    """Drop empty ops and merge same-tag ops that touch."""
    out: list[OpCode] = []
    for tag, i1, i2, j1, j2 in ops:
        if i2 == i1 and j2 == j1:
            continue
        if out:
            ptag, pi1, pi2, pj1, pj2 = out[-1]
            if ptag == tag and pi2 == i1 and pj2 == j1:
                out[-1] = (tag, pi1, i2, pj1, j2)
                continue
        out.append((tag, i1, i2, j1, j2))
    return out


# --------------------------------------------------------------------------
# EditPlan
# --------------------------------------------------------------------------


@dataclass
class EditPlan:
    """A sparse edit specification `m` plus the target it reconstructs.

    All indices are in *response* token coordinates (the prompt is excluded and
    is always frozen).

    - `token_actions[i]` in {KEEP, REMASK, DELETE} for each of the `n` draft
      response tokens.
    - `gap_actions[i]` in {NO_INSERT, INSERT_MASK} for `i` in `[0, n]`, the gap
      *before* draft token `i` (`i == n` is after the end).
    - `keep_pairs` are the `(draft_index, target_index)` pairs of KEEP tokens;
      they are strictly increasing in both coordinates and define the frozen
      context the conditional sampler must preserve.
    - `is_stop` is True exactly when the plan is the identity (all KEEP, no
      insertions), i.e. the STOP action. There is no separate STOP head.
    """

    draft_ids: tuple[int, ...]
    target_ids: tuple[int, ...]
    token_actions: list[int]
    gap_actions: list[int]
    keep_pairs: list[tuple[int, int]]
    opcodes: list[OpCode]
    parsed_draft: bool
    parsed_target: bool
    stats: dict[str, Any] = field(default_factory=dict)

    @property
    def is_stop(self) -> bool:
        return all(a == TokenAction.KEEP for a in self.token_actions) and all(
            g == GapAction.NO_INSERT for g in self.gap_actions
        )

    @property
    def n_draft(self) -> int:
        return len(self.draft_ids)


def plan_from_opcodes(
    draft_ids: Sequence[int],
    target_ids: Sequence[int],
    opcodes: Sequence[OpCode],
    *,
    parsed_draft: bool = False,
    parsed_target: bool = False,
) -> EditPlan:
    """Convert token opcodes into KEEP/REMASK/DELETE and gap insertion labels.

    The conversion obeys one hard invariant, which the FlexMDM transition needs:
    **a region never gets more mask slots than it has target tokens.** FlexMDM's
    generative process only inserts and unmasks -- it has no deletion operator --
    so a corrupted state with a surplus mask could not reach the target. Hence a
    `replace` of `ds` draft tokens by `ts` target tokens becomes
    `min(ds, ts)` REMASKs plus, when `ds > ts`, `ds - ts` DELETEs; when
    `ts > ds` the deficit is covered by an INSERT_MASK gap that the insertion
    head then grows.
    """
    n = len(draft_ids)
    token_actions = [int(TokenAction.KEEP)] * n
    gap_actions = [int(GapAction.NO_INSERT)] * (n + 1)
    keep_pairs: list[tuple[int, int]] = []

    for tag, i1, i2, j1, j2 in opcodes:
        if tag == "equal":
            for offset in range(i2 - i1):
                keep_pairs.append((i1 + offset, j1 + offset))
        elif tag == "delete":
            for i in range(i1, i2):
                token_actions[i] = int(TokenAction.DELETE)
        elif tag == "insert":
            if j2 > j1:
                gap_actions[i1] = int(GapAction.INSERT_MASK)
        elif tag == "replace":
            n_draft, n_target = i2 - i1, j2 - j1
            shared = min(n_draft, n_target)
            for i in range(i1, i1 + shared):
                token_actions[i] = int(TokenAction.REMASK)
            for i in range(i1 + shared, i2):
                token_actions[i] = int(TokenAction.DELETE)
            if n_target > n_draft:
                gap_actions[i1] = int(GapAction.INSERT_MASK)
        else:
            raise ValueError(f"unknown opcode tag {tag!r}")

    # Every KEEP-labelled position must be covered by an `equal` op.
    covered = {i for i, _ in keep_pairs}
    for i in range(n):
        if token_actions[i] == int(TokenAction.KEEP) and i not in covered:
            raise AssertionError(
                f"draft token {i} is labelled KEEP but has no aligned target "
                "token; the opcode list does not tile the draft."
            )

    n_changed_tokens = sum(
        1 for a in token_actions if a != int(TokenAction.KEEP)
    ) + sum(1 for g in gap_actions if g != int(GapAction.NO_INSERT))

    return EditPlan(
        draft_ids=tuple(int(i) for i in draft_ids),
        target_ids=tuple(int(i) for i in target_ids),
        token_actions=token_actions,
        gap_actions=gap_actions,
        keep_pairs=keep_pairs,
        opcodes=list(opcodes),
        parsed_draft=parsed_draft,
        parsed_target=parsed_target,
        stats={
            "n_draft_tokens": n,
            "n_target_tokens": len(target_ids),
            "n_keep": sum(1 for a in token_actions if a == int(TokenAction.KEEP)),
            "n_remask": sum(1 for a in token_actions if a == int(TokenAction.REMASK)),
            "n_delete": sum(1 for a in token_actions if a == int(TokenAction.DELETE)),
            "n_insert_gaps": sum(
                1 for g in gap_actions if g == int(GapAction.INSERT_MASK)
            ),
            "n_changed_tokens": n_changed_tokens,
        },
    )


def align_texts(
    draft_text: str,
    repair_text: str,
    tokenizer: Any,
    draft_ids: Sequence[int] | None = None,
) -> EditPlan:
    """Align a draft to a repair, both given as response *text*.

    Uses the AST+token hybrid path when both sides parse as Python 3, and falls
    back to a whole-sequence token diff otherwise.

    `draft_ids`: the token ids the student actually GENERATED. Decoding and
    re-tokenizing a draft can move token boundaries (e.g. `")\n` + `\n` vs `")\n\n`),
    so an edit map meant to address the generation lineage must be built in the
    generated-id coordinates. The bytes must still equal `draft_text`.
    """
    if draft_ids is not None:
        from .tokenization import byte_offsets_for_ids
        draft = byte_offsets_for_ids(tokenizer, draft_text, list(draft_ids))
    else:
        draft = byte_offsets(tokenizer, draft_text)
    target = byte_offsets(tokenizer, repair_text)

    draft_segments = statement_segments(draft_text)
    target_segments = statement_segments(repair_text)

    if draft_segments and target_segments:
        opcodes = _hybrid_opcodes(draft, target, draft_segments, target_segments)
        parsed_draft = parsed_target = True
    else:
        opcodes = _merge_adjacent(_token_opcodes(draft.ids, target.ids))
        parsed_draft = draft_segments is not None
        parsed_target = target_segments is not None

    plan = plan_from_opcodes(
        draft.ids,
        target.ids,
        opcodes,
        parsed_draft=parsed_draft,
        parsed_target=parsed_target,
    )
    plan.stats["n_draft_segments"] = len(draft_segments or [])
    plan.stats["n_target_segments"] = len(target_segments or [])
    return plan


# --------------------------------------------------------------------------
# semantic edit cost (teacher candidate selection)
# --------------------------------------------------------------------------


def changed_ast_statements(draft_text: str, repair_text: str) -> int | None:
    """Number of statement segments the repair changes, or None if either fails
    to parse. Counts inserted, deleted, and replaced statement segments."""
    draft_segments = statement_segments(draft_text)
    target_segments = statement_segments(repair_text)
    if draft_segments is None or target_segments is None:
        return None
    matcher = difflib.SequenceMatcher(
        a=[s.key for s in draft_segments],
        b=[s.key for s in target_segments],
        autojunk=False,
    )
    changed = 0
    for tag, a1, a2, b1, b2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        changed += max(a2 - a1, b2 - b1)
    return changed


def semantic_edit_cost(plan: EditPlan, draft_text: str, repair_text: str) -> float:
    """`C(s, r) = #changed AST statements + 0.1 * #changed tokens`.

    When either side fails to parse there is no statement count, so the token
    term carries the whole cost; that is recorded in `plan.stats` so candidate
    selection can be audited.
    """
    n_statements = changed_ast_statements(draft_text, repair_text)
    n_tokens = plan.stats["n_changed_tokens"]
    plan.stats["changed_ast_statements"] = n_statements
    if n_statements is None:
        return 0.1 * float(n_tokens)
    return float(n_statements) + 0.1 * float(n_tokens)


__all__ = [
    "EditPlan",
    "OpCode",
    "Segment",
    "align_texts",
    "changed_ast_statements",
    "plan_from_opcodes",
    "semantic_edit_cost",
    "statement_segments",
]
