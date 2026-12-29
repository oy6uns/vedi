"""Size-matched random reconstruction regions for the Random-Region Reconstruction control (Figure 5, Appendix A.4).

Both backbones read one object to decide what the model must reconstruct: `frozen_mask` (prompt ∪ KEEP, in
repair coordinates). DreamOn takes `editable = repair_attention & ~frozen` and masks inside it; FlexMDM hands
`frozen_mask` to `VEDIEditProcess.loss` as the fixed set. So relocating the reconstruction region is exactly
"build a different frozen_mask", and nothing else in either objective has to change.

What is held identical to the true region, per row:
  * number of editable tokens
  * number of maximal editable spans
  * the multiset AND order of span lengths
  * repair length, repair ids, prompt, and the selector's token/gap targets (the gold edit map is untouched)
What changes: where those spans sit.

Placement rules:
  1. spans go anywhere in the repair CONTENT (prompt is never touched; repair-relative coordinates here
     already exclude it), so a span may land on positions the true plan marked KEEP — that is the point.
  2. spans may not overlap and may not touch, or two spans would merge into one longer span and the span
     count would no longer match.
  3. accidental overlap with the true region is allowed and is measured, never avoided.
  4. sampled ONCE per row from a dedicated RNG keyed by state_id, so it is fixed across epoch revisits and
     independent of the training noise stream.
"""
from __future__ import annotations

import hashlib
import random
from typing import Iterable, Sequence


def spans_of(indices: Iterable[int]) -> list[tuple[int, int]]:
    """Maximal contiguous runs of a sorted index set, as (start, length)."""
    out: list[tuple[int, int]] = []
    start = prev = None
    for i in sorted(indices):
        if start is None:
            start = prev = i
        elif i == prev + 1:
            prev = i
        else:
            out.append((start, prev - start + 1)); start = prev = i
    if start is not None:
        out.append((start, prev - start + 1))
    return out


def row_rng(state_id: str, seed: int) -> random.Random:
    """Per-row RNG. Keyed by content, so the mask is reproducible from the manifest alone and does not
    depend on shard count, row order, or how many times the row has been visited."""
    h = hashlib.sha256(f"{state_id}|{seed}|recon_region".encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def place_spans(n_repair: int, lengths: Sequence[int], rng: random.Random) -> list[int] | None:
    """Uniformly place len(lengths) non-touching spans of the given lengths in [0, n_repair).

    Uniform over valid placements: with k spans there are k+1 gap slots (before, between, after); the k-1
    interior gaps need at least 1 free position each so spans cannot merge. Distributing the remaining free
    positions over the k+1 slots by a random multiset composition gives each valid arrangement equal weight.
    Returns the sorted editable indices, or None when the row cannot fit them.
    """
    k = len(lengths)
    if k == 0:
        return []
    need = sum(lengths) + (k - 1)
    if need > n_repair:
        return None
    free = n_repair - need
    # random composition of `free` into k+1 non-negative parts
    cuts = sorted(rng.randrange(free + 1) for _ in range(k))
    parts = [cuts[0]] + [cuts[i] - cuts[i - 1] for i in range(1, k)] + [free - cuts[-1]]
    out: list[int] = []
    pos = parts[0]
    for i, L in enumerate(lengths):
        out.extend(range(pos, pos + L))
        pos += L
        if i < k - 1:
            pos += 1 + parts[i + 1]      # the mandatory separator plus this slot's free positions
    return out


def random_editable(n_repair: int, true_editable: Sequence[int], state_id: str, seed: int) -> tuple[list[int], dict]:
    """Size-matched random editable set for one row, plus the statistics the plan asks to record.

    `true_editable` and the result are both repair-relative indices (0 = first repair token)."""
    true_spans = spans_of(true_editable)
    lengths = [L for _, L in true_spans]
    rng = row_rng(state_id, seed)
    placed = place_spans(n_repair, lengths, rng)
    infeasible = placed is None
    if infeasible:
        placed = list(true_editable)      # cannot fit: fall back to the true region and flag the row
    ts, ps = set(true_editable), set(placed)
    stat = {
        "n_editable": len(true_editable), "n_spans": len(lengths), "span_lengths": lengths,
        "n_repair": n_repair, "infeasible": infeasible,
        "overlap": len(ts & ps), "overlap_frac": (len(ts & ps) / len(ts) if ts else None),
        "identical": ts == ps,
        "matched_count": len(ps) == len(ts),
        "matched_spans": [L for _, L in spans_of(placed)] == lengths,
    }
    return sorted(placed), stat


# ---------------------------------------------------------------------------------------------------
# Budgeted reconstruction: reconstruct b <= B positions per row, either inside the true edit
# region or entirely outside it.
#
# A full size-matched random region overlaps the true region by 69% (DreamOn) / 64% (FlexMDM) purely by
# chance, because the true region already covers 43% / 32% of the canvas. Capping the reconstruction at B
# positions shrinks what has to be relocated until free space can hold it, which is what makes an
# overlap-zero arm possible without dropping the large-edit rows that carry most of the supervision.
#
# The two arms are built from ONE selection so they cannot drift: the inside arm's chosen spans fix the
# length multiset, and the outside arm places that same multiset in free space. Same token count, same span
# count, same span lengths; only the location differs. A row whose shape cannot be placed outside is
# reported infeasible and the caller drops it from BOTH arms, so the arms stay matched row for row.


def free_runs(n_repair: int, editable: set[int]) -> list[tuple[int, int]]:
    """Maximal runs of positions NOT in `editable`, as (start, length)."""
    out: list[tuple[int, int]] = []
    start = None
    for i in range(n_repair):
        if i in editable:
            if start is not None:
                out.append((start, i - start)); start = None
        elif start is None:
            start = i
    if start is not None:
        out.append((start, n_repair - start))
    return out


def pick_inside(editable: Sequence[int], budget: int, rng: random.Random) -> list[int]:
    """`budget` positions taken from within the true edit region, keeping runs contiguous.

    Spans are visited in a row-deterministic random order so the selection is not biased toward the start
    of the canvas, and the last span taken is truncated to land exactly on the budget."""
    spans = spans_of(editable)
    order = list(range(len(spans)))
    rng.shuffle(order)
    out: list[int] = []
    left = budget
    for i in order:
        if left <= 0:
            break
        s, L = spans[i]
        take = min(L, left)
        out.extend(range(s, s + take))
        left -= take
    return sorted(out)


def place_in_runs(runs: Sequence[tuple[int, int]], lengths: Sequence[int],
                  rng: random.Random) -> list[int] | None:
    """Place spans of the given lengths inside the free runs, none touching another.

    Spans in different runs are already separated by edit positions; two spans sharing a run need one
    position between them. Longest-first into the tightest run that still fits (best-fit decreasing), then
    the run's leftover space is distributed randomly among its gaps so the spans are not left-packed."""
    cap = [[s, L, 0] for s, L in runs]          # start, length, spans already assigned
    assign: dict[int, list[int]] = {}
    for L in sorted(lengths, reverse=True):
        best = -1; slack = None
        for i, (_, cap_len, k) in enumerate(cap):
            used = sum(assign.get(i, [])) + max(0, k - 1)
            need = L + (1 if k else 0)
            if cap_len - used >= need and (slack is None or cap_len - used - need < slack):
                best = i; slack = cap_len - used - need
        if best < 0:
            return None
        assign.setdefault(best, []).append(L); cap[best][2] += 1
    out: list[int] = []
    for i, Ls in assign.items():
        start, run_len, _ = cap[i]
        rng.shuffle(Ls)
        free = run_len - sum(Ls) - (len(Ls) - 1)
        cuts = sorted(rng.randrange(free + 1) for _ in range(len(Ls)))
        parts = [cuts[0]] + [cuts[j] - cuts[j - 1] for j in range(1, len(Ls))]
        pos = start
        for j, L in enumerate(Ls):
            pos += parts[j]
            out.extend(range(pos, pos + L))
            pos += L + 1
    return sorted(out)


def budget_editable(n_repair: int, true_editable: Sequence[int], budget: int, side: str,
                    state_id: str, seed: int) -> tuple[list[int] | None, dict]:
    """The reconstruction set for one row under the budgeted design.

    Returns (positions, stat); positions is None when the outside arm cannot host the shape, which the
    caller must treat as "drop this row from both arms"."""
    if side not in ("inside", "outside"):
        raise ValueError(f"side {side!r} must be 'inside' or 'outside'")
    E = sorted(true_editable)
    base = {"n_editable": len(E), "n_repair": n_repair, "budget": budget, "side": side}
    if not E:
        # all-KEEP rows have nothing to reconstruct under either arm; they are identical and are kept
        return [], {**base, "b": 0, "infeasible": False, "overlap": 0, "all_keep": True}
    rng = row_rng(state_id, seed)
    b = min(len(E), budget)
    inside = pick_inside(E, b, rng)
    lengths = [L for _, L in spans_of(inside)]
    outside = place_in_runs(free_runs(n_repair, set(E)), lengths, rng)
    if outside is None:
        return None, {**base, "b": b, "infeasible": True, "span_lengths": lengths, "all_keep": False}
    placed = inside if side == "inside" else outside
    es = set(E)
    stat = {**base, "b": b, "infeasible": False, "all_keep": False, "span_lengths": lengths,
            "n_placed": len(placed), "n_spans": len(lengths),
            "overlap": len(es & set(placed)),
            "matched_count": len(placed) == b,
            "matched_spans": [L for _, L in spans_of(placed)] == sorted(lengths, reverse=False) or
                             sorted(L for _, L in spans_of(placed)) == sorted(lengths)}
    return sorted(placed), stat
