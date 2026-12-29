#!/usr/bin/env python
"""Select checkpoints using the TACO validation protocol (Appendix A.3).

For each training run, evaluates all saved checkpoints on two frozen TACO
validation subsets:
  - `first64`: the 64 validation problems with the smallest task IDs
  - `regression32`: the first 32 validation problems solved at least once by Base

Selection rule:
  1. Maximize total passing programs across `first64` and `regression32`.
  2. Break ties by fewer regressed tasks on `regression32` (tasks solved by
     Base at least once that the candidate solves zero times).
  3. Break remaining ties by the earlier training step.

No test benchmark data (HumanEval, MBPP, or TACO test) is read during selection.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
from pathlib import Path

DEFAULT_SEEDS = (42, 231, 10234)
DEFAULT_TAGS = (
    ("ckpt_step200", 200),
    ("ckpt_step400", 400),
    ("ckpt_step600", 600),
    ("ckpt_step800", 800),
    ("ckpt_step1000", 1000),
    ("ckpt_final", 1114),
)

RULE_TEXT = (
    "Maximize total passing programs on the frozen TACO validation subsets "
    "(first64 + regression32); break ties by fewer regressed tasks on "
    "regression32 (Base >=1 pass, candidate 0 pass); break remaining ties by "
    "earlier training step."
)
RULE_SHA = hashlib.sha256(RULE_TEXT.encode("utf-8")).hexdigest()


def read_verdicts(path: Path) -> tuple[dict[str, list[bool]], collections.Counter]:
    per_task: dict[str, list[bool]] = {}
    labels: collections.Counter = collections.Counter()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            labels[record["label"]] += 1
            per_task.setdefault(record["task_id"], []).append(record["label"] == "pass")
    return per_task, labels


def candidate_row(
    eval_root: Path,
    eval_prefix: str,
    method: str,
    seed: int,
    tag: str,
    step: int,
    base_reg: dict,
) -> dict | None:
    ev = eval_root / f"{eval_prefix}_{method}_seed{seed}" / tag
    f64 = ev / "scores_first64" / "verdicts" / "shard_0000.jsonl"
    r32 = ev / "scores_reg32" / "verdicts" / "shard_0000.jsonl"
    if not (f64.exists() and r32.exists()):
        return None
    p64, l64 = read_verdicts(f64)
    p32, l32 = read_verdicts(r32)
    regressed = sum(
        1
        for task_id, passes in p32.items()
        if any(base_reg.get(task_id, {}).values()) and not any(passes)
    )
    n64 = sum(sum(v) for v in p64.values())
    n32 = sum(sum(v) for v in p32.values())
    return {
        "tag": tag,
        "step": step,
        "first64_pass": n64,
        "reg32_pass": n32,
        "total_pass": n64 + n32,
        "regressed_tasks": regressed,
        "labels_first64": dict(l64),
        "labels_reg32": dict(l32),
        "syntax_error_total": l64.get("syntax_error", 0) + l32.get("syntax_error", 0),
    }


def select_checkpoint(candidates: list[dict]) -> tuple[dict, str]:
    """Return `(winner, tiebreak_used)` given non-empty scored candidate rows."""
    best_total = max(c["total_pass"] for c in candidates)
    pool = [c for c in candidates if c["total_pass"] == best_total]
    if len(pool) == 1:
        return pool[0], "none"
    fewest_reg = min(c["regressed_tasks"] for c in pool)
    pool2 = [c for c in pool if c["regressed_tasks"] == fewest_reg]
    if len(pool2) == 1:
        return pool2[0], "fewer_regressions"
    return min(pool2, key=lambda c: c["step"]), "earlier_step"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-root",
        required=True,
        help="Root directory containing <eval-prefix>_<method>_seed<seed>/<tag>/scores_*",
    )
    parser.add_argument(
        "--base-subsets",
        required=True,
        help="JSON file recording Base pass verdicts on the regression32 validation subset",
    )
    parser.add_argument("--out", required=True, help="Output JSON path for selection summary")
    parser.add_argument("--methods", nargs="+", required=True, help="Method names to select")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--eval-prefix", default="eval")
    parser.add_argument(
        "--runs-root",
        default=None,
        help="Optional training run root to also write per-run selection.json files",
    )
    parser.add_argument("--run-prefix", default=None)
    parser.add_argument(
        "--tags",
        nargs="+",
        default=[f"{tag}:{step}" for tag, step in DEFAULT_TAGS],
        help="Candidate checkpoints as tag:step pairs",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Report partial results when not all checkpoints are scored yet",
    )
    args = parser.parse_args(argv)

    tag_steps = [(t.split(":")[0], int(t.split(":")[1])) for t in args.tags]
    eval_root = Path(args.eval_root)
    base_reg = json.loads(Path(args.base_subsets).read_text(encoding="utf-8"))["regression32"]
    run_prefix = args.run_prefix or args.eval_prefix

    combined = {"rule": RULE_TEXT, "rule_sha": RULE_SHA, "runs": []}
    incomplete = []
    for method in args.methods:
        for seed in args.seeds:
            scored = [
                row
                for tag, step in tag_steps
                if (row := candidate_row(eval_root, args.eval_prefix, method, seed, tag, step, base_reg))
                is not None
            ]
            if len(scored) < len(tag_steps):
                incomplete.append(f"{method}/seed{seed}: {len(scored)}/{len(tag_steps)} scored")
                if not args.allow_partial:
                    continue
            if not scored:
                continue
            winner, tiebreak = select_checkpoint(scored)
            rec = {
                "method": method,
                "seed": seed,
                "candidates": scored,
                "selected_step": winner["step"],
                "selected_tag": winner["tag"],
                "tiebreak_used": tiebreak,
                "complete": len(scored) == len(tag_steps),
                "rule_sha": RULE_SHA,
            }
            combined["runs"].append(rec)
            if args.runs_root and len(scored) == len(tag_steps):
                run_dir = Path(args.runs_root) / f"{run_prefix}_{method}_seed{seed}"
                if run_dir.is_dir():
                    (run_dir / "selection.json").write_text(json.dumps(rec, indent=2))

    if incomplete:
        print("[select] incomplete runs:")
        for line in incomplete:
            print("  ", line)
        if not args.allow_partial:
            print("[select] refusing to finalize until all candidate checkpoints are scored.")
            return 1

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(combined, indent=2))
    for r in combined["runs"]:
        marks = " ".join(f"{c['step']}:{c['total_pass']}" for c in r["candidates"])
        print(
            f"{r['method']:20s} seed{r['seed']:<6d} -> step {r['selected_step']:4d} "
            f"(tiebreak={r['tiebreak_used']}) [{marks}]"
        )
    print(f"[select] wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
