#!/usr/bin/env python
"""Prepare TACO train/validation or official test problem manifests.

Examples:
  # Filtered train/validation split (sandbox-verified reference solutions)
  python scripts/01_prepare_taco.py --split train \
      --taco-glob "$HF_HOME/hub/datasets--BAAI--TACO/snapshots/*/ALL/train-*.parquet" \
      --out-dir "$VEDI_STORAGE/datasets/taco_filtered" \
      --checkpoint "$FLEXMDM_CKPT" --workers 16

  # Official TACO test split (evaluation-only, all parseable rows retained)
  python scripts/01_prepare_taco.py --split test \
      --taco-glob "$HF_HOME/hub/datasets--BAAI--TACO/snapshots/*/ALL/test-*.parquet" \
      --out-dir "$VEDI_STORAGE/datasets/taco_test"
"""

from __future__ import annotations

import argparse
import dataclasses
import glob
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

MAX_TESTS = 12


def _prepare_test(taco_glob: str, out_dir: Path) -> int:
    import pyarrow.parquet as pq
    from vedi.data.taco import parse_row, render_prompt

    paths = sorted(glob.glob(taco_glob))
    if not paths:
        raise SystemExit(f"No parquet matched {taco_glob!r}")
    out_dir.mkdir(parents=True, exist_ok=True)

    kept, dropped = [], []
    index = 0
    for path in paths:
        table = pq.read_table(path)
        for row in table.to_pylist():
            problem = parse_row(row, index, 0)
            problem = dataclasses.replace(
                problem, task_id=f"taco/test/00/{index:06d}"
            )
            index += 1
            if problem.parse_error:
                dropped.append({"task_id": problem.task_id, "reason": problem.parse_error})
                continue
            kept.append({
                "task_id": problem.task_id,
                "content_hash": problem.content_hash,
                "prompt": render_prompt(problem),
                "question": problem.question,
                "starter_code": problem.starter_code,
                "fn_name": problem.fn_name,
                "is_call_based": problem.is_call_based,
                "judge_kind": problem.judge_kind.value,
                "difficulty": problem.difficulty,
                "source": problem.source,
                "url": problem.url,
                "n_tests_total": len(problem.tests),
                "n_tests_used": min(len(problem.tests), MAX_TESTS),
                "tests": [
                    {"stdin": t.stdin, "expected_stdout": t.expected_stdout}
                    for t in problem.tests[:MAX_TESTS]
                ],
                "reference_solutions": [],
                "split": "test",
            })

    problems_path = out_dir / "problems.test.jsonl"
    with problems_path.open("w", encoding="utf-8") as handle:
        for r in kept:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")
    digest = hashlib.sha256(problems_path.read_bytes()).hexdigest()
    summary = {
        "n_rows_total": index,
        "n_scoreable": len(kept),
        "n_unscoreable": len(dropped),
        "unscoreable": dropped,
        "max_tests": MAX_TESTS,
        "problems_sha256": digest,
    }
    (out_dir / "test_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({
        k: summary[k] for k in ("n_rows_total", "n_scoreable", "n_unscoreable", "problems_sha256")
    }, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--taco-glob", required=True, help="Glob for TACO parquet files")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint", default=None, help="Tokenizer checkpoint (required for --split train)")
    parser.add_argument("--run-root", default=None, help="Node-local sandbox directory (default: auto)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)

    if args.split == "test":
        return _prepare_test(args.taco_glob, Path(args.out_dir))

    if not args.checkpoint:
        parser.error("--checkpoint is required when --split train")

    from vedi.data.prepare_taco import main as prepare_train_main

    train_argv = [
        "--taco-glob", args.taco_glob,
        "--out-dir", args.out_dir,
        "--checkpoint", args.checkpoint,
        "--workers", str(args.workers),
        "--limit", str(args.limit),
    ]
    if args.run_root:
        train_argv += ["--run-root", args.run_root]
    return prepare_train_main(train_argv)


if __name__ == "__main__":
    sys.exit(main())
