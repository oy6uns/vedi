#!/usr/bin/env python
"""Decontaminate the filtered TACO corpus against evaluation benchmarks.

Checks every training problem against HumanEval(+), MBPP(+), TACO test, and
optional additional benchmarks using exact match, MinHash near-duplicate, and
code n-gram overlap checks. Writes a clean copy without mutating the input.

Usage:
  python scripts/01b_decontaminate.py \
      --problems "$VEDI_STORAGE/datasets/taco_filtered/problems.jsonl" \
      --taco-test-glob "$HF_HOME/hub/datasets--BAAI--TACO/snapshots/*/ALL/test-*.parquet" \
      --out-dir "$VEDI_STORAGE/datasets/taco_filtered" \
      --allow-missing
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vedi.data.decontaminate import (  # noqa: E402
    DecontaminationResult,
    EvalProblem,
    TrainProblem,
    decontaminate,
    write_report,
)
from vedi.data.eval_corpora import (  # noqa: E402
    EVAL_SNAPSHOT_PINS,
    BenchmarkNotAvailable,
    load_bigcodebench,
    load_humaneval,
    load_livecodebench,
    load_mbpp_plus,
    load_taco_test,
)
from vedi.data.jsonl import read_jsonl  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problems", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--provenance-dir", default="provenance")
    parser.add_argument("--taco-test-glob", required=True)
    parser.add_argument("--livecodebench-dir", default=None)
    parser.add_argument("--bigcodebench-dir", default=None)
    parser.add_argument(
        "--allow-missing",
        action="store_true",
        help="Proceed when optional benchmarks are unavailable (recorded in summary)",
    )
    parser.add_argument(
        "--no-review",
        action="store_true",
        help="Skip the O(train x eval) cosine review pass",
    )
    args = parser.parse_args(argv)

    records = read_jsonl(args.problems)
    train = [
        TrainProblem(
            task_id=r["task_id"],
            statement=r.get("question") or "",
            reference_solutions=list(r.get("reference_solutions") or [])[:2],
        )
        for r in records
    ]
    print(f"[decon] {len(train)} training problems", flush=True)

    evaluation: list[EvalProblem] = []
    loaded, missing = {}, {}
    loaders = [
        ("humaneval", lambda: load_humaneval()),
        ("mbpp_plus", lambda: load_mbpp_plus()),
        ("taco_test", lambda: load_taco_test(args.taco_test_glob)),
        ("livecodebench", lambda: load_livecodebench(args.livecodebench_dir)),
        ("bigcodebench_hard", lambda: load_bigcodebench(args.bigcodebench_dir)),
    ]
    policy = {
        "removing_checks": [
            "exact_match",
            "minhash_near_duplicate",
            "code_ngram_overlap",
        ],
        "review_only_checks": ["cosine_review_candidate"],
        "thresholds": DecontaminationResult().summary()["thresholds"],
        "note": (
            "cosine flags are review artifacts and are never removed "
            "unless they also trigger a deterministic removing check"
        ),
    }
    policy_hash = hashlib.sha256(
        json.dumps(policy, sort_keys=True).encode("utf-8")
    ).hexdigest()

    for name, loader in loaders:
        try:
            problems = loader()
        except BenchmarkNotAvailable as exc:
            missing[name] = str(exc)
            print(f"[decon] MISSING {name}: {exc}", flush=True)
            continue
        evaluation.extend(problems)
        loaded[name] = len(problems)
        print(f"[decon] loaded {name}: {len(problems)}", flush=True)

    if missing and not args.allow_missing:
        raise SystemExit(
            f"Refusing to run with missing benchmarks {sorted(missing)}; "
            "pass --allow-missing to proceed knowingly."
        )

    result = decontaminate(train, evaluation, review_candidates=not args.no_review)

    provenance_dir = Path(args.provenance_dir)
    provenance_dir.mkdir(parents=True, exist_ok=True)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_report(
        result,
        provenance_dir / "decontamination.jsonl",
        provenance_dir / "decontamination_review.jsonl",
        None,
    )

    summary = result.summary()
    summary["decontamination_policy"] = policy
    summary["decontamination_policy_sha256"] = policy_hash
    summary["evaluation_snapshot_pins"] = EVAL_SNAPSHOT_PINS
    summary["benchmarks_loaded"] = loaded
    summary["benchmarks_missing"] = missing
    summary["coverage_complete"] = not missing
    (provenance_dir / "decontamination_summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    removed = result.removed_ids
    clean_path = out_dir / "problems.decontaminated.jsonl"
    kept = 0
    with clean_path.open("w", encoding="utf-8") as handle:
        for record in records:
            if record["task_id"] in removed:
                continue
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            kept += 1

    print(json.dumps(summary, indent=2), flush=True)
    print(f"[decon] wrote {kept} clean problems -> {clean_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
