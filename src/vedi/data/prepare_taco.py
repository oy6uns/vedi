"""Build the fixed, reproducible TACO train/validation manifest (Section 4.1).

Produces, under `--out-dir`:

- `problems.jsonl`      one record per retained problem: prompt, tests, judge,
                        metadata, content hash. This is the corpus everything
                        downstream reads.
- `manifest.jsonl`      one record per *examined* problem, kept or not, with the
                        rejection reason -- so the corpus size is auditable and
                        no problem is silently dropped.
- `splits.json`         the frozen `train` / `validation` task-id lists.
- `summary.json`        counts by reason, difficulty, source, and judge.

Determinism (deterministic): task ids are positional in the pinned parquet
shards, the validation split is drawn with a fixed seed from a difficulty x
source stratification, and every record carries a content hash. Re-running
reproduces identical task ids and hashes.

Only the **official train** split is read; the official test split is never
opened here.
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import os
import random
import sys
import tempfile
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
from typing import Any, Iterable

from .quarantine import Quarantine, verify_against_corpus
from .stability_quarantine import StabilityQuarantine
from .sandbox import JudgeKind, node_local_root
from .taco import (
    MEASURED_DETAIL_KEYS,
    TACO_REVISION,
    FilterConfig,
    TacoProblem,
    iter_train_problems,
    problem_to_manifest_record,
    render_prompt,
    validate_problem,
)

VALIDATION_SIZE = 1000
VALIDATION_SEED = 20260825

_TOKENIZER = None
_CONFIG: FilterConfig | None = None
_RUN_ROOT: str | None = None


def _worker_init(checkpoint: str | None, config: FilterConfig, run_root: str) -> None:
    global _TOKENIZER, _CONFIG, _RUN_ROOT
    _CONFIG, _RUN_ROOT = config, run_root
    if checkpoint:
        from transformers import AutoTokenizer

        _TOKENIZER = AutoTokenizer.from_pretrained(
            checkpoint, trust_remote_code=True
        )


def _worker(problem: TacoProblem) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Validate one problem. Returns (manifest_record, corpus_record | None)."""
    assert _CONFIG is not None and _RUN_ROOT is not None
    outcome = validate_problem(
        problem, _CONFIG, tokenizer=_TOKENIZER, run_root=_RUN_ROOT
    )
    manifest = problem_to_manifest_record(problem, outcome)
    manifest["_timing"] = {
        k: v for k, v in outcome.detail.items() if k in MEASURED_DETAIL_KEYS
    }
    if not outcome.kept:
        return manifest, None
    record = {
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
        "n_tests_used": min(
            len(problem.tests), _CONFIG.max_tests_for_validation
        ),
        "tests": [
            {"stdin": t.stdin, "expected_stdout": t.expected_stdout}
            for t in problem.tests[: _CONFIG.max_tests_for_validation]
        ],
        "reference_solutions": problem.solutions[:3],
    }
    return manifest, record


def stratified_validation_split(
    records: list[dict[str, Any]], size: int, seed: int
) -> set[str]:
    """Difficulty x source stratified validation ids, proportional and stable.

    Sorting by `task_id` before the draw makes the result independent of the
    order the parallel workers finished in.
    """
    strata: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    for record in records:
        strata[(record["difficulty"], record["source"])].append(record["task_id"])

    total = sum(len(v) for v in strata.values())
    size = min(size, total)
    rng = random.Random(seed)
    chosen: set[str] = set()

    # Largest-remainder apportionment so the split is exactly `size` and every
    # stratum's share is proportional.
    quotas = []
    for key in sorted(strata):
        exact = len(strata[key]) * size / total
        quotas.append([key, int(exact), exact - int(exact)])
    remaining = size - sum(q[1] for q in quotas)
    for entry in sorted(quotas, key=lambda q: (-q[2], q[0]))[:remaining]:
        entry[1] += 1

    for key, quota, _ in quotas:
        ids = sorted(strata[key])
        rng.shuffle(ids)
        chosen.update(ids[:quota])
    return chosen


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--taco-glob", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--checkpoint", default=None, help="tokenizer source")
    parser.add_argument(
        "--run-root",
        default=None,
        help="sandbox scratch dir; defaults to node-local $TMPDIR (never GPFS)",
    )
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 8)
    parser.add_argument("--limit", type=int, default=0, help="0 = all")
    parser.add_argument(
        "--no-float-judge",
        action="store_true",
        help="restrict the corpus to exact-match problems",
    )
    parser.add_argument("--per-test-timeout", type=float, default=10.0)
    parser.add_argument("--max-tests", type=int, default=12)
    parser.add_argument(
        "--quarantine",
        default=None,
        help="frozen timeout-boundary quarantine JSON (see quarantine.py)",
    )
    parser.add_argument(
        "--require-quarantine",
        action="store_true",
        help="fail if a quarantine file is absent, rather than running without it",
    )
    parser.add_argument(
        "--stability-quarantine",
        default=None,
        help="frozen reference-stability quarantine JSON (separate list)",
    )
    args = parser.parse_args(argv)

    paths = sorted(glob.glob(args.taco_glob))
    if not paths:
        raise SystemExit(f"no parquet shards matched {args.taco_glob!r}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_root = args.run_root or tempfile.mkdtemp(
        prefix="vedi_build_", dir=node_local_root()
    )
    Path(run_root).mkdir(parents=True, exist_ok=True)
    print(f"[taco] sandbox scratch (node-local): {run_root}", flush=True)

    # ---- frozen timeout-boundary quarantine (excluded by id, no execution) ----
    quarantine: Quarantine | None = None
    quarantine_hash = None
    if args.quarantine and Path(args.quarantine).is_file():
        quarantine = Quarantine.load(args.quarantine)
        quarantine_hash = quarantine.content_hash()
        if quarantine.taco_revision != TACO_REVISION:
            raise SystemExit(
                f"quarantine was measured against TACO {quarantine.taco_revision} "
                f"but this run pins {TACO_REVISION}; the ids may not correspond."
            )
        print(
            f"[taco] quarantine: {len(quarantine.entries)} ids, "
            f"sha256={quarantine_hash[:16]}...",
            flush=True,
        )
    elif args.require_quarantine:
        raise SystemExit(
            f"--require-quarantine set but {args.quarantine!r} is not a file; "
            "run scripts/03_audit_timeout_boundary.py first."
        )
    else:
        print("[taco] WARNING: running with NO quarantine list", flush=True)

    # ---- second frozen list: reference-verdict stability ----
    stability: StabilityQuarantine | None = None
    stability_hash = None
    if args.stability_quarantine and Path(args.stability_quarantine).is_file():
        stability = StabilityQuarantine.load(args.stability_quarantine)
        stability_hash = stability.content_hash()
        if stability.taco_revision != TACO_REVISION:
            raise SystemExit(
                f"stability quarantine was measured against TACO "
                f"{stability.taco_revision} but this run pins {TACO_REVISION}."
            )
        print(
            f"[taco] stability quarantine: {len(stability.entries)} ids, "
            f"sha256={stability_hash[:16]}...",
            flush=True,
        )
    elif args.require_quarantine:
        raise SystemExit(
            f"--require-quarantine set but {args.stability_quarantine!r} is not "
            "a file."
        )

    config = FilterConfig(
        max_tests_for_validation=args.max_tests,
        per_test_timeout_seconds=args.per_test_timeout,
        float_tolerance_judge=not args.no_float_judge,
        stability_ids=stability.task_ids if stability else frozenset(),
        stability_detail=(
            {e.task_id: {"kind": e.kind, "observed_outcomes": e.observed_outcomes}
             for e in stability.entries} if stability else {}
        ),
        quarantine_ids=quarantine.task_ids if quarantine else frozenset(),
        quarantine_detail=(
            {
                e.task_id: {
                    "max_test_wall_seconds": e.max_test_wall_seconds,
                    "n_tests_checked": e.n_tests_checked,
                }
                for e in quarantine.entries
            }
            if quarantine
            else {}
        ),
    )

    print(f"[taco] {len(paths)} shards, revision {TACO_REVISION}", flush=True)
    print(f"[taco] workers={args.workers} config={config}", flush=True)

    problems: Iterable[TacoProblem] = iter_train_problems(paths)
    if args.limit:
        problems = (p for i, p in enumerate(problems) if i < args.limit)

    manifest_records: list[dict[str, Any]] = []
    corpus_records: list[dict[str, Any]] = []
    started = time.time()

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_worker_init,
        initargs=(args.checkpoint, config, run_root),
    ) as pool:
        # Bounded submission: TACO rows carry every test case, so holding all
        # 25k futures in flight would be tens of GB resident.
        pending: set = set()
        high_water = max(args.workers * 4, 16)

        def drain(target: int) -> None:
            nonlocal pending
            while len(pending) > target:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    manifest, record = future.result()
                    manifest_records.append(manifest)
                    if record:
                        corpus_records.append(record)
                    if len(manifest_records) % 500 == 0:
                        rate = len(manifest_records) / (time.time() - started)
                        print(
                            f"[taco] {len(manifest_records)} examined, "
                            f"{len(corpus_records)} kept, {rate:.1f}/s",
                            flush=True,
                        )

        for problem in problems:
            pending.add(pool.submit(_worker, problem))
            if len(pending) >= high_water:
                drain(high_water // 2)
        drain(0)

    manifest_records.sort(key=lambda r: r["task_id"])
    corpus_records.sort(key=lambda r: r["task_id"])

    validation_ids = stratified_validation_split(
        corpus_records, VALIDATION_SIZE, VALIDATION_SEED
    )
    train_ids = [
        r["task_id"] for r in corpus_records if r["task_id"] not in validation_ids
    ]

    # manifest.jsonl is bit-reproducible; measured timings go beside it so a
    # re-run can be byte-compared without wall-clock noise.
    with (out_dir / "manifest.jsonl").open("w") as handle, (
        out_dir / "timings.jsonl"
    ).open("w") as timing_handle:
        for record in manifest_records:
            timing = record.pop("_timing", {})
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if timing:
                timing_handle.write(
                    json.dumps(
                        {"task_id": record["task_id"], **timing},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    with (out_dir / "problems.jsonl").open("w") as handle:
        for record in corpus_records:
            record["split"] = (
                "validation" if record["task_id"] in validation_ids else "train"
            )
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (out_dir / "splits.json").open("w") as handle:
        json.dump(
            {
                "train": train_ids,
                "validation": sorted(validation_ids),
                "validation_seed": VALIDATION_SEED,
                "validation_size": VALIDATION_SIZE,
            },
            handle,
            indent=2,
        )

    reasons = collections.Counter(r["reason"] for r in manifest_records)
    summary = {
        "taco_revision": TACO_REVISION,
        "n_examined": len(manifest_records),
        "n_kept": len(corpus_records),
        "n_train": len(train_ids),
        "n_validation": len(validation_ids),
        "keep_rate": round(
            len(corpus_records) / max(1, len(manifest_records)), 4
        ),
        "reasons": dict(reasons.most_common()),
        "by_difficulty": dict(
            collections.Counter(r["difficulty"] for r in corpus_records).most_common()
        ),
        "by_source": dict(
            collections.Counter(r["source"] for r in corpus_records).most_common()
        ),
        "by_judge": dict(
            collections.Counter(r["judge_kind"] for r in corpus_records).most_common()
        ),
        "n_call_based": sum(1 for r in corpus_records if r["is_call_based"]),
        "timeout_policy": {
            "per_test_timeout_seconds": config.per_test_timeout_seconds,
            "timeout_margin": config.timeout_margin,
            "budget_seconds": round(
                config.timeout_margin * config.per_test_timeout_seconds, 3
            ),
            "applied_as": "frozen quarantine list, excluded by task id",
            "quarantine_file": args.quarantine,
            "quarantine_sha256": quarantine_hash,
            "quarantine_size": len(quarantine.entries) if quarantine else 0,
            "quarantine_created_utc": quarantine.created_utc if quarantine else None,
            "quarantine_taco_revision": (
                quarantine.taco_revision if quarantine else None
            ),
            "audit_environment": (
                quarantine.audit_environment if quarantine else {}
            ),
            "note": (
                "timeout_margin is the audit criterion used to derive the "
                "quarantine; manifest construction never applies it as a live "
                "threshold, which would only relocate the boundary."
            ),
        },
        "stability_policy": {
            "applied_as": "frozen id list, excluded by task id before execution",
            "quarantine_file": args.stability_quarantine,
            "quarantine_sha256": stability_hash,
            "quarantine_size": len(stability.entries) if stability else 0,
            "quarantine_created_utc": stability.created_utc if stability else None,
            "kinds": (
                sorted({e.kind for e in stability.entries}) if stability else []
            ),
            "note": (
                "separate from the timeout quarantine: different criterion, "
                "different evidence, different remedy. Not fixed by seeding "
                "the sandbox RNG."
            ),
        },
        "config": {
            k: (sorted(v) if isinstance(v, (frozenset, set)) else v)
            for k, v in asdict(config).items()
            if k not in {"quarantine_ids", "quarantine_detail",
                         "stability_ids", "stability_detail"}
        },
        "corpus_digest": hashlib.sha256(
            "".join(r["content_hash"] for r in corpus_records).encode()
        ).hexdigest(),
        "elapsed_seconds": round(time.time() - started, 1),
    }
    with (out_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    print(json.dumps(summary, indent=2)[:2000], flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
