#!/usr/bin/env python
"""Execute and score student rollouts in an isolated CPU sandbox (Section 3.1).

Outputs two append-only files per shard:
  verdicts/shard_XXXX.jsonl   execution verdicts (no test contents)
  failures/shard_XXXX.jsonl   teacher-privileged failure context for failed drafts

Usage:
  python scripts/03_score_rollouts.py \
      --rollout-dir "$VEDI_STORAGE/rollouts/flexmdm" \
      --problems "$VEDI_STORAGE/datasets/taco_filtered/problems.decontaminated.jsonl" \
      --out-dir "$VEDI_STORAGE/scores/flexmdm" \
      --corpus-digest <digest> --shard-index 0 --num-shards 1 --workers 16
"""

from __future__ import annotations

import argparse
import glob
import json
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vedi.data.sandbox import (  # noqa: E402
    Limits,
    assert_node_local,
    filesystem_type,
    node_local_root,
)
from vedi.data.score_rollouts import (  # noqa: E402
    completed_keys,
    draft_sha256,
    repair_torn_tail,
    result_key,
    score_draft,
    summarize,
)

MAX_CONTEXT_CHARS = 8192

_PROBLEMS: dict[str, dict] = {}
_LIMITS = Limits()
_COMMIT = ""
_RUN_ROOT = ""


def _init(problems: dict[str, dict], limits: Limits, commit: str, run_root: str):
    global _PROBLEMS, _LIMITS, _COMMIT, _RUN_ROOT
    _PROBLEMS, _LIMITS, _COMMIT, _RUN_ROOT = problems, limits, commit, run_root


def _truncate(context: dict) -> dict:
    truncated = []
    for key in ("failure_stdin", "failure_expected", "failure_actual", "failure_traceback"):
        value = context.get(key)
        if isinstance(value, str) and len(value) > MAX_CONTEXT_CHARS:
            context[key] = value[:MAX_CONTEXT_CHARS]
            truncated.append(key)
    if truncated:
        context["truncated_fields"] = truncated
    return context


def _work(draft: dict) -> tuple[dict, dict | None]:
    problem = _PROBLEMS[draft["task_id"]]
    verdict, context = score_draft(
        draft=draft,
        problem=problem,
        limits=_LIMITS,
        run_root=_RUN_ROOT,
        code_commit=_COMMIT,
    )
    return verdict.to_json(), (_truncate(context) if context else None)


def _git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return ""


def _iter_rollouts(rollout_dir: str):
    for path in sorted(glob.glob(str(Path(rollout_dir) / "*.jsonl"))):
        with open(path, "r", encoding="utf-8", newline="") as handle:
            for line in handle:
                if line.strip():
                    yield json.loads(line)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rollout-dir", required=True)
    parser.add_argument("--problems", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--corpus-digest", required=True)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--per-test-timeout", type=float, default=10.0)
    parser.add_argument("--memory-gib", type=float, default=4.0)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--sandbox-root", default=None)
    parser.add_argument(
        "--allow-shared-sandbox",
        action="store_true",
        help="Allow running sandboxes on a shared filesystem (not recommended)",
    )
    args = parser.parse_args(argv)

    all_tasks = sorted({r["task_id"] for r in _iter_rollouts(args.rollout_dir)})
    mine = {t for i, t in enumerate(all_tasks) if i % args.num_shards == args.shard_index}
    print(
        f"[score] shard {args.shard_index}/{args.num_shards}: "
        f"{len(mine)} of {len(all_tasks)} tasks",
        flush=True,
    )

    drafts = [row for row in _iter_rollouts(args.rollout_dir) if row["task_id"] in mine]
    drafts.sort(key=lambda r: (r["task_id"], r["draft_index"]))

    problems: dict[str, dict] = {}
    with open(args.problems, "r", encoding="utf-8", newline="") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if record["task_id"] in mine:
                problems[record["task_id"]] = record
    missing = sorted({d["task_id"] for d in drafts} - set(problems))
    if missing:
        raise SystemExit(
            f"{len(missing)} tasks have drafts but no corpus record (e.g. {missing[:5]})."
        )

    out_dir = Path(args.out_dir)
    verdict_path = out_dir / "verdicts" / f"shard_{args.shard_index:04d}.jsonl"
    failure_path = out_dir / "failures" / f"shard_{args.shard_index:04d}.jsonl"
    verdict_path.parent.mkdir(parents=True, exist_ok=True)
    failure_path.parent.mkdir(parents=True, exist_ok=True)

    for path in (verdict_path, failure_path):
        removed = repair_torn_tail(path)
        if removed:
            print(f"[score] truncated {removed} torn bytes from {path.name}", flush=True)

    done = completed_keys(verdict_path)
    pending = [
        d
        for d in drafts
        if result_key(
            d["corpus_digest"],
            d["task_id"],
            int(d["draft_index"]),
            int(d["seed"]),
            draft_sha256(d["draft_text"]),
        )
        not in done
    ]
    if not pending:
        print("[score] all drafts already scored", flush=True)
        return 0

    limits = Limits(
        timeout_seconds=args.per_test_timeout,
        memory_bytes=int(args.memory_gib * (1 << 30)),
    )
    run_root = args.sandbox_root or node_local_root()
    print(f"[score] sandbox root {run_root} (fstype={filesystem_type(run_root)})", flush=True)
    if not args.allow_shared_sandbox:
        assert_node_local(run_root)

    started = time.time()
    n_done = 0
    disagreements: list[str] = []
    context = get_context("forkserver")
    with open(verdict_path, "a", encoding="utf-8", newline="") as verdicts, \
         open(failure_path, "a", encoding="utf-8", newline="") as failures, \
         context.Pool(
             processes=args.workers,
             initializer=_init,
             initargs=(problems, limits, _git_commit(), run_root),
         ) as pool:
        for verdict, failure in pool.imap_unordered(_work, pending, chunksize=1):
            verdicts.write(json.dumps(verdict, ensure_ascii=False) + "\n")
            if failure is not None:
                failures.write(json.dumps(failure, ensure_ascii=False) + "\n")
            if verdict["retry_disagreement"]:
                disagreements.append(f"{verdict['task_id']}#{verdict['draft_index']}")
            n_done += 1
            if n_done % args.log_every == 0:
                verdicts.flush()
                failures.flush()
                rate = n_done / max(1e-9, time.time() - started)
                print(f"[score] {n_done}/{len(pending)} drafts ({rate*60:.0f}/min)", flush=True)
        verdicts.flush()
        failures.flush()

    elapsed = time.time() - started
    summary = summarize(
        json.loads(line) for line in open(verdict_path, encoding="utf-8") if line.strip()
    )
    print(json.dumps({
        "shard": args.shard_index,
        "n_scored_this_run": n_done,
        "wall_seconds": round(elapsed, 1),
        "n_retry_disagreement": len(disagreements),
        **summary.as_json(),
    }, indent=2), flush=True)
    return 2 if disagreements else 0


if __name__ == "__main__":
    sys.exit(main())
