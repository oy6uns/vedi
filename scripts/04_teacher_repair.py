#!/usr/bin/env python
"""Generate and execution-validate teacher repairs for failed student rollouts (Section 3.2).

For each failed rollout, queries the teacher (default: Qwen2.5-Coder-32B-Instruct)
for K=4 candidate repairs given the problem statement, failed draft, and execution
feedback (Appendix E.1). Executes each candidate in the sandbox, verifies exact
reconstructability under the student tokenizer, and stores StateRecords.

Usage:
  python scripts/04_teacher_repair.py \
      --failed-drafts "$VEDI_STORAGE/scores/flexmdm/failed_drafts.json" \
      --failure-dir   "$VEDI_STORAGE/scores/flexmdm/failures" \
      --verdict-dir   "$VEDI_STORAGE/scores/flexmdm/verdicts" \
      --rollout-dir   "$VEDI_STORAGE/rollouts/flexmdm" \
      --problems      "$VEDI_STORAGE/datasets/taco_filtered/problems.decontaminated.jsonl" \
      --student-checkpoint "$FLEXMDM_CKPT" \
      --out-dir       "$VEDI_STORAGE/states/flexmdm" \
      --shard-index 0 --num-shards 1
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vedi.data.sandbox import (  # noqa: E402
    EvalReport,
    JudgeKind,
    Limits,
    Outcome,
    TestCase,
    assert_node_local,
    filesystem_type,
    node_local_root,
)
from vedi.data.taco import build_runnable, runnable_tests  # noqa: E402
from vedi.teacher.repair import FailingState, collect_repairs  # noqa: E402


class _Adapter:
    __slots__ = ("task_id", "fn_name", "tests")

    def __init__(self, task_id: str, fn_name: str | None, tests=None):
        self.task_id, self.fn_name = task_id, fn_name
        self.tests = [
            t if isinstance(t, TestCase)
            else TestCase(stdin=t["stdin"], expected_stdout=t["expected_stdout"])
            for t in (tests or [])
        ]

    @property
    def is_call_based(self) -> bool:
        return self.fn_name is not None


def _report_from(verdict: dict, context: dict | None) -> EvalReport:
    report = EvalReport(
        outcome=Outcome(verdict["label"]),
        n_tests=int(verdict["n_tests"]),
        n_passed=int(verdict["n_passed"]),
        first_failure=verdict.get("first_failure"),
    )
    if context:
        report.failure_stdin = context.get("failure_stdin")
        report.failure_expected = context.get("failure_expected")
        report.failure_actual = context.get("failure_actual")
        report.failure_traceback = context.get("failure_traceback")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--failed-drafts", required=True)
    parser.add_argument("--failure-dir", required=True, action="append")
    parser.add_argument("--verdict-dir", required=True, action="append")
    parser.add_argument("--rollout-dir", required=True, action="append")
    parser.add_argument("--problems", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument(
        "--checkpoint",
        default="Qwen/Qwen2.5-Coder-32B-Instruct",
        help="Teacher model path or Hugging Face repo ID",
    )
    parser.add_argument(
        "--http-url",
        default=None,
        help="Optional OpenAI-compatible server base URL (reads OPENAI_API_KEY from env if set)",
    )
    parser.add_argument(
        "--student-checkpoint",
        required=True,
        help="Student tokenizer directory (must expose byte_decoder for exact alignment)",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--tensor-parallel", type=int, default=2)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.92)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--per-test-timeout", type=float, default=10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--max-response-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument(
        "--generate-only",
        action="store_true",
        help="Populate teacher cache on GPU and exit before CPU sandbox validation",
    )
    args = parser.parse_args(argv)

    frozen = json.loads(Path(args.failed_drafts).read_text(encoding="utf-8"))
    wanted = frozen["drafts"]

    tasks = sorted({d["task_id"] for d in wanted})
    mine = {t for i, t in enumerate(tasks) if i % args.num_shards == args.shard_index}
    selected = [d for d in wanted if d["task_id"] in mine]
    if args.limit:
        selected = selected[: args.limit]
    if not selected:
        return 0
    print(
        f"[teacher] shard {args.shard_index}/{args.num_shards}: "
        f"{len(selected):,} drafts over {len(mine):,} tasks",
        flush=True,
    )

    keys = {d["result_key"] for d in selected}

    problems = {}
    with open(args.problems, encoding="utf-8", newline="") as handle:
        for line in handle:
            if line.strip():
                record = json.loads(line)
                if record["task_id"] in mine:
                    problems[record["task_id"]] = record

    drafts = {}
    for directory in args.rollout_dir:
        for path in sorted(glob.glob(str(Path(directory) / "*.jsonl"))):
            with open(path, encoding="utf-8", newline="") as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        if row["task_id"] in mine:
                            drafts[(row["task_id"], row["draft_index"])] = row

    verdicts, contexts = {}, {}
    for path in sorted(p for d in args.verdict_dir for p in glob.glob(str(Path(d) / "*.jsonl"))):
        with open(path, encoding="utf-8", newline="") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if row["result_key"] in keys:
                        verdicts[row["result_key"]] = row
    for path in sorted(p for d in args.failure_dir for p in glob.glob(str(Path(d) / "*.jsonl"))):
        with open(path, encoding="utf-8", newline="") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if row["result_key"] in keys:
                        contexts[row["result_key"]] = row

    states, missing = [], []
    for entry in selected:
        key = entry["result_key"]
        task = entry["task_id"]
        draft = drafts.get((task, entry["draft_index"]))
        verdict = verdicts.get(key)
        problem = problems.get(task)
        if draft is None or verdict is None or problem is None:
            missing.append(key)
            continue
        tests = runnable_tests(_Adapter(task, problem.get("fn_name"), problem["tests"]))
        states.append(
            FailingState(
                state_id=key,
                task_id=task,
                round=args.round,
                prompt=problem["prompt"],
                problem_statement=problem["question"],
                student_draft=draft["draft_text"],
                student_checkpoint=draft["student_checkpoint"],
                report=_report_from(verdict, contexts.get(key)),
                student_failure_label=verdict["label"],
                tests=tests,
                judge=JudgeKind(problem.get("judge_kind") or "exact"),
                starter_code=problem.get("starter_code") or "",
                is_call_based=bool(problem.get("is_call_based")),
                fn_name=problem.get("fn_name"),
            )
        )
    if missing:
        raise SystemExit(
            f"{len(missing)} failed-draft entries could not be reassembled (e.g. {missing[:3]})."
        )

    run_root = node_local_root()
    print(f"[teacher] sandbox root {run_root} (fstype={filesystem_type(run_root)})", flush=True)
    assert_node_local(run_root)

    from transformers import AutoTokenizer
    from vedi.teacher.vllm_client import (
        DEFAULT_DECODING,
        CachedTeacher,
        HTTPTeacher,
        RepairCache,
        VLLMOfflineTeacher,
    )

    if args.http_url:
        backend = HTTPTeacher(base_url=args.http_url, model=args.checkpoint)
    else:
        backend = VLLMOfflineTeacher(
            model=args.checkpoint,
            tensor_parallel_size=args.tensor_parallel,
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
    decoding = dict(DEFAULT_DECODING)
    decoding["model"] = args.checkpoint
    if args.temperature is not None:
        decoding["temperature"] = float(args.temperature)

    cache_dir = Path(args.cache_dir) if args.cache_dir else (Path(args.out_dir) / "teacher_cache")
    teacher = CachedTeacher(backend, cache=RepairCache(cache_dir), decoding=decoding)

    tokenizer = AutoTokenizer.from_pretrained(args.student_checkpoint, trust_remote_code=True)
    if getattr(tokenizer, "byte_decoder", None) is None:
        raise SystemExit(
            f"Tokenizer at {args.student_checkpoint} lacks byte_decoder; "
            "pass a slow byte-level student tokenizer for alignment."
        )

    if args.generate_only:
        requests = [state.to_request() for state in states]
        replies = teacher(requests)
        print(json.dumps({
            "shard": args.shard_index,
            "mode": "generate_only",
            "n_requests": len(requests),
            "n_replies": len(replies),
            "completion_tokens": sum(r.completion_tokens for r in replies),
            "cache": teacher.cache.stats,
        }, indent=2), flush=True)
        return 0

    out_dir = Path(args.out_dir) / f"shard_{args.shard_index:04d}"
    records, report = collect_repairs(
        states,
        teacher=teacher,
        tokenizer=tokenizer,
        build_runnable=lambda state, code: build_runnable(
            _Adapter(state.task_id, state.fn_name), code
        ),
        limits=Limits(timeout_seconds=args.per_test_timeout),
        run_root=run_root,
        seed=args.seed,
        out_dir=out_dir,
        max_response_tokens=args.max_response_tokens,
    )
    with_target = sum(1 for r in records if r.accepted_repair is not None)
    print(json.dumps({
        "shard": args.shard_index,
        "n_states": len(records),
        "n_with_target": with_target,
        "target_rate": round(with_target / max(1, len(records)), 4),
        "out": str(out_dir),
        **(report.summary() if hasattr(report, "summary") else {}),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
