#!/usr/bin/env python
"""Build training manifests for VEDI and its comparison baselines (Sections 3.2, 4.2, Appendix A.4).

Supported methods:
  - vedi_min              Minimum-edit verified repair + passing identity rows
  - vedi_random           Uniformly sampled verified repair (seeded per training seed) + identity rows
  - repair_sft            Full-response SFT on the verified repair (no draft in prompt)
  - repair_sft_draft      Full-response SFT on the verified repair with draft in prompt (Appendix E.2)
  - synthetic_corruption  FlexMDM forward-corrupted repair matched to real failure edit ratio (Fig. 5)
  - reference_edit        Student failures aligned to execution-verified dataset references (Fig. 4)
"""

from __future__ import annotations

import argparse
import collections
import glob
import hashlib
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

_FLEXMDM_ROOT = (
    Path(__file__).resolve().parents[1] / "third_party" / "genuine-any-order" / "FlexMDM"
)
if _FLEXMDM_ROOT.is_dir() and str(_FLEXMDM_ROOT) not in sys.path:
    sys.path.insert(0, str(_FLEXMDM_ROOT))

METHODS = (
    "vedi_min",
    "vedi_random",
    "repair_sft",
    "repair_sft_draft",
    "synthetic_corruption",
    "reference_edit",
)


def _load_states(states_dir: str, split_of: dict[str, str], split: str):
    for p in sorted(glob.glob(str(Path(states_dir) / "shard_*" / "states.jsonl"))):
        with open(p, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    r = json.loads(line)
                    if split_of.get(r["task_id"]) == split:
                        yield r


def _usable_candidates(record: dict) -> list[dict]:
    return [
        c
        for c in (record.get("teacher_candidates") or [])
        if c.get("passed") and c.get("reconstructable") and c.get("edit_cost") is not None
    ]


def _choice_seed(training_seed: int, state_id: str) -> int:
    payload = f"random-repair|{training_seed}|{state_id}"
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:4], "big")


def _bookkeeping(rows: list[dict], tokenizer) -> dict[str, int]:
    out = collections.Counter()
    out["examples"] = len(rows)
    targets = tokenizer(
        [r["accepted_repair"] for r in rows], add_special_tokens=False
    )["input_ids"]
    for row, t_ids in zip(rows, targets):
        out["target_tokens"] += len(t_ids)
        a = row.get("edit_alignment") or {}
        if a.get("n_keep") is not None:
            n_tok = a["n_keep"] + a["n_remask"] + a["n_delete"]
            out["action_decisions"] += n_tok
            out["count_decisions"] += n_tok + 1
            out["reconstruction_tokens"] += a["n_remask"] + max(
                0, len(t_ids) - a["n_keep"] - a["n_remask"]
            )
    return dict(out)


def _build_synthetic(record: dict, tokenizer, process, torch, training_seed: int):
    """Corrupt the verified repair with FlexMDM q_t, severity-matched by bisection (Appendix A.4)."""
    a = record["edit_alignment"]
    target_ratio = a.get("normalized_edit_ratio")
    r_ids = tokenizer(record["accepted_repair"], add_special_tokens=False)["input_ids"]
    if not r_ids or target_ratio is None:
        return None
    x1 = torch.tensor([r_ids], dtype=torch.long)
    attn = torch.ones_like(x1, dtype=torch.bool)
    fixed = torch.zeros_like(x1, dtype=torch.bool)
    seed = _choice_seed(training_seed, "synthetic|" + record["state_id"])

    def corrupt(t_value: float):
        torch.manual_seed(seed)
        t = torch.tensor([t_value], dtype=torch.float32)
        xt, xt_attn, st, *_ = process.flexmdm_process(x1, t, fixed, attn)
        keep_n = int(xt_attn.sum())
        remask = int((xt[0, :keep_n] == process.mask_id).sum())
        st_row = st[0, :keep_n].tolist()
        kept_pos = sorted(p for p in st_row if p >= 0)
        gaps_n, prev = 0, -1
        for pos in kept_pos + [len(r_ids)]:
            if pos - prev > 1:
                gaps_n += 1
            prev = pos
        ratio = (remask + gaps_n) / max(len(r_ids), keep_n, 1)
        return xt[0, :keep_n].tolist(), kept_pos, remask, gaps_n, ratio

    lo, hi = 0.02, 0.98
    for _ in range(18):
        mid = (lo + hi) / 2
        *_, ratio = corrupt(mid)
        if ratio > target_ratio:
            lo = mid
        else:
            hi = mid
    draft_ids, kept_pos, remask, gaps_n, ratio = corrupt((lo + hi) / 2)
    token_actions = [1 if tok == process.mask_id else 0 for tok in draft_ids]
    gap_actions = [0] * (len(draft_ids) + 1)
    prev = -1
    for gi_pos, pos in enumerate(kept_pos + [len(r_ids)]):
        if pos - prev > 1:
            gap_actions[min(gi_pos, len(draft_ids))] = 1
        prev = pos
    return {
        "synthetic_plan": {
            "draft_ids": draft_ids,
            "target_ids": r_ids,
            "token_actions": token_actions,
            "gap_actions": gap_actions,
            "kept_target_positions": kept_pos,
            "severity_t": round((lo + hi) / 2, 5),
            "seed": seed,
            "achieved_edit_ratio": round(ratio, 5),
            "matched_edit_ratio": target_ratio,
        },
        "n_remask": remask,
        "n_insert_gaps": gaps_n,
    }


def _build_repair_sft_draft(args, tokenizer) -> int:
    from vedi.data.sft_draft_prompt import build_sft_draft_prompt

    if not args.source_manifest:
        raise SystemExit("--source-manifest (vedi_min manifest.jsonl) is required for repair_sft_draft")
    out_dir = Path(args.out_dir) / "repair_sft_draft" / f"seed{args.training_seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    n_rows, drops = 0, 0
    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as sink:
        for line in open(args.source_manifest, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            prompt_with_draft = build_sft_draft_prompt(r["prompt"], r["student_draft"])
            n_p = len(tokenizer(prompt_with_draft, add_special_tokens=False)["input_ids"])
            n_r = len(tokenizer(r["accepted_repair"], add_special_tokens=False)["input_ids"])
            if n_p + n_r > args.max_length:
                drops += 1
            row = {
                "state_id": r["state_id"],
                "task_id": r["task_id"],
                "round": r.get("round", 0),
                "mode": "sft_draft_reconstruction",
                "prompt": prompt_with_draft,
                "accepted_repair": r["accepted_repair"],
                "edit_alignment": r.get("edit_alignment"),
                "provenance": {"method": "repair_sft_draft"},
            }
            encoded = json.dumps(row, ensure_ascii=False) + "\n"
            sink.write(encoded)
            digest.update(encoded.encode("utf-8"))
            n_rows += 1
    summary = {
        "method": "repair_sft_draft",
        "training_seed": args.training_seed,
        "n_rows": n_rows,
        "over_max_length": drops,
        "manifest_sha256": digest.hexdigest(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def _build_reference_edit(args, tokenizer) -> int:
    from vedi.data.sandbox import JudgeKind, Limits, TestCase, assert_node_local, node_local_root
    from vedi.data.taco import build_runnable, runnable_tests
    from vedi.editing.align import align_texts
    from vedi.editing.mask import corrupted_state_for_plan, reconstruct_target
    from vedi.teacher.validate import validate_candidates

    if not args.source_manifest:
        raise SystemExit("--source-manifest (vedi_min manifest.jsonl) is required for reference_edit")
    if getattr(tokenizer, "byte_decoder", None) is None:
        raise SystemExit("reference_edit requires a tokenizer with byte_decoder")

    class _Adapter:
        __slots__ = ("task_id", "fn_name", "tests")

        def __init__(self, task_id, fn_name, tests=None):
            self.task_id, self.fn_name = task_id, fn_name
            self.tests = [
                t if isinstance(t, TestCase)
                else TestCase(stdin=t["stdin"], expected_stdout=t["expected_stdout"])
                for t in (tests or [])
            ]

        @property
        def is_call_based(self):
            return self.fn_name is not None

    problems = {}
    for line in open(args.problems, encoding="utf-8"):
        if line.strip():
            p = json.loads(line)
            problems[p["task_id"]] = p

    run_root = node_local_root()
    assert_node_local(run_root)
    limits = Limits(timeout_seconds=args.per_test_timeout)
    mask_id = int(tokenizer.mask_token_id)

    kept, excluded = [], []
    for line in open(args.source_manifest, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        prov = r.get("provenance") or {}
        if prov.get("target_kind") == "stop" or r["accepted_repair"] == r["student_draft"]:
            row = dict(r)
            row["provenance"] = {**prov, "method": "reference_edit", "target_source": "identity_stop"}
            kept.append(row)
            continue

        p = problems.get(r["task_id"])
        refs = list((p or {}).get("reference_solutions") or [])
        if not refs or p is None:
            excluded.append({"state_id": r["state_id"], "reason": "no_reference_available"})
            continue
        if args.reference_policy == "primary":
            refs = refs[:1]

        adapter = _Adapter(r["task_id"], p.get("fn_name"), p["tests"])
        tests = runnable_tests(adapter)
        replies = ["```python\n" + s.rstrip() + "\n```" for s in refs]
        v = validate_candidates(
            state_id=r["state_id"],
            task_id=r["task_id"],
            student_draft=r["student_draft"],
            candidate_replies=replies,
            candidate_seeds=list(range(len(refs))),
            tests=tests,
            tokenizer=tokenizer,
            judge=JudgeKind(p.get("judge_kind") or "exact"),
            build_runnable=lambda code: build_runnable(adapter, code),
            limits=limits,
            run_root=run_root,
            mask_id=mask_id,
            max_response_tokens=args.max_response_tokens,
            rng=random.Random(f"reference_edit:{r['state_id']}"),
        )
        if v.accepted_repair is None:
            excluded.append({"state_id": r["state_id"], "reason": "no_passing_reference"})
            continue

        target = v.accepted_repair
        n_p = len(tokenizer(r["prompt"], add_special_tokens=False)["input_ids"])
        n_t = len(tokenizer(target, add_special_tokens=False)["input_ids"])
        if n_p + n_t > args.max_length:
            excluded.append({"state_id": r["state_id"], "reason": "reference_too_long"})
            continue
        plan = align_texts(r["student_draft"], target, tokenizer)
        recon = reconstruct_target(plan, corrupted_state_for_plan(plan, mask_id=mask_id))
        if tuple(recon) != tuple(plan.target_ids):
            excluded.append({"state_id": r["state_id"], "reason": "alignment_failure"})
            continue

        w = v.candidates[v.accepted_index]
        row = dict(r)
        row["accepted_repair"] = target
        row["teacher_candidates"] = [c.to_json() for c in v.candidates]
        row["teacher_model"] = "dataset_reference"
        row["teacher_request_hash"] = None
        row["tests_passed"] = True
        row["edit_alignment"] = {
            "edit_cost": v.edit_cost,
            "changed_ast_statements": w.changed_ast_statements,
            "changed_tokens": w.changed_tokens,
            "token_edit_distance": w.token_edit_distance,
            "normalized_edit_ratio": w.normalized_edit_ratio,
            "repair_category": w.repair_category,
            "n_keep": w.n_keep,
            "n_remask": w.n_remask,
            "n_delete": w.n_delete,
            "n_insert": w.n_insert,
            "accepted_index": v.accepted_index,
        }
        row["provenance"] = {
            **prov,
            "method": "reference_edit",
            "target_source": "dataset_reference",
            "reference_policy": args.reference_policy,
        }
        kept.append(row)

    out_dir = Path(args.out_dir) / "reference_edit" / f"seed{args.training_seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as sink:
        for row in kept:
            line = json.dumps(row, ensure_ascii=False) + "\n"
            sink.write(line)
            digest.update(line.encode("utf-8"))
    with open(out_dir / "excluded.jsonl", "w", encoding="utf-8") as sink:
        for e in excluded:
            sink.write(json.dumps(e, ensure_ascii=False) + "\n")
    summary = {
        "method": "reference_edit",
        "reference_policy": args.reference_policy,
        "n_kept": len(kept),
        "n_excluded": len(excluded),
        "manifest_sha256": digest.hexdigest(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--states-dir", default=None, help="Directory with shard_*/states.jsonl")
    parser.add_argument("--stop-dir", default=None, help="Directory with identity states.jsonl")
    parser.add_argument("--source-manifest", default=None, help="Existing vedi_min manifest (for repair_sft_draft / reference_edit)")
    parser.add_argument("--problems", required=True)
    parser.add_argument("--student-checkpoint", required=True)
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--max-response-tokens", type=int, default=768)
    parser.add_argument("--per-test-timeout", type=float, default=10.0)
    parser.add_argument("--reference-policy", default="primary", choices=["primary", "closest_valid"])
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.student_checkpoint, trust_remote_code=True)

    if args.method == "repair_sft_draft":
        return _build_repair_sft_draft(args, tokenizer)
    if args.method == "reference_edit":
        return _build_reference_edit(args, tokenizer)

    if not args.states_dir or not args.stop_dir:
        parser.error("--states-dir and --stop-dir are required for this method")

    split_of, prompts = {}, {}
    for line in open(args.problems, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            split_of[r["task_id"]] = r.get("split") or "?"
            prompts[r["task_id"]] = r["prompt"]

    process, torch_mod = None, None
    if args.method == "synthetic_corruption":
        import torch as _torch
        from flexmdm.trainer import FlexMDMProcess

        torch_mod = _torch
        process = FlexMDMProcess(
            vocab_size=len(tokenizer),
            mask_id=int(tokenizer.mask_token_id),
            pad_id=int(tokenizer.pad_token_id),
            max_len=768,
            insertion_schedule="power",
            insertion_exponent=1.7,
            unmasking_schedule="power",
            unmasking_exponent=2.89,
        )

    rows, extras = [], collections.Counter()
    ratio_pairs = []
    for record in _load_states(args.states_dir, split_of, "train"):
        pool = _usable_candidates(record)
        if not pool:
            extras["skipped_no_valid"] += 1
            continue
        row = dict(record)
        if args.method == "vedi_min":
            if record.get("accepted_repair") is None:
                extras["skipped_no_accept"] += 1
                continue
        elif args.method == "vedi_random":
            rng = random.Random(_choice_seed(args.training_seed, record["state_id"]))
            pick = rng.choice(pool)
            best = min(pool, key=lambda c: (c["edit_cost"], c["index"]))
            row["accepted_repair"] = pick["code"]
            row["edit_alignment"] = {
                **{
                    k: pick.get(k)
                    for k in (
                        "edit_cost", "token_edit_distance", "normalized_edit_ratio",
                        "repair_category", "n_keep", "n_remask", "n_delete", "n_insert",
                    )
                },
                "accepted_index": pick["index"],
                "selection": "uniform_random",
                "training_seed": args.training_seed,
                "same_as_min": pick["index"] == best["index"],
            }
            extras["same_as_min"] += int(row["edit_alignment"]["same_as_min"])
        elif args.method == "repair_sft":
            if record.get("accepted_repair") is None:
                extras["skipped_no_accept"] += 1
                continue
            row = {
                "state_id": record["state_id"],
                "task_id": record["task_id"],
                "round": 0,
                "mode": "sft_reconstruction",
                "prompt": prompts[record["task_id"]],
                "accepted_repair": record["accepted_repair"],
                "edit_alignment": record["edit_alignment"],
                "provenance": {"method": "repair_sft"},
            }
        elif args.method == "synthetic_corruption":
            if record.get("accepted_repair") is None:
                extras["skipped_no_accept"] += 1
                continue
            built = _build_synthetic(record, tokenizer, process, torch_mod, args.training_seed)
            if built is None:
                extras["skipped_unbuildable"] += 1
                continue
            row["provenance"] = {
                **(row.get("provenance") or {}),
                "method": "synthetic_corruption",
                "synthetic_plan": built["synthetic_plan"],
                "n_remask": built["n_remask"],
                "n_insert_gaps": built["n_insert_gaps"],
            }
            ratio_pairs.append((
                built["synthetic_plan"]["matched_edit_ratio"],
                built["synthetic_plan"]["achieved_edit_ratio"],
            ))
        rows.append(row)

    stop_rows = []
    for line in open(Path(args.stop_dir) / "states.jsonl", encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if split_of.get(r["task_id"]) == "train":
                stop_rows.append(r)

    out_dir = Path(args.out_dir) / args.method / f"seed{args.training_seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as sink:
        for row in rows + stop_rows:
            line = json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            sink.write(line)
            digest.update(line.encode("utf-8"))

    summary = {
        "method": args.method,
        "training_seed": args.training_seed,
        "split": "train",
        "n_repair_rows": len(rows),
        "n_stop_rows": len(stop_rows),
        "extras": dict(extras),
        "bookkeeping": _bookkeeping([r for r in rows if r.get("accepted_repair")], tokenizer),
        "manifest_sha256": digest.hexdigest(),
        "code_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
    }
    if ratio_pairs:
        err = [abs(a - b) for a, b in ratio_pairs]
        summary["severity_match"] = {
            "n": len(err),
            "abs_ratio_error_p50": round(statistics.median(err), 5),
            "abs_ratio_error_p90": round(sorted(err)[int(0.9 * len(err))], 5),
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
