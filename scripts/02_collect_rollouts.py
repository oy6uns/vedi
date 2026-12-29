#!/usr/bin/env python
"""Collect student rollouts (train failure collection, validation selection, or TACO test).

Supports all three backbone families from the paper:
  - flexmdm : FlexMDM (8B) variable-length diffusion model
  - dreamon : DreamOn (7B) variable-length diffusion model
  - dream   : Fixed-length Dream-Coder (7B) or DiffuCoder (7B) (Appendix B.5)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vedi.data.jsonl import read_jsonl  # noqa: E402
from vedi.sampling.initial import generate_shard, shard  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backbone", default="flexmdm", choices=["flexmdm", "dreamon", "dream"])
    p.add_argument("--problems", required=True)
    p.add_argument("--corpus-digest", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--samples-per-prompt", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument(
        "--allowed-tasks",
        default=None,
        help="Optional text file (one task_id per line) restricting generation to those tasks",
    )

    # FlexMDM options
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=768)
    p.add_argument("--attn-implementation", default=None)
    p.add_argument(
        "--flexmdm-sampler",
        default="upstream",
        choices=["upstream", "vec_cap", "crop", "fast"],
    )
    p.add_argument("--flexmdm-crop-bucket", type=int, default=32)

    # DreamOn options
    p.add_argument("--dreamon-init-masks", type=int, default=128)
    p.add_argument("--dreamon-expand-budget", type=int, default=128)
    p.add_argument("--dreamon-alg-temp", type=float, default=0.0)
    p.add_argument("--dreamon-temperature", type=float, default=0.1)
    p.add_argument("--dreamon-top-p", type=float, default=0.9)
    p.add_argument(
        "--dreamon-match-canvas",
        type=int,
        default=None,
        help="Cap DreamOn response slots to not exceed FlexMDM under this sequence budget (e.g. 768)",
    )
    p.add_argument("--dreamon-sampler", default="upstream", choices=["upstream", "crop_head"])
    p.add_argument(
        "--draft-index-offset",
        type=int,
        default=0,
        help="Starting draft_index for multi-pass DreamOn collection (e.g. 0 for T=0.1, 1 for T=0.3)",
    )

    # Fixed-length Dream-Coder / DiffuCoder options (Appendix B.5)
    p.add_argument("--canvas", type=int, default=512)
    p.add_argument("--steps", type=int, default=512)
    p.add_argument("--steps-per-token", type=float, default=1.0)
    p.add_argument("--dream-sampler", default="fastdllm", choices=["official", "fastdllm"])
    p.add_argument("--block-length", type=int, default=32)
    p.add_argument("--cache", default="dual", choices=["dual", "prefix"])
    p.add_argument("--temperature", type=float, default=0.3)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--batch-samples", action="store_true")

    a = p.parse_args(argv)

    problems = read_jsonl(a.problems)
    problems.sort(key=lambda r: r["task_id"])
    if a.limit:
        problems = problems[: a.limit]
    mine = shard(problems, a.shard_index, a.num_shards)
    print(
        f"[rollout:{a.backbone}] shard {a.shard_index}/{a.num_shards}: "
        f"{len(mine)} of {len(problems)} problems",
        flush=True,
    )

    allowed = None
    if a.allowed_tasks:
        allowed = {ln.strip() for ln in open(a.allowed_tasks, encoding="utf-8") if ln.strip()}
        print(f"[rollout:{a.backbone}] restricting to {len(allowed)} allowed tasks", flush=True)

    out = Path(a.out_dir) / f"drafts_{a.corpus_digest[:12]}_shard{a.shard_index:03d}.jsonl"
    if a.backbone == "dreamon":
        from vedi.sampling.initial_dreamon import generate_shard_dreamon

        stats = generate_shard_dreamon(
            mine,
            checkpoint=a.checkpoint,
            corpus_digest=a.corpus_digest,
            out_path=out,
            samples_per_prompt=a.samples_per_prompt,
            init_masks=a.dreamon_init_masks,
            expand_budget=a.dreamon_expand_budget,
            alg_temp=a.dreamon_alg_temp,
            allowed_tasks=allowed,
            match_canvas=a.dreamon_match_canvas,
            temperature=a.dreamon_temperature,
            top_p=a.dreamon_top_p,
            draft_index_offset=a.draft_index_offset,
            sampler_level=a.dreamon_sampler,
        )
    elif a.backbone == "dream":
        from vedi.sampling.initial_dream import generate_shard_dream

        stats = generate_shard_dream(
            mine,
            checkpoint=a.checkpoint,
            corpus_digest=a.corpus_digest,
            out_path=out,
            samples_per_prompt=a.samples_per_prompt,
            canvas=a.canvas,
            steps_per_token=a.steps_per_token,
            temperature=a.temperature,
            top_p=a.top_p,
            allowed_tasks=allowed,
            match_canvas=None,
            batch_samples=a.batch_samples,
            steps=a.steps or None,
            sampler=a.dream_sampler,
            block_length=a.block_length,
            dual_cache=a.cache == "dual",
        )
    else:
        if allowed is not None:
            mine = [r for r in mine if r["task_id"] in allowed]
        stats = generate_shard(
            mine,
            checkpoint=a.checkpoint,
            corpus_digest=a.corpus_digest,
            out_path=out,
            samples_per_prompt=a.samples_per_prompt,
            batch_size=a.batch_size,
            max_length=a.max_length,
            attn_implementation=a.attn_implementation,
            sampler_level=a.flexmdm_sampler,
            crop_bucket=a.flexmdm_crop_bucket,
        )

    print(json.dumps({"shard": a.shard_index, "out": str(out), **stats}, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
