#!/usr/bin/env python
"""Generate HumanEval(+) and MBPP(+) benchmark completions for exported checkpoints.

Wraps the patched FlexMDM evaluation harness (`third_party/genuine-any-order/FlexMDM`)
to support all three backbone families from the paper:
  - flexmdm : standard FlexMDM evaluation harness (Table 6)
  - dreamon : DreamOn evaluation with optional `crop_head` sampler acceleration (Table 6)
  - dream   : Fixed-length Dream-Coder / DiffuCoder with Fast-dLLM dual cache (Table 12)

Any extra flags after the wrapper flags are forwarded verbatim to
`evals.humaneval_compare.generate`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLEX = ROOT / "third_party" / "genuine-any-order" / "FlexMDM"
MARKER = "DREAMON_SAMPLER.json"


def _claim_dreamon_root(output_root: str, provenance: dict) -> None:
    marker = os.path.join(output_root, MARKER)
    if os.path.isfile(marker):
        with open(marker, encoding="utf-8") as handle:
            held = json.load(handle)
        if held != provenance:
            raise SystemExit(f"{output_root} was generated with {held}; refusing {provenance}")
        return
    os.makedirs(output_root, exist_ok=True)
    with open(marker, "w", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2, sort_keys=True)


def _run_dreamon(wrapper_args, passthrough: list[str]) -> int:
    sys.path[:0] = [str(ROOT / "src"), str(FLEX)]
    from evals.humaneval_compare import generate as harness
    from vedi.sampling import fast_dreamon

    prov = fast_dreamon.provenance(wrapper_args.dreamon_sampler)
    orig_parse = harness.parse_args

    def parse_and_claim():
        args = orig_parse()
        _claim_dreamon_root(args.output_root, prov)
        return args

    orig_unit = harness.run_dreamon_unit
    installed = set()

    def wrapped_unit(**kw):
        model = kw["model"]
        if id(model) not in installed:
            fast_dreamon.install(model, wrapper_args.dreamon_sampler)
            installed.add(id(model))
        return orig_unit(**kw)

    orig_save = harness._save_with_insertion_masks

    def save_with_prov(*a, **kw):
        if "meta" in kw and isinstance(kw["meta"], dict):
            kw["meta"] = {**kw["meta"], **prov}
        return orig_save(*a, **kw)

    harness.parse_args = parse_and_claim
    harness.run_dreamon_unit = wrapped_unit
    harness._save_with_insertion_masks = save_with_prov

    os.chdir(FLEX)
    sys.argv = [sys.argv[0]] + passthrough
    harness.main()
    return 0


def _run_fixed_dream(wrapper_args, passthrough: list[str]) -> int:
    sys.path[:0] = [str(ROOT / "src"), str(FLEX)]
    import torch
    from evals.humaneval_compare import generate as G

    gen_extra = (
        {"block_length": wrapper_args.block_length, "dual_cache": wrapper_args.cache == "dual"}
        if wrapper_args.dream_sampler == "fastdllm"
        else {}
    )
    fastdllm_commit = None
    if wrapper_args.dream_sampler == "fastdllm":
        from vedi.sampling.fastdllm_dream import FAST_DLLM_COMMIT, load_fastdllm_dream

        fastdllm_commit = FAST_DLLM_COMMIT

        class _FastAutoModel:
            @staticmethod
            def from_pretrained(path, **_kw):
                return load_fastdllm_dream(path, "cuda")

        G.AutoModel = _FastAutoModel

    def run_dream_fixed_unit(
        *, task, alg, args, model, tokenizer, device, tokenizer_source, gen_dataset
    ) -> None:
        if tokenizer.convert_tokens_to_ids("<|expand|>") not in (None, tokenizer.unk_token_id):
            raise RuntimeError("Tokenizer carries <|expand|>; expected a fixed-length Dream model")
        prompt_style = G.dreamcoder_prompt_style_for(gen_dataset)
        input_ids_1, _attn_1, prompt_len = G.encode_dreamcoder_prompt(
            tokenizer, task.prompt, add_bos=True, prompt_style=prompt_style
        )
        mask_id, eos_id = int(tokenizer.mask_token_id), int(tokenizer.eos_token_id)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id)
        canvas = int(wrapper_args.canvas)
        steps = (
            int(wrapper_args.steps)
            if wrapper_args.steps
            else int(math.ceil(canvas * float(wrapper_args.steps_per_token)))
        )
        total_len = prompt_len + canvas
        init_full = torch.full((1, total_len), mask_id, dtype=torch.long)
        init_full[0, :prompt_len] = input_ids_1[0]
        init_attn = torch.ones((1, total_len), dtype=torch.bool)
        meta_base = {
            "task_id": task.task_id,
            "task_index": task.index,
            "entry_point": task.entry_point,
            "dataset": gen_dataset,
            "model": "dreamcoder",
            "alg": alg,
            "alg_temp": 0.0,
            "temperature": float(args.temperature),
            "top_p": float(args.top_p),
            "canvas": canvas,
            "steps": steps,
            "max_new_tokens": canvas,
            "max_length": total_len,
            "batch_size": 1,
            "dreamcoder_model": args.dreamcoder_model,
            "checkpoint_dir": args.dreamcoder_model,
            "dreamcoder_prompt_style": prompt_style,
            "tokenizer_source": tokenizer_source,
            "decode": "cut_at_first_eos",
            "sampler": wrapper_args.dream_sampler,
            **(
                {
                    "fastdllm_commit": fastdllm_commit,
                    "block_length": wrapper_args.block_length,
                    "cache": wrapper_args.cache,
                }
                if wrapper_args.dream_sampler == "fastdllm"
                else {}
            ),
        }
        base_seed = G.stable_seed(task.task_id, "dreamcoder", alg)
        for k in range(args.n_samples):
            torch.manual_seed(base_seed + k)
            t0 = time.time()
            gen = model.diffusion_generate(
                input_ids_1.to(device),
                max_new_tokens=canvas,
                steps=steps,
                temperature=float(args.temperature),
                top_p=float(args.top_p),
                top_k=None,
                alg=alg,
                alg_temp=0.0,
                return_dict_in_generate=True,
                output_history=False,
                **gen_extra,
            )
            elapsed = time.time() - t0
            seq = gen.sequences[0].tolist()
            assert len(seq) == total_len and seq[:prompt_len] == input_ids_1[0].tolist()
            tail = seq[prompt_len:]
            eos_found = eos_id in tail
            end = tail.index(eos_id) if eos_found else len(tail)
            final = torch.tensor([seq], dtype=torch.long)
            final_attn = torch.zeros((1, total_len), dtype=torch.bool)
            final_attn[0, : prompt_len + end] = True
            sequences = G.stack_trajectory([init_full, final])
            attn_masks = G.stack_attention([init_attn, final_attn])
            ins_masks = torch.zeros((2, 1, total_len), dtype=torch.bool)
            rec_path = G.record_path(args.output_root, gen_dataset, task.task_id, "dreamcoder", alg, k)
            G._save_with_insertion_masks(
                rec_path,
                prompt=task.prompt,
                prompt_len=prompt_len,
                sequences=sequences[:, 0, :].contiguous(),
                attention_masks=attn_masks[:, 0, :].contiguous(),
                insertion_masks=ins_masks[:, 0, :].contiguous(),
                mask_id=mask_id,
                pad_id=pad_id,
                meta={
                    **meta_base,
                    "sample_k": int(k),
                    "insertion_masks_stored": True,
                    "wall_s": round(elapsed, 3),
                    "response_len": int(end),
                    "eos_found": bool(eos_found),
                    "masks_remaining": int(sum(1 for t in tail if t == mask_id)),
                },
            )
            print(
                f"[eval:dream] {gen_dataset}/{task.task_id} sample={k} "
                f"resp_len={end} eos={eos_found} ({elapsed:.1f}s)",
                flush=True,
            )
            del gen
            torch.cuda.empty_cache()

    G.run_dreamcoder_unit = run_dream_fixed_unit
    os.chdir(FLEX)
    sys.argv = [sys.argv[0]] + passthrough
    G.main()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, add_help=True)
    parser.add_argument("--backbone", required=True, choices=["flexmdm", "dreamon", "dream"])
    parser.add_argument("--dreamon-sampler", default="upstream", choices=["upstream", "crop_head"])
    parser.add_argument("--dream-sampler", default="fastdllm", choices=["official", "fastdllm"])
    parser.add_argument("--canvas", type=int, default=512)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--steps-per-token", type=float, default=1.0)
    parser.add_argument("--block-length", type=int, default=32)
    parser.add_argument("--cache", default="dual", choices=["dual", "prefix"])
    args, passthrough = parser.parse_known_args(argv)

    if not FLEX.is_dir():
        raise SystemExit(
            f"FlexMDM evaluation harness not found at {FLEX}. See third_party/README.md."
        )

    if args.backbone == "dreamon":
        return _run_dreamon(args, passthrough)
    if args.backbone == "dream":
        return _run_fixed_dream(args, passthrough)

    sys.path.insert(0, str(FLEX))
    from evals.humaneval_compare import generate as harness

    os.chdir(FLEX)
    sys.argv = [sys.argv[0]] + passthrough
    harness.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
