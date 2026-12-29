"""Fixed-length Dream-Coder / DiffuCoder backend for TACO draft generation (Appendix B.5).

Writes `DraftRecord` JSONL consumed by the standard scoring and repair pipeline.
Generates on a fixed response canvas of length `canvas` (512 tokens in Appendix B.5)
using `diffusion_generate` (optionally accelerated via Fast-dLLM dual cache), and
reads the decoded response up to the first EOS token.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import torch

_ROOT = Path(__file__).resolve().parents[3]
for p in (str(_ROOT / "third_party" / "genuine-any-order" / "FlexMDM"),):
    if p not in sys.path:
        sys.path.insert(0, p)

from .initial import DraftRecord, draft_seed, prepare_resume  # noqa: E402

FENCE = "```"


def sampling_for_dream(*, canvas: int, steps_per_token: float, temperature: float, top_p: float,
                       batch_samples: bool) -> dict[str, Any]:
    return {
        "backbone": "dream",
        "canvas": int(canvas),
        "steps_per_token": float(steps_per_token),
        "prompt_style": "raw",
        "alg": "entropy",
        "alg_temp": 0.0,
        "temperature": float(temperature),
        "top_p": float(top_p),
        "eos_penalty": 0.0,
        "decode": "cut_at_first_eos",
        "batch_samples": bool(batch_samples),
        "torch_dtype": "bfloat16",
        "attn_implementation": "sdpa",
    }


def fence_info(tok, resp_ids: list[int]) -> dict[str, Any]:
    """Where the code block closes: the first "```" in the decoded response (the prompt opened the fence)."""
    text = tok.decode(resp_ids, skip_special_tokens=True)
    cut = text.find(FENCE)
    if cut < 0:
        return {"fence_closed": False, "code_chars": len(text), "code_tokens": len(resp_ids)}
    code = text[:cut]
    return {"fence_closed": True, "code_chars": len(code),
            "code_tokens": len(tok(code, add_special_tokens=False)["input_ids"])}


@torch.no_grad()
def generate_shard_dream(
    problems: Sequence[dict],
    *,
    checkpoint: str,
    corpus_digest: str,
    out_path: str | Path,
    samples_per_prompt: int = 1,
    canvas: int = 512,
    steps_per_token: float = 1.0,
    temperature: float = 0.1,
    top_p: float = 0.9,
    allowed_tasks: set[str] | None = None,
    match_canvas: int | None = None,
    batch_samples: bool = False,
    steps: int | None = None,
    sampler: str = "official",
    block_length: int = 32,
    dual_cache: bool = True,
    device: str = "cuda",
    log_every: int = 10,
) -> dict[str, Any]:
    from transformers import AutoModel, AutoTokenizer
    from evals.humaneval_compare.common import encode_dreamcoder_prompt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sampling = sampling_for_dream(canvas=canvas, steps_per_token=steps_per_token, temperature=temperature,
                                  top_p=top_p, batch_samples=batch_samples)
    sampling["match_canvas"] = match_canvas
    sampling["steps_fixed"] = int(steps) if steps else None
    sampling["sampler"] = sampler
    if sampler == "fastdllm":
        from .fastdllm_dream import FAST_DLLM_COMMIT
        sampling.update(fastdllm_commit=FAST_DLLM_COMMIT, block_length=int(block_length), dual_cache=bool(dual_cache),
                        cache="dual" if dual_cache else "prefix")
    stratum = f"dream_fixed_R{int(canvas)}"
    done = prepare_resume(out_path)
    if done:
        print(f"[dream] resuming: {len(done)} drafts already present", flush=True)

    if sampler == "fastdllm":
        from .fastdllm_dream import load_fastdllm_dream
        model = load_fastdllm_dream(checkpoint, device)
    elif sampler == "official":
        model = AutoModel.from_pretrained(checkpoint, torch_dtype=torch.bfloat16,
                                          trust_remote_code=True, attn_implementation="sdpa").eval().to(device)
    else:
        raise ValueError(sampler)
    gen_extra = {"block_length": int(block_length), "dual_cache": bool(dual_cache)} if sampler == "fastdllm" else {}
    tok = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    if tok.convert_tokens_to_ids("<|expand|>") not in (None, tok.unk_token_id) or getattr(model.config, "expand_token_id", None):
        raise RuntimeError("checkpoint carries <|expand|>: a DreamOn model, not fixed-length Dream")
    mask_id, eos_id = int(tok.mask_token_id), int(tok.eos_token_id)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)

    stats = {"n_problems": len(problems), "n_generated": 0, "n_skipped": 0, "n_not_allowed": 0,
             "n_flex_over_length": 0, "n_eos_missing": 0, "n_fence_open": 0, "n_empty": 0, "wall_seconds": 0.0,
             "gpu_seconds_generate": 0.0, "peak_gpu_gib": 0.0, "backbone": "dream", "stratum": stratum}
    torch.cuda.reset_peak_memory_stats()
    started = time.time()
    with open(out_path, "a", encoding="utf-8", newline="") as sink:
        for position, problem in enumerate(problems, 1):
            task_id = problem["task_id"]
            if allowed_tasks is not None and task_id not in allowed_tasks:
                stats["n_not_allowed"] += samples_per_prompt
                continue
            todo = [k for k in range(samples_per_prompt) if (task_id, k) not in done]
            if not todo:
                stats["n_skipped"] += samples_per_prompt
                continue
            if batch_samples and len(todo) != samples_per_prompt:
                raise RuntimeError(f"{task_id}: partial batch on resume ({todo}); delete the task's rows and rerun")
            R_t, flex_slots = int(canvas), None
            if match_canvas:
                from .initial import encode_prompt as flex_encode_prompt, response_slots as flex_response_slots
                try:
                    _i, _m, flex_boundary = flex_encode_prompt(
                        tok, problem["prompt"], pad_id=pad_id, max_length=int(match_canvas), batch=1)
                except ValueError:
                    stats["n_flex_over_length"] += len(todo); continue
                flex_slots = flex_response_slots(flex_boundary, int(match_canvas))
                R_t = min(int(canvas), int(flex_slots))
                if R_t < 2:
                    stats["n_flex_over_length"] += len(todo); continue
            n_steps = int(steps) if steps else int(math.ceil(R_t * float(steps_per_token)))
            ids_1, _attn, prompt_len = encode_dreamcoder_prompt(tok, problem["prompt"], add_bos=True, prompt_style="raw")
            n_prompt_tokens = len(tok(problem["prompt"], add_special_tokens=False)["input_ids"])
            groups = [todo] if batch_samples else [[k] for k in todo]
            for group in groups:
                seed = draft_seed(corpus_digest, task_id, group[0])
                torch.manual_seed(seed)
                x = ids_1.repeat(len(group), 1).to(device)
                t0 = time.time()
                gen = model.diffusion_generate(
                    x, max_new_tokens=R_t, steps=n_steps, temperature=float(temperature), top_p=float(top_p),
                    top_k=None, alg="entropy", alg_temp=0.0, return_dict_in_generate=True, output_history=False, **gen_extra)
                elapsed = time.time() - t0
                stats["gpu_seconds_generate"] += elapsed
                for row, draft_index in enumerate(group):
                    seq = gen.sequences[row].tolist()
                    assert len(seq) == prompt_len + R_t and seq[:prompt_len] == ids_1[0].tolist(), "canvas/prompt not preserved"
                    tail = seq[prompt_len:]
                    eos_found = eos_id in tail
                    end = tail.index(eos_id) if eos_found else len(tail)
                    resp = tail[:end]
                    text = tok.decode(resp, skip_special_tokens=True)
                    fi = fence_info(tok, resp)
                    stats["n_eos_missing"] += int(not eos_found)
                    stats["n_fence_open"] += int(not fi["fence_closed"])
                    stats["n_empty"] += int(not text.strip())
                    record = DraftRecord(
                        task_id=task_id, draft_index=draft_index, corpus_digest=corpus_digest,
                        student_checkpoint=checkpoint, draft_text=text,
                        n_response_tokens=len(resp), seed=seed, wall_seconds=round(elapsed / len(group), 3),
                        n_forward_passes=int(getattr(model, "_fastdllm_forwards", n_steps)),
                        sampling={**sampling, "canvas_task": R_t, "steps_task": n_steps, "flexmdm_slots": flex_slots,
                                  "batch_rows": len(group), "batch_row": row, "batch_wall_seconds": round(elapsed, 3),
                                  "eos_found": bool(eos_found), "masks_remaining": int(sum(1 for t in tail if t == mask_id)),
                                  "non_eos_after_first_eos": int(sum(1 for t in tail[end:] if t != eos_id)), **fi},
                        prompt_token_count=n_prompt_tokens, prompt_boundary=int(prompt_len),
                        response_slot_count=R_t, unused_response_slots=max(0, R_t - len(resp)),
                        slot_exhausted=not eos_found, generation_seed=seed, generation_stratum=stratum,
                    )
                    sink.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")
                    stats["n_generated"] += 1
                sink.flush()
                del gen
            if position % log_every == 0:
                el = time.time() - started
                print(f"[dream] {position}/{len(problems)} problems, {stats['n_generated']} drafts, "
                      f"{el:.0f}s ({el / max(1, stats['n_generated']):.2f} s/draft)", flush=True)
    stats["wall_seconds"] = round(time.time() - started, 1)
    stats["gpu_seconds_generate"] = round(stats["gpu_seconds_generate"], 1)
    stats["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    return stats


__all__ = ["generate_shard_dream", "sampling_for_dream", "fence_info"]
