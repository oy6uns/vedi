"""DreamOn-v0-7B backend for student draft generation (Section 4.1).

Writes the SAME `DraftRecord` JSONL as `initial.generate_shard`, so
`scripts/03_score_rollouts.py`, `scripts/04_teacher_repair.py`, and
`scripts/05_build_dataset.py` consume it unchanged. Only the generator differs:

* input  = [bos] + prompt + K x [mask] + [eos]   (DreamOn's documented infilling
  frame with an empty suffix). The TACO prompt is the project's canonical
  `render_prompt` output -- it already carries an instruction and opens a
  ```python fence, i.e. the same structure the Dream-Coder instruct wrapper
  adds for HumanEval -- so NO extra wrapper is applied (raw). The student
  therefore sees the exact same prompt FlexMDM sees.
* generation ends when no mask remains; DreamOn grows via <|expand|> and
  shrinks by predicting EOS at a mask (EOS doubles as the delete signal, so a
  surviving EOS is always the terminal one). response = [prompt_len : first EOS).
* batch 1 (DreamOn's sampler hard-codes x[0]); one draft per call, so
  `generation_seed == seed` exactly.
* `--allowed-tasks`: restrict to the task ids a reference run could attempt
  (FlexMDM's 768-token canvas skipped long prompts; DreamOn's 2048 context
  would otherwise attempt extra, harder tasks and change the denominator).

Protocol constants (K, expand_budget, alg_temp) follow Table 6 and are
recorded in every draft's `sampling` dict.
"""
from __future__ import annotations

import json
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

DREAMON_CONTEXT = 2048


class _ForwardCounter:
    def __init__(self, module):
        self.n = 0
        self._h = module.register_forward_pre_hook(lambda *a: self._inc())

    def _inc(self):
        self.n += 1

    def remove(self):
        self._h.remove()


def sampling_for_dreamon(*, init_masks: int, expand_budget: int, alg_temp: float,
                         temperature: float, top_p: float) -> dict[str, Any]:
    return {
        "backbone": "dreamon",
        "init_masks": int(init_masks),
        "expand_budget": int(expand_budget),
        "prompt_style": "raw",
        "alg": "entropy",
        "alg_temp": float(alg_temp),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "number_transfer_tokens": 1,
        "pad_delete_to_right": False,
        "torch_dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "max_context": DREAMON_CONTEXT,
    }


def _refuse_mixed_sampler(path: Path, sampler_level: str) -> None:
    """A shard holds drafts from one DreamOn sampler level only."""
    with open(path, "r", encoding="utf-8") as handle:
        first = json.loads(handle.readline())
    held = first.get("sampling", {}).get("dreamon_sampler", "upstream")
    if held != sampler_level:
        raise RuntimeError(f"{path} holds drafts from DreamOn sampler {held!r}; refusing to append drafts "
                           f"from {sampler_level!r}. Use a fresh --out-dir.")


def stratum_name_dreamon(init_masks: int, expand_budget: int) -> str:
    return f"dreamon_K{int(init_masks)}_b{int(expand_budget)}"


@torch.no_grad()
def generate_shard_dreamon(
    problems: Sequence[dict],
    *,
    checkpoint: str,
    corpus_digest: str,
    out_path: str | Path,
    samples_per_prompt: int = 2,
    init_masks: int = 128,
    expand_budget: int = 128,
    alg_temp: float = 0.0,
    temperature: float = 0.1,
    top_p: float = 0.9,
    allowed_tasks: set[str] | None = None,
    match_canvas: int | None = None,
    draft_index_offset: int = 0,
    device: str = "cuda",
    log_every: int = 10,
    sampler_level: str = "upstream",
) -> dict[str, Any]:
    from transformers import AutoModel, AutoTokenizer
    from evals.humaneval_compare.common import encode_dreamcoder_prompt
    from .initial import encode_prompt as flex_encode_prompt, response_slots as flex_response_slots

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sampling = sampling_for_dreamon(init_masks=init_masks, expand_budget=expand_budget,
                                    alg_temp=alg_temp, temperature=temperature, top_p=top_p)
    stratum = stratum_name_dreamon(init_masks, expand_budget)
    done = prepare_resume(out_path)
    if done:
        _refuse_mixed_sampler(out_path, sampler_level)
        print(f"[dreamon] resuming: {len(done)} drafts already present", flush=True)

    model = AutoModel.from_pretrained(checkpoint, torch_dtype=torch.bfloat16,
                                      trust_remote_code=True, attn_implementation="sdpa").eval().to(device)
    tok = AutoTokenizer.from_pretrained(checkpoint, trust_remote_code=True)
    # crop_head changes some long-canvas drafts, so every non-upstream draft records its level.
    from .fast_dreamon import install, provenance
    install(model, sampler_level)
    if sampler_level != "upstream":
        sampling.update(provenance(sampler_level))
    mask_id, eos_id = int(tok.mask_token_id), int(tok.eos_token_id)
    if tok.convert_tokens_to_ids("<|expand|>") in (None, tok.unk_token_id):
        raise RuntimeError("tokenizer lacks <|expand|>: not a DreamOn checkpoint")
    K, budget = int(init_masks), int(expand_budget)

    sampling["match_canvas"] = match_canvas
    stats = {"n_problems": len(problems), "n_generated": 0, "n_skipped": 0,
             "n_over_length": 0, "n_not_allowed": 0, "n_flex_over_length": 0, "wall_seconds": 0.0,
             "backbone": "dreamon", "stratum": stratum, "draft_index_offset": int(draft_index_offset)}
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else eos_id)
    started = time.time()

    with open(out_path, "a", encoding="utf-8", newline="") as sink:
        for position, problem in enumerate(problems, 1):
            task_id = problem["task_id"]
            if allowed_tasks is not None and task_id not in allowed_tasks:
                stats["n_not_allowed"] += samples_per_prompt
                continue
            # Multi-pass collection: a second rollout pass (other temperature) writes draft_index
            # offset.., so (task_id, draft_index) stays unique across passes and the
            # merged corpus has indices {0,1} per task exactly like FlexMDM's spp=2.
            todo = [k for k in range(int(draft_index_offset), int(draft_index_offset) + samples_per_prompt)
                    if (task_id, k) not in done]
            if not todo:
                stats["n_skipped"] += samples_per_prompt
                continue

            K_t, b_t, flex_slots = K, budget, None
            if match_canvas:
                # Match canvas: never more response capacity than FlexMDM had for this task.
                try:
                    _i, _m, flex_boundary = flex_encode_prompt(
                        tok, problem["prompt"], pad_id=pad_id, max_length=int(match_canvas), batch=1)
                except ValueError:
                    stats["n_flex_over_length"] += len(todo); continue
                flex_slots = flex_response_slots(flex_boundary, int(match_canvas))
                total = min(K + budget, flex_slots)
                if total < 2:
                    stats["n_flex_over_length"] += len(todo); continue
                K_t = (total + 1) // 2; b_t = total - K_t
            ids_1, _attn, prompt_len = encode_dreamcoder_prompt(
                tok, problem["prompt"], add_bos=True, prompt_style="raw")
            prompt_ids = ids_1[0].tolist()
            inp = prompt_ids + [mask_id] * K_t + [eos_id]
            total_len = len(inp) + b_t
            if total_len > DREAMON_CONTEXT:
                stats["n_over_length"] += len(todo)
                continue
            n_prompt_tokens = len(tok(problem["prompt"], add_special_tokens=False)["input_ids"])
            slots = K_t + b_t  # the most a response can occupy

            for draft_index in todo:
                seed = draft_seed(corpus_digest, task_id, draft_index)
                torch.manual_seed(seed)
                x = torch.tensor([inp], dtype=torch.long, device=device)
                counter = _ForwardCounter(model)
                t0 = time.time()
                gen = model.diffusion_generate(
                    x, temperature=float(temperature), top_p=float(top_p), top_k=None,
                    alg="entropy", alg_temp=float(alg_temp),
                    max_new_tokens=K_t + b_t, expand_budget=b_t,
                    number_transfer_tokens=1, pad_delete_to_right=False,
                    return_dict_in_generate=True, output_history=True,
                )
                elapsed = time.time() - t0
                n_fwd = counter.n
                counter.remove()
                seq = gen.sequences[0].tolist()[:total_len]
                tail = seq[prompt_len:]
                end = tail.index(eos_id) if eos_id in tail else len(tail)
                resp = tail[:end]
                text = tok.decode(resp, skip_special_tokens=True)
                lens = [int(h.shape[-1]) for h in gen.history]
                n_expand = sum(1 for a, b in zip(lens, lens[1:]) if b > a)
                n_delete = sum(1 for a, b in zip(lens, lens[1:]) if b < a)
                record = DraftRecord(
                    task_id=task_id, draft_index=draft_index, corpus_digest=corpus_digest,
                    student_checkpoint=checkpoint, draft_text=text,
                    n_response_tokens=len(resp), seed=seed, wall_seconds=round(elapsed, 3),
                    n_forward_passes=int(n_fwd),
                    sampling={**sampling, "init_masks_task": K_t, "expand_budget_task": b_t, "flexmdm_slots": flex_slots,
                              "n_expand_events": int(n_expand), "n_delete_events": int(n_delete),
                              "masks_remaining": int(sum(1 for t in resp if t == mask_id)),
                              "cap_hit": bool(len(resp) >= slots), "expand_exhausted": bool(n_expand >= b_t)},
                    prompt_token_count=n_prompt_tokens, prompt_boundary=int(prompt_len),
                    response_slot_count=slots, unused_response_slots=max(0, slots - len(resp)),
                    slot_exhausted=len(resp) >= slots, generation_seed=seed,
                    generation_stratum=stratum,
                )
                sink.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")
                sink.flush()
                stats["n_generated"] += 1
                del gen
            if position % log_every == 0:
                el = time.time() - started
                print(f"[dreamon] {position}/{len(problems)} problems, {stats['n_generated']} drafts, "
                      f"{el:.0f}s ({el / max(1, stats['n_generated']):.2f} s/draft)", flush=True)

    stats["wall_seconds"] = round(time.time() - started, 1)
    return stats


__all__ = ["generate_shard_dreamon", "sampling_for_dreamon", "stratum_name_dreamon"]
