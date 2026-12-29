"""Initial student draft generation with a FlexMDM checkpoint (Section 4.1).

Two drafts per retained prompt, at the published sampling configuration. These
are the states the VEDI loss is defined over: `d_{pi_theta}^{edit}` starts from
what the *current* student actually produces, so the draft distribution has to
come from the unmodified checkpoint rather than from teacher or reference text.

Sharding and resume
-------------------
Output is keyed by the **final corpus digest**, so a shard written against one
corpus can never be silently mixed into a run against another. Within a shard,
each record is content-addressed by `(task_id, draft_index)` and the file is
append-only JSONL, so an interrupted shard resumes by skipping the ids it
already holds.

Seeds are derived from `(corpus_digest, task_id, draft_index)`, which makes a
draft reproducible from the manifest alone and independent of shard count,
worker count, and completion order -- the same property `stable_seed` gives the
upstream evaluation harness.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import torch

_FLEXMDM_ROOT = (
    Path(__file__).resolve().parents[3]
    / "third_party"
    / "genuine-any-order"
    / "FlexMDM"
)
if str(_FLEXMDM_ROOT) not in sys.path:
    sys.path.insert(0, str(_FLEXMDM_ROOT))

from flexmdm.inference import flexmdm_generate  # noqa: E402
from flexmdm.utils import load_model_and_tokenizer  # noqa: E402

#: Default TACO sampling configuration (Table 6).
ROUND0_SAMPLING: dict[str, Any] = {
    "samples_per_prompt": 2,
    "diffusion_steps": 512,
    "temperature": 0.1,
    # No top_p here: `flexmdm_generate` does not take a top_p argument.
    "insertion_temperature": 1.0,
    # Upstream FlexMDM semantics: this is the *total* buffer width
    # (prompt + response), which is why `data.py` drops a row whose
    # `prompt_boundary_length >= max_length` as `prompt_too_long`. It is not a
    # count of new tokens on top of the prompt. Kept under `max_new_tokens`
    # so recorded sampling hashes stay stable.
    "max_new_tokens": 768,
    "confidence_method": "top_k",
    "insertion_schedule": "power",
    "insertion_exponent": 2.9,
    "unmasking_schedule": "power",
    "unmasking_exponent": 2.89,
    "train_insertion_schedule": "power",
    "train_insertion_exponent": 1.7,
    "insertion_count_sampler": "poisson",
    "insertion_count_theta": 1.0,
    "attn_implementation": "eager",
    "torch_dtype": "bfloat16",
    # The prompt layout is part of the sampling configuration: two runs that
    # differ only here produce different drafts, so keeping it inside this dict
    # ensures recorded sampling hashes reflect the prompt encoder.
    "prompt_encoding": "upstream:encode_flexmdm_prompt",
}


#: The canonical prompt encoding is upstream's, not a reimplementation of it.
#:
#: `evals/humaneval_compare/common.py::encode_flexmdm_prompt` writes
#: `[bos] + prompt_ids + [pad separator]`, mirroring FlexMDM training.
#: Calling upstream directly prevents prompt-encoding drift.
PROMPT_ENCODING = ROUND0_SAMPLING["prompt_encoding"]


def _upstream_encoder():
    from evals.humaneval_compare.common import encode_flexmdm_prompt

    return encode_flexmdm_prompt


def encode_prompt(
    tokenizer: Any,
    prompt: str,
    *,
    pad_id: int,
    max_length: int,
    batch: int = 1,
) -> tuple["torch.Tensor", "torch.Tensor", int]:
    """Encode `prompt` into a generation buffer. Returns (ids, mask, boundary).

    A thin batching wrapper over upstream's encoder -- it decides the layout,
    this only repeats the single row it returns. `boundary` counts BOS and the
    separator, so `max_length - boundary` is the true response-slot count; the
    earlier `max_length - len(prompt_ids)` was one slot too many and reported
    0% slot exhaustion where the real figure was 12.6%.
    """
    encode = _upstream_encoder()
    ids, mask, _prompt_mask, boundary = encode(
        tokenizer, prompt, max_length=max_length, pad_id=int(pad_id),
        prepend_bos=True,
    )
    if batch > 1:
        ids = ids.repeat(batch, 1)
        mask = mask.repeat(batch, 1)
    return ids, mask.bool(), int(boundary)


def response_slots(boundary: int, max_length: int) -> int:
    """Slots a response may occupy, from the *encoded boundary*.

    Never from `len(prompt_ids)`: that omits BOS and the separator.
    """
    return max(0, int(max_length) - int(boundary))


#: Name of the default stratum. Records written before strata existed carry
#: no `generation_stratum` field at all and are read as this one.
DEFAULT_STRATUM = "buffer768"


def sampling_for(max_length: int) -> dict[str, Any]:
    """`ROUND0_SAMPLING` with the buffer width set to `max_length`.

    Every other knob is fixed across strata, so a stratum differs from the
    default in exactly one recorded value.
    """
    config = dict(ROUND0_SAMPLING)
    config["max_new_tokens"] = int(max_length)
    return config


def stratum_name(max_length: int) -> str:
    return f"buffer{int(max_length)}"


def draft_seed(corpus_digest: str, task_id: str, draft_index: int) -> int:
    """Content-addressed seed: reproducible from the manifest, shard-agnostic."""
    payload = f"{corpus_digest}|{task_id}|{draft_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], "big")


@dataclass
class DraftRecord:
    """One student draft. No teacher or test content -- this is student output."""

    task_id: str
    draft_index: int
    corpus_digest: str
    student_checkpoint: str
    draft_text: str
    n_response_tokens: int
    seed: int
    wall_seconds: float
    n_forward_passes: int
    sampling: dict[str, Any] = field(default_factory=dict)
    #: Canonical length bookkeeping derived from the *encoded* boundary.
    prompt_token_count: int = 0
    prompt_boundary: int = 0
    response_slot_count: int = 0
    unused_response_slots: int = 0
    slot_exhausted: bool = False
    #: The seed `torch.manual_seed` actually consumed for the batch this draft
    #: came from -- the first index's seed. `seed` above is the draft's
    #: content-addressed *identity* (scoring keys on it); for draft_index > 0
    #: it is not the seed that drove the sampler, and pretending otherwise is
    #: how provenance quietly goes wrong.
    generation_seed: int = 0
    #: Generation buffer stratum (e.g., `buffer768`).
    generation_stratum: str = DEFAULT_STRATUM

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def shard(items: Sequence[Any], index: int, count: int) -> list[Any]:
    """Round-robin shard, so every shard sees a similar length mix."""
    if count <= 0:
        raise ValueError(f"num_shards must be positive, got {count}")
    return [item for i, item in enumerate(items) if i % count == index]


def prepare_resume(path: str | Path) -> set[tuple[str, int]]:
    """Make `path` safe to append to, then return what it already holds.

    A hard kill mid-write leaves a final line with no newline. `already_done`
    stops *reading* at the torn line, but the shard then reopens the file in
    append mode -- and the first new record would concatenate onto the torn
    bytes, corrupting a record that the integrity gate would only catch after
    the whole campaign. Truncating exactly the unterminated tail first makes
    append safe; the draft the tail belonged to is simply regenerated.
    """
    from ..data.score_rollouts import repair_torn_tail

    removed = repair_torn_tail(path)
    if removed:
        print(f"[round0] truncated {removed} torn bytes from {Path(path).name}",
              flush=True)
    return already_done(Path(path))


def plan_batches(
    samples_per_prompt: int,
    batch_size: int,
    done: set[int],
) -> list[tuple[list[int], list[int]]]:
    """Batches to run for one task, as `(chunk, indices_to_write)` pairs.

    Batch membership comes from index arithmetic alone -- never from which
    indices happen to be missing. The two drafts of a task are sampled in one
    batch seeded by its first index, so a resume that rebuilt the batch from
    only the missing indices would change both the seed and the batch shape,
    and the regenerated draft would differ from the one an uninterrupted run
    produces. Instead the whole batch is regenerated identically and only the
    missing indices are written.
    """
    plans: list[tuple[list[int], list[int]]] = []
    for start in range(0, samples_per_prompt, batch_size):
        chunk = list(range(start, min(start + batch_size, samples_per_prompt)))
        to_write = [k for k in chunk if k not in done]
        if to_write:
            plans.append((chunk, to_write))
    return plans


def already_done(path: Path) -> set[tuple[str, int]]:
    """`(task_id, draft_index)` pairs a partially written shard already holds."""
    done: set[tuple[str, int]] = set()
    if not path.is_file():
        return done
    with open(path, "r", encoding="utf-8", newline="") as handle:
        for line in handle:
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                # A torn final line from a hard kill: stop trusting the tail.
                break
            done.add((row["task_id"], row["draft_index"]))
    return done


def _refuse_mixed_sampler(path: Path, sampler_level: str) -> None:
    """A shard holds drafts from one sampler level only.

    Levels other than upstream/vec_cap change drafts, so resuming a shard at a
    different level would silently mix two sampling distributions in one file.
    """
    with open(path, "r", encoding="utf-8") as handle:
        first = json.loads(handle.readline())
    held = first.get("sampling", {}).get("flexmdm_sampler", "upstream")
    if held != sampler_level:
        raise RuntimeError(
            f"{path} holds drafts from FlexMDM sampler {held!r}; refusing to "
            f"append drafts from {sampler_level!r}. Use a fresh --out-dir."
        )


def generate_shard(
    problems: Sequence[dict],
    *,
    checkpoint: str,
    corpus_digest: str,
    out_path: str | Path,
    samples_per_prompt: int = 2,
    batch_size: int = 8,
    max_length: int = 768,
    device: str = "cuda",
    log_every: int = 10,
    stratum: str | None = None,
    attn_implementation: str | None = None,
    sampler_level: str = "upstream",
    crop_bucket: int = 32,
) -> dict[str, Any]:
    """Generate `samples_per_prompt` drafts for each problem in this shard.

    `sampler_level` other than "upstream" opts into `fast_flexmdm` and is
    recorded in every draft's `sampling` dict; the default path is unchanged.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stratum = stratum or stratum_name(max_length)
    sampling = sampling_for(max_length)
    if attn_implementation:
        # Record any attention override in the sampling metadata.
        sampling = {**sampling, "attn_implementation": attn_implementation}
    generate_fn = flexmdm_generate
    if sampler_level != "upstream":
        from functools import partial
        from . import fast_flexmdm
        sampling = {**sampling, **fast_flexmdm.provenance(sampler_level, crop_bucket)}
        generate_fn = partial(fast_flexmdm.generate, level=sampler_level, bucket=crop_bucket)
    done = prepare_resume(out_path)
    if done:
        _refuse_mixed_sampler(out_path, sampler_level)
        print(f"[round0] resuming: {len(done)} drafts already present", flush=True)

    model, tokenizer = load_model_and_tokenizer(
        checkpoint_dir=checkpoint,
        max_length=max_length,
        torch_dtype_name=sampling["torch_dtype"],
        attn_implementation=sampling["attn_implementation"],
    )
    model.eval().to(device)
    mask_id = int(tokenizer.mask_token_id)
    pad_id = int(
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )

    stats = {"n_problems": len(problems), "n_generated": 0, "n_skipped": 0,
             "n_over_length": 0, "wall_seconds": 0.0}
    started = time.time()

    with open(out_path, "a", encoding="utf-8", newline="") as sink:
        for position, problem in enumerate(problems, 1):
            task_id = problem["task_id"]
            done_indices = {
                k for k in range(samples_per_prompt) if (task_id, k) in done
            }
            batch_plan = plan_batches(samples_per_prompt, batch_size, done_indices)
            if not batch_plan:
                stats["n_skipped"] += samples_per_prompt
                continue

            # Upstream raises when the prompt leaves no room; that is the
            # canonical prompt-too-long decision, so it is caught rather than
            # pre-empted with a length rule of our own.
            try:
                _probe_ids, _probe_mask, probe_boundary = encode_prompt(
                    tokenizer, problem["prompt"], pad_id=pad_id,
                    max_length=max_length, batch=1,
                )
            except ValueError:
                stats["n_over_length"] += sum(len(w) for _, w in batch_plan)
                continue
            if response_slots(probe_boundary, max_length) <= 0:
                stats["n_over_length"] += sum(len(w) for _, w in batch_plan)
                continue
            n_prompt_tokens = len(
                tokenizer(problem["prompt"], add_special_tokens=False)["input_ids"]
            )

            for chunk, to_write in batch_plan:
                buffer, attention, boundary = encode_prompt(
                    tokenizer, problem["prompt"], pad_id=pad_id,
                    max_length=max_length, batch=len(chunk),
                )

                torch.manual_seed(draft_seed(corpus_digest, task_id, chunk[0]))
                t0 = time.time()
                out = generate_fn(
                    model,
                    steps=ROUND0_SAMPLING["diffusion_steps"],
                    input_ids=buffer.to(device),
                    mask_id=mask_id,
                    pad_id=pad_id,
                    attention_mask=attention.to(device),
                    prompt_mask=attention.to(device),
                    temperature=ROUND0_SAMPLING["temperature"],
                    confidence_method=ROUND0_SAMPLING["confidence_method"],
                    insertion_schedule=ROUND0_SAMPLING["insertion_schedule"],
                    insertion_exponent=ROUND0_SAMPLING["insertion_exponent"],
                    unmasking_schedule=ROUND0_SAMPLING["unmasking_schedule"],
                    unmasking_exponent=ROUND0_SAMPLING["unmasking_exponent"],
                    train_insertion_schedule=ROUND0_SAMPLING[
                        "train_insertion_schedule"
                    ],
                    train_insertion_exponent=ROUND0_SAMPLING[
                        "train_insertion_exponent"
                    ],
                    insertion_count_sampler=ROUND0_SAMPLING[
                        "insertion_count_sampler"
                    ],
                    insertion_temperature=ROUND0_SAMPLING["insertion_temperature"],
                    insertion_count_theta=ROUND0_SAMPLING["insertion_count_theta"],
                )
                elapsed = time.time() - t0
                sequences = out["sequences"] if isinstance(out, dict) else out

                slots = response_slots(boundary, max_length)
                for row, draft_index in enumerate(chunk):
                    if draft_index not in to_write:
                        # Regenerated only to keep the batch shape and RNG
                        # stream identical to an uninterrupted run; the record
                        # is already on disk.
                        stats["n_skipped"] += 1
                        continue
                    ids = sequences[row].tolist()
                    response = ids[boundary:]
                    response = [t for t in response if t != pad_id]
                    text = tokenizer.decode(response)
                    # Exhaustion is decided by the sampler's own accounting --
                    # encoded boundary against slots used. Never by a trailing
                    # newline or final character: the reproduced HumanEval
                    # baseline ends without a newline 100% of the time, so that
                    # signal says nothing about truncation.
                    n_used = len(response)
                    exhausted = n_used >= slots
                    record = DraftRecord(
                        task_id=task_id,
                        draft_index=draft_index,
                        corpus_digest=corpus_digest,
                        student_checkpoint=checkpoint,
                        draft_text=text,
                        n_response_tokens=n_used,
                        prompt_token_count=n_prompt_tokens,
                        prompt_boundary=boundary,
                        response_slot_count=slots,
                        unused_response_slots=max(0, slots - n_used),
                        slot_exhausted=exhausted,
                        seed=draft_seed(corpus_digest, task_id, draft_index),
                        generation_seed=draft_seed(
                            corpus_digest, task_id, chunk[0]
                        ),
                        wall_seconds=round(elapsed / len(chunk), 3),
                        n_forward_passes=ROUND0_SAMPLING["diffusion_steps"],
                        sampling=sampling,
                        generation_stratum=stratum,
                    )
                    sink.write(
                        json.dumps(record.to_json(), ensure_ascii=False) + "\n"
                    )
                    stats["n_generated"] += 1
                sink.flush()

            if log_every and position % log_every == 0:
                rate = stats["n_generated"] / max(1e-9, time.time() - started)
                left = (len(problems) - position) * samples_per_prompt / max(1e-9, rate)
                print(
                    f"[round0] {position}/{len(problems)} problems, "
                    f"{stats['n_generated']} drafts, {rate*60:.1f} drafts/min, "
                    f"~{left/3600:.1f} h left",
                    flush=True,
                )

    stats["wall_seconds"] = round(time.time() - started, 1)
    return stats


__all__ = [
    "DEFAULT_STRATUM",
    "PROMPT_ENCODING",
    "encode_prompt",
    "response_slots",
    "DraftRecord",
    "ROUND0_SAMPLING",
    "sampling_for",
    "stratum_name",
    "already_done",
    "plan_batches",
    "prepare_resume",
    "draft_seed",
    "generate_shard",
    "shard",
]
