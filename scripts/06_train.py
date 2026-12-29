#!/usr/bin/env python
"""Unified VEDI and baseline trainer across all paper backbones (Sections 3.3, 4, Appendix A.3, B.5).

Backbones:
  - flexmdm : FlexMDM (8B) variable-length diffusion model
  - dreamon : DreamOn (7B) variable-length diffusion model
  - dream   : Fixed-length Dream-Coder (7B) or DiffuCoder (7B) (use --terminal-eos)

Methods:
  Edit supervision (VEDI objective: L_select + L_local):
    vedi_min, vedi_random, synthetic_corruption, reference_edit
    (legacy aliases: min_edit, random_repair, synthetic_state)
  Full-response masked-diffusion SFT / ProSeCo baselines:
    repair_sft, repair_sft_draft, reference_sft, reference_proseco

Key ablations (Table 2, Figure 5):
  --alignment-mode exact_lcs | ast_hybrid | positional
  --recon-region   edit | random
  --detach-selector
  --selector-exclude-ops insert | delete | remask
  --correction-coeff 1.0  (Reference ProSeCo)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
import subprocess
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

_FLEXMDM_ROOT = ROOT / "third_party" / "genuine-any-order" / "FlexMDM"
if _FLEXMDM_ROOT.is_dir() and str(_FLEXMDM_ROOT) not in sys.path:
    sys.path.insert(0, str(_FLEXMDM_ROOT))

import torch  # noqa: E402

from vedi.data.collator import VEDICollator  # noqa: E402
from vedi.data.schemas import StateRecord  # noqa: E402
from vedi.models.edit_selector import EditSelector  # noqa: E402
from vedi.training.objective import (  # noqa: E402
    SELECTOR_OPS,
    VEDIEditProcess,
    edit_transition_nll,
)

EDIT_METHODS = {
    "vedi_min",
    "vedi_random",
    "synthetic_corruption",
    "reference_edit",
    # Aliases matching historical manifest naming
    "min_edit",
    "random_repair",
    "synthetic_state",
}
SFT_METHODS = {
    "repair_sft",
    "repair_sft_draft",
    "reference_sft",
    "reference_proseco",
}


def tokenizer_dir_sha256(d: str) -> str:
    h = hashlib.sha256()
    for f in sorted(Path(d).iterdir()):
        if (
            f.is_file()
            and (f.suffix in (".json", ".txt", ".model", ".py") or f.name in ("merges.txt", "vocab.json"))
            and "safetensors" not in f.name
        ):
            h.update(f.name.encode())
            h.update(f.read_bytes())
    return h.hexdigest()


def encode_draft_flexmdm(model, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Final hidden states of the uncorrupted draft `s` (t=1) through the FlexMDM backbone."""
    t_clean = torch.ones(input_ids.shape[0], device=input_ids.device)
    temb = model.timestep_embedding(t_clean).to(dtype=next(model.time_mlp.parameters()).dtype)
    model._temb = model.time_mlp(temb)
    mask4d = attention_mask.bool()[:, None, None, :]
    if hasattr(model.backbone, "gradient_checkpointing_disable"):
        model.backbone.gradient_checkpointing_disable()
    try:
        outputs = model.backbone.model(
            input_ids=input_ids, attention_mask=mask4d, return_dict=True
        )
    finally:
        if hasattr(model.backbone, "gradient_checkpointing_enable"):
            model.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
    return outputs.last_hidden_state


def load_manifest(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def to_record(row: dict) -> StateRecord:
    fields = set(StateRecord.__dataclass_fields__)
    return StateRecord(**{k: v for k, v in row.items() if k in fields})


def sft_batch_encoded(items: list[dict], pad_id: int) -> dict:
    seqs = [it["prompt_ids"] + it["target_ids"] for it in items]
    L = max(len(s) for s in seqs)
    x1 = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), L), dtype=torch.bool)
    fixed = torch.zeros((len(seqs), L), dtype=torch.bool)
    for i, (s, it) in enumerate(zip(seqs, items)):
        x1[i, : len(s)] = torch.tensor(s)
        attn[i, : len(s)] = True
        fixed[i, : len(it["prompt_ids"])] = True
    return {
        "x1": x1,
        "attn": attn,
        "fixed": fixed,
        "target_tokens": sum(len(it["target_ids"]) for it in items),
    }


def environment_fingerprint(args) -> dict:
    import transformers

    fp = {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "attn_implementation": "sdpa",
        "python": sys.version.split()[0],
        "data_order": f"random.Random({args.training_seed}).shuffle per epoch",
    }
    try:
        h = hashlib.sha256()
        with open(args.manifest, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        fp["manifest_sha256"] = h.hexdigest()
    except OSError as exc:
        fp["manifest_sha256"] = f"unavailable: {exc}"
    return fp


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=sorted(EDIT_METHODS | SFT_METHODS))
    parser.add_argument("--backbone", default="flexmdm", choices=["flexmdm", "dreamon", "dream"])
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--student-checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--training-seed", type=int, required=True)

    # Optimization (Table 5 defaults)
    parser.add_argument("--max-steps", type=int, default=1114)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--selector-lr", type=float, default=1e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=1024)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=200, help="0 = final checkpoint only")
    parser.add_argument("--save-steps", default=None, help="Optional comma-separated extra steps to save")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--limit-examples", type=int, default=0)
    parser.add_argument(
        "--intermediate-weights-only",
        action="store_true",
        help="Omit optimizer/scheduler state from intermediate ckpt_step* files (ckpt_final stays full)",
    )

    # Alignment & VEDI controls (Table 2, Figure 5, Appendix B.2)
    parser.add_argument(
        "--alignment-mode",
        default="exact_lcs",
        choices=["exact_lcs", "ast_hybrid", "positional"],
    )
    parser.add_argument(
        "--align-tokenizer",
        default=None,
        help="Tokenizer with byte_decoder for alignment (required for DreamOn if its snapshot ships only a fast tokenizer)",
    )
    parser.add_argument(
        "--recon-region",
        default="edit",
        choices=["edit", "random", "budget_inside", "budget_outside"],
    )
    parser.add_argument("--recon-budget", type=int, default=24)
    parser.add_argument("--recon-seed", type=int, default=20260914)
    parser.add_argument("--detach-selector", action="store_true")
    parser.add_argument(
        "--selector-exclude-ops",
        default="",
        help="Comma-separated subset of {insert,delete,remask} to zero out in selector CE (Table 2)",
    )
    parser.add_argument("--clip-mode", default="global", choices=["global", "split"])
    parser.add_argument("--log-op-stats", action="store_true")

    # Reference ProSeCo (Figure 4, Appendix A.4)
    parser.add_argument(
        "--correction-coeff",
        type=float,
        default=0.0,
        help="Weight on self-prediction correction loss (1.0 for Reference ProSeCo)",
    )

    # Fixed-length Dream-Coder / DiffuCoder options (Appendix B.5)
    parser.add_argument(
        "--terminal-eos",
        action="store_true",
        help="Append one editable terminal EOS token to every target (Appendix B.5 fixed-length backbones)",
    )
    parser.add_argument(
        "--terminal-fence",
        action="store_true",
        help="Also make closing backtick fence tokens before terminal EOS editable",
    )
    parser.add_argument("--eos-pad-to", type=int, default=0)

    # Opt-in DreamOn/Dream speed flags
    parser.add_argument("--fast-masked-head", action="store_true")
    parser.add_argument("--fast-unpadded-flash", action="store_true")

    args = parser.parse_args(argv)
    if args.method == "reference_proseco" and args.correction_coeff == 0.0:
        args.correction_coeff = 1.0

    dream_family = args.backbone in ("dreamon", "dream")
    fast_enc = {"unpadded_flash": True} if args.fast_unpadded_flash else {}
    fast_rec = {**({"masked_head": True} if args.fast_masked_head else {}), **fast_enc}

    if args.eos_pad_to and args.backbone != "dream":
        parser.error("--eos-pad-to is only valid with --backbone dream")
    if args.terminal_eos and (args.backbone != "dream" or args.eos_pad_to):
        parser.error("--terminal-eos requires --backbone dream and excludes --eos-pad-to")
    if args.terminal_fence and not (args.terminal_eos and args.method in EDIT_METHODS):
        parser.error("--terminal-fence requires --terminal-eos and an edit method")

    exclude_ops = frozenset(x.strip() for x in args.selector_exclude_ops.split(",") if x.strip())
    if exclude_ops - set(SELECTOR_OPS):
        parser.error(f"Unknown --selector-exclude-ops {sorted(exclude_ops - set(SELECTOR_OPS))}")
    if exclude_ops == set(SELECTOR_OPS):
        parser.error("Excluding all three operations leaves no edit supervision")
    if (exclude_ops or args.log_op_stats or args.clip_mode == "split") and args.method not in EDIT_METHODS:
        parser.error("--selector-exclude-ops / --log-op-stats / --clip-mode split require an edit method")
    mask_kw = {
        **({"mask_exclude_ops": exclude_ops} if exclude_ops else {}),
        **({"mask_op_stats": True} if args.log_op_stats else {}),
    }

    torch.manual_seed(args.training_seed)
    random.seed(args.training_seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    dreamon_tok = None
    align_dir = None
    if dream_family:
        from transformers import AutoModel, AutoTokenizer

        model = AutoModel.from_pretrained(
            args.student_checkpoint,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            attn_implementation="sdpa",
        )
        dreamon_tok = AutoTokenizer.from_pretrained(args.student_checkpoint, trust_remote_code=True)
        has_expand = dreamon_tok.convert_tokens_to_ids("<|expand|>") not in (None, dreamon_tok.unk_token_id)
        if args.backbone == "dreamon" and not has_expand:
            raise RuntimeError("--backbone dreamon specified, but tokenizer lacks <|expand|>")
        if args.backbone == "dream" and (has_expand or getattr(model.config, "expand_token_id", None) is not None):
            raise RuntimeError("--backbone dream specified, but checkpoint is a DreamOn model")

        align_dir = args.align_tokenizer or args.student_checkpoint
        tokenizer = AutoTokenizer.from_pretrained(align_dir, trust_remote_code=True)
        if getattr(tokenizer, "byte_decoder", None) is None:
            raise RuntimeError(
                f"Alignment tokenizer at {align_dir!r} has no byte_decoder. "
                "Pass --align-tokenizer pointing to a slow byte-level compatible tokenizer "
                "(e.g. Dream-Coder-v0-Base-7B or the released FlexMDM checkpoint)."
            )
        if (
            int(tokenizer.mask_token_id) != int(dreamon_tok.mask_token_id)
            or int(tokenizer.pad_token_id) != int(dreamon_tok.pad_token_id)
        ):
            raise RuntimeError("Alignment tokenizer and model tokenizer disagree on mask/pad token IDs")

        # Verify token-ID parity between the alignment tokenizer and the model tokenizer.
        probe_rows = load_manifest(args.manifest)
        if args.backbone == "dreamon":
            probe_rows = probe_rows[:200]
        for row in probe_rows:
            for key in ("prompt", "accepted_repair", "student_draft"):
                if row.get(key) is None:
                    continue
                if (
                    tokenizer(row[key], add_special_tokens=False)["input_ids"]
                    != dreamon_tok(row[key], add_special_tokens=False)["input_ids"]
                ):
                    raise RuntimeError(f"Tokenizer parity failed on {row.get('state_id')} field {key}")

        model.to(device).train()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.backbone = types.SimpleNamespace(config=model.config)
    else:
        from flexmdm.utils import load_model_and_tokenizer

        model, tokenizer = load_model_and_tokenizer(
            checkpoint_dir=args.student_checkpoint,
            max_length=args.max_length,
            torch_dtype_name="bfloat16",
            attn_implementation="sdpa",
        )
        model.to(device).train()
        if hasattr(model.backbone, "gradient_checkpointing_enable"):
            model.backbone.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    pad_id = int(tokenizer.pad_token_id)
    mask_id = int(tokenizer.mask_token_id)

    rows = load_manifest(args.manifest)
    if args.limit_examples:
        rows = rows[: args.limit_examples]

    def fits(row: dict) -> bool:
        n_p = len(tokenizer(row["prompt"], add_special_tokens=False)["input_ids"])
        n_r = len(tokenizer(row["accepted_repair"], add_special_tokens=False)["input_ids"])
        if n_p + n_r + (1 if args.terminal_eos else 0) > args.max_length:
            return False
        if args.method in EDIT_METHODS:
            n_d = len(tokenizer(row["student_draft"], add_special_tokens=False)["input_ids"])
            if n_p + n_d > args.max_length:
                return False
        return True

    accepted_repair_sha256 = hashlib.sha256(
        "\n\x00".join(r["accepted_repair"] for r in rows).encode()
    ).hexdigest()
    row_order_sha256 = hashlib.sha256(
        "\n".join(r.get("state_id", "") for r in rows).encode()
    ).hexdigest()
    kept_rows = [r for r in rows if fits(r)]
    n_infeasible = len(rows) - len(kept_rows)
    print(
        f"[train] canvas-infeasible rows excluded: {n_infeasible} "
        f"({n_infeasible / max(1, len(rows)):.2%}); training on {len(kept_rows)}",
        flush=True,
    )
    rows = kept_rows

    collator = VEDICollator(
        tokenizer,
        max_length=args.max_length,
        mask_id=mask_id,
        pad_id=pad_id,
        alignment_mode=args.alignment_mode,
        recon_region=args.recon_region,
        recon_seed=args.recon_seed,
        recon_budget=args.recon_budget,
    )

    from vedi.training.dream_fixed import (
        backtick_token_ids as _btids,
        eos_tail_len as _eos_tail_len,
        unfreeze_terminal_fence,
        with_frozen_eos_tail as _with_frozen_eos_tail,
        with_terminal_eos,
    )

    eos_tail_id = int(dreamon_tok.eos_token_id) if (args.eos_pad_to or args.terminal_eos) else None
    backtick_ids = _btids(dreamon_tok) if args.terminal_fence else set()

    def eos_tail_len(n_prompt: int, n_target: int) -> int:
        if args.terminal_eos:
            return 1
        return _eos_tail_len(n_prompt, n_target, eos_pad_to=args.eos_pad_to, max_length=args.max_length)

    compiled_plan_sha256 = None
    plan_action_totals = None
    if args.method in EDIT_METHODS:
        t0 = time.time()
        encoded_rows = []
        for i, row in enumerate(rows):
            item = collator.encode_one(to_record(row))
            if item is not None:
                encoded_rows.append(item)
            if (i + 1) % 2000 == 0:
                print(f"[train] pre-encoded {i + 1}/{len(rows)}", flush=True)
        print(
            f"[train] pre-encoded {len(encoded_rows)} items in {time.time() - t0:.0f}s",
            flush=True,
        )
        h = hashlib.sha256()
        for it in encoded_rows:
            h.update(json.dumps([it["token_actions"], it["gap_actions"], list(it["repair_ids"])]).encode())
        compiled_plan_sha256 = h.hexdigest()
        plan_action_totals = {
            "n_keep": sum(it["token_actions"].count(0) for it in encoded_rows),
            "n_remask": sum(it["token_actions"].count(1) for it in encoded_rows),
            "n_delete": sum(it["token_actions"].count(2) for it in encoded_rows),
            "n_insert_gaps": sum(it["gap_actions"].count(1) for it in encoded_rows),
            "n_stop": sum(1 for it in encoded_rows if it["is_stop"]),
        }
    else:
        t0 = time.time()
        enc_p = tokenizer([r["prompt"] for r in rows], add_special_tokens=False)["input_ids"]
        enc_t = tokenizer([r["accepted_repair"] for r in rows], add_special_tokens=False)["input_ids"]
        encoded_rows = [
            {
                "prompt_ids": p_,
                "target_ids": t_ + ([eos_tail_id] * eos_tail_len(len(p_), len(t_)) if eos_tail_id is not None else []),
                "n_tail": eos_tail_len(len(p_), len(t_)),
            }
            for p_, t_ in zip(enc_p, enc_t)
            if len(p_) + len(t_) + (1 if args.terminal_eos else 0) <= args.max_length
        ]
        print(f"[train] pre-tokenized {len(encoded_rows)} SFT rows in {time.time() - t0:.0f}s", flush=True)

    process = None
    if not dream_family:
        process = VEDIEditProcess(
            vocab_size=len(tokenizer),
            mask_id=mask_id,
            pad_id=pad_id,
            max_len=args.max_length,
            insertion_schedule="power",
            insertion_exponent=1.7,
            unmasking_schedule="power",
            unmasking_exponent=2.89,
        )

    selector = None
    params = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]
    if args.method in EDIT_METHODS:
        selector = EditSelector(model.backbone.config.hidden_size).to(device=device, dtype=torch.bfloat16)
        params.append({"params": selector.parameters(), "lr": args.selector_lr})

    try:
        optimizer = torch.optim.AdamW(params, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    except (RuntimeError, ValueError):
        optimizer = torch.optim.AdamW(params, betas=(0.9, 0.95), weight_decay=0.01, foreach=False)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: min(1.0, step / max(1, int(args.warmup_ratio * args.max_steps))),
    )

    start_step = 0
    if args.resume and Path(args.resume).is_file():
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt.get("weights_only"):
            raise SystemExit(f"{args.resume} is a weights-only checkpoint; cannot resume from it")
        model.load_state_dict(ckpt["model"])
        if selector is not None and "selector" in ckpt:
            selector.load_state_dict(ckpt["selector"])
        optimizer.load_state_dict(ckpt["optimizer"])
        schedule.load_state_dict(ckpt["schedule"])
        start_step = ckpt["step"]
        print(f"[train] resumed at step {start_step}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    units = collections.Counter()
    rng = random.Random(args.training_seed)
    order = list(range(len(encoded_rows)))
    cursor = 0
    started = time.time()
    save_steps = {int(x) for x in args.save_steps.split(",") if x.strip()} if args.save_steps else set()

    def next_micro():
        nonlocal cursor
        if cursor + args.micro_batch > len(order):
            rng.shuffle(order)
            cursor = 0
        picked = [encoded_rows[i] for i in order[cursor : cursor + args.micro_batch]]
        cursor += args.micro_batch
        return picked

    def save(step: int, tag: str) -> None:
        payload = {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "schedule": schedule.state_dict(),
            "units": dict(units),
            "args": vars(args),
        }
        if args.intermediate_weights_only and tag != "ckpt_final":
            del payload["optimizer"], payload["schedule"]
            payload["weights_only"] = True
        if selector is not None:
            payload["selector"] = selector.state_dict()
        tmp = out_dir / f".{tag}.tmp"
        torch.save(payload, tmp)
        tmp.rename(out_dir / f"{tag}.pt")
        print(f"[train] saved {tag}.pt at step {step}", flush=True)

    with open(metrics_path, "a", encoding="utf-8") as metrics:
        for step in range(start_step, args.max_steps):
            optimizer.zero_grad(set_to_none=True)
            step_metrics = collections.defaultdict(float)
            for _ in range(args.grad_accum):
                picked = next_micro()
                if args.method in EDIT_METHODS:
                    batch = collator.collate_encoded(picked)
                    if args.eos_pad_to:
                        batch, n_tail = _with_frozen_eos_tail(
                            batch,
                            eos_id=eos_tail_id,
                            pad_id=pad_id,
                            eos_pad_to=args.eos_pad_to,
                            max_length=args.max_length,
                        )
                        units["eos_tail_tokens_frozen"] += n_tail
                    if args.terminal_eos:
                        batch, n_eos = with_terminal_eos(batch, eos_id=eos_tail_id, pad_id=pad_id)
                        units["terminal_eos_targets"] += n_eos
                        if args.terminal_fence:
                            batch, n_ft, n_fr = unfreeze_terminal_fence(batch, backtick_ids=backtick_ids)
                            units["terminal_fence_targets"] += n_ft
                            units["terminal_fence_rows"] += n_fr
                    batch = batch.to(device)

                    if dream_family:
                        from vedi.training.dreamon_objective import (
                            edit_transition_nll_dreamon,
                            encode_draft_dreamon,
                        )

                        selector_hidden = encode_draft_dreamon(
                            model, batch.selector_input_ids, batch.selector_attention_mask, **fast_enc
                        )
                        if args.detach_selector:
                            selector_hidden = selector_hidden.detach()
                        out = edit_transition_nll_dreamon(
                            model,
                            selector=selector,
                            selector_hidden=selector_hidden,
                            token_targets=batch.token_targets,
                            gap_targets=batch.gap_targets,
                            token_valid=batch.token_valid,
                            gap_valid=batch.gap_valid,
                            repair_ids=batch.repair_ids,
                            repair_attention_mask=batch.repair_attention_mask,
                            frozen_mask=batch.frozen_mask,
                            mask_id=mask_id,
                            selector_attention_mask=batch.selector_attention_mask,
                            **fast_rec,
                            **mask_kw,
                        )
                    else:
                        selector_hidden = encode_draft_flexmdm(
                            model, batch.selector_input_ids, batch.selector_attention_mask
                        )
                        if args.detach_selector:
                            selector_hidden = selector_hidden.detach()
                        out = edit_transition_nll(
                            model,
                            process,
                            selector=selector,
                            selector_hidden=selector_hidden,
                            token_targets=batch.token_targets,
                            gap_targets=batch.gap_targets,
                            token_valid=batch.token_valid,
                            gap_valid=batch.gap_valid,
                            repair_ids=batch.repair_ids,
                            repair_attention_mask=batch.repair_attention_mask,
                            frozen_mask=batch.frozen_mask,
                            prompt_prefix_mask=batch.prompt_prefix_mask,
                            selector_attention_mask=batch.selector_attention_mask,
                            **mask_kw,
                        )
                    loss = out.total / args.grad_accum
                    for k, v in out.metrics.items():
                        step_metrics[k] += v / args.grad_accum
                    units["examples"] += batch.repair_ids.shape[0]
                    units["target_tokens"] += int(batch.repair_attention_mask.sum())
                    units["action_decisions"] += int(batch.token_valid.sum())
                    units["count_decisions"] += int(batch.gap_valid.sum())
                else:
                    built = sft_batch_encoded(picked, pad_id)
                    x1 = built["x1"].to(device)
                    fixed = built["fixed"].to(device)
                    attn_d = built["attn"].to(device)
                    corr_loss = None
                    if dream_family:
                        if args.correction_coeff == 0.0:
                            from vedi.training.dreamon_objective import dreamon_masked_recon_loss

                            unmask_loss, _ = dreamon_masked_recon_loss(
                                model, x1, fixed, attn_d, mask_id=mask_id, **fast_rec
                            )
                        else:
                            from vedi.training.proseco import (
                                dreamon_correction_loss,
                                dreamon_recon_with_trace,
                            )

                            unmask_loss, _, tr = dreamon_recon_with_trace(
                                model, x1, fixed, attn_d, mask_id=mask_id
                            )
                            corr_loss, _ = dreamon_correction_loss(model, tr, x1, mask_id=mask_id)
                        insertion_loss = unmask_loss.detach() * 0.0
                    else:
                        process.set_prompt_prefix_mask(fixed)
                        if args.correction_coeff == 0.0:
                            unmask_loss, insertion_loss = process.loss(model, x1, fixed, attn_d)
                        else:
                            from vedi.training.proseco import (
                                flexmdm_correction_loss,
                                flexmdm_loss_with_trace,
                            )

                            unmask_loss, insertion_loss, tr = flexmdm_loss_with_trace(
                                process, model, x1, fixed, attn_d
                            )
                            corr_loss, _ = flexmdm_correction_loss(model, process, tr, fixed)

                    total = unmask_loss + insertion_loss
                    if corr_loss is not None:
                        total = total + args.correction_coeff * corr_loss
                        step_metrics["loss/correction"] += float(corr_loss) / args.grad_accum
                    loss = total / args.grad_accum
                    step_metrics["loss/unmask"] += float(unmask_loss) / args.grad_accum
                    step_metrics["loss/insertion"] += float(insertion_loss) / args.grad_accum
                    step_metrics["loss/total"] += float(loss)
                    units["examples"] += x1.shape[0]
                    units["target_tokens"] += built["target_tokens"]

                if not torch.isfinite(loss):
                    raise RuntimeError(f"Non-finite loss at step {step}")
                loss.backward()

            if args.clip_mode == "split":
                from vedi.training.clipping import split_clip

                cs = split_clip(optimizer.param_groups[0]["params"], list(selector.parameters()), 1.0)
                step_metrics.update(cs)
            else:
                gnorm = float(
                    torch.nn.utils.clip_grad_norm_(
                        [p for group in optimizer.param_groups for p in group["params"]], 1.0
                    )
                )
                step_metrics["grad/total_norm"] = gnorm

            optimizer.step()
            schedule.step()
            units["optimizer_updates"] += 1

            if (step + 1) % args.log_every == 0 or step == start_step:
                rate = (step + 1 - start_step) / max(1e-9, time.time() - started)
                row = {
                    "step": step + 1,
                    **{k: round(v, 5) for k, v in step_metrics.items()},
                    "steps_per_s": round(rate, 4),
                }
                metrics.write(json.dumps(row) + "\n")
                metrics.flush()
                print(f"[train] {json.dumps(row)}", flush=True)

            if (args.save_every and (step + 1) % args.save_every == 0) or (
                (step + 1) in save_steps and (step + 1) < args.max_steps
            ):
                save(step + 1, f"ckpt_step{step + 1}")
        save(args.max_steps, "ckpt_final")

    summary = {
        "method": args.method,
        "backbone": args.backbone,
        "training_seed": args.training_seed,
        "alignment_mode": args.alignment_mode,
        "recon_region": args.recon_region,
        "detach_selector": bool(args.detach_selector),
        "selector_exclude_ops": sorted(exclude_ops),
        "clip_mode": args.clip_mode,
        "terminal_eos": bool(args.terminal_eos),
        "n_rows_trained": len(encoded_rows),
        "canvas_infeasible_excluded": n_infeasible,
        "accepted_repair_sha256": accepted_repair_sha256,
        "row_order_sha256": row_order_sha256,
        "compiled_plan_sha256": compiled_plan_sha256,
        "plan_action_totals": plan_action_totals,
        "align_tokenizer_sha256": tokenizer_dir_sha256(align_dir) if dream_family and align_dir else None,
        "units": dict(units),
        "wall_seconds": round(time.time() - started, 1),
        "environment": environment_fingerprint(args),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
