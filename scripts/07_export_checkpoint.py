#!/usr/bin/env python
"""Export a trained VEDI checkpoint (.pt) into an inference-ready model directory.

At inference time, the EditSelector head is discarded and the trained backbone
runs with its original sampler (Section 3.3). Supports:
  - flexmdm : writes backbone safetensors + flexmdm_extras.pt + tokenizer/code files
  - dreamon : writes Hugging Face safetensors directory for DreamOn
  - dream   : writes Hugging Face safetensors directory for Dream-Coder / DiffuCoder
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
_FLEXMDM = ROOT / "third_party" / "genuine-any-order" / "FlexMDM"
if _FLEXMDM.is_dir() and str(_FLEXMDM) not in sys.path:
    sys.path.insert(0, str(_FLEXMDM))

EXTRAS_PREFIXES = ("insertion_head.", "time_mlp.", "temb_mods.")

FLEXMDM_FILES = [
    "added_tokens.json",
    "config.json",
    "configuration_dream.py",
    "generation_config.json",
    "generation_utils.py",
    "merges.txt",
    "modeling_dream.py",
    "special_tokens_map.json",
    "tokenization_dream.py",
    "tokenizer_config.json",
    "vocab.json",
]

DREAM_FILES = [
    "configuration_dream.py",
    "modeling_dream.py",
    "generation_utils.py",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "generation_config.json",
    "tokenization_dream.py",
]


def _sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def _export_flexmdm(ckpt_path: Path, base_dir: Path, out_dir: Path, max_length: int) -> int:
    from flexmdm.utils import load_model_and_tokenizer

    if (out_dir / "flexmdm_extras.pt").exists():
        print(f"[export] {out_dir} already exists; skipping")
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)

    model, _ = load_model_and_tokenizer(
        checkpoint_dir=str(base_dir),
        max_length=max_length,
        torch_dtype_name="bfloat16",
        attn_implementation="eager",
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    step = int(ckpt.get("step", -1))
    state = ckpt["model"]
    incompat = model.load_state_dict(state, strict=True)
    assert not incompat.missing_keys and not incompat.unexpected_keys
    del state, ckpt
    gc.collect()

    model.backbone.save_pretrained(out_dir, safe_serialization=True)
    extras = {k: v for k, v in model.state_dict().items() if k.startswith(EXTRAS_PREFIXES)}
    torch.save(extras, out_dir / "flexmdm_extras.pt")

    for name in FLEXMDM_FILES:
        src = base_dir / name
        if not src.exists():
            raise FileNotFoundError(f"Base checkpoint directory is missing {name}")
        if name == "config.json" and (out_dir / name).exists():
            continue
        shutil.copy2(src, out_dir / name)

    meta = {
        "backbone": "flexmdm",
        "step": step,
        "source_ckpt_sha256": _sha256(ckpt_path),
        "selector_exported": False,
    }
    (out_dir / "vedi_export.json").write_text(json.dumps(meta, indent=2))
    print(f"[export:flexmdm] step {meta['step']} -> {out_dir}")
    return 0


def _export_dream(backbone: str, ckpt_path: Path, base_dir: Path, out_dir: Path) -> int:
    from transformers import AutoModel

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    step = int(ckpt.get("step", -1))
    cfg = json.loads((base_dir / "config.json").read_text(encoding="utf-8"))
    if backbone == "dream" and "expand_token_id" in cfg:
        raise RuntimeError(f"--backbone dream specified, but {base_dir} carries expand_token_id")

    model = AutoModel.from_pretrained(str(base_dir), torch_dtype=torch.bfloat16, trust_remote_code=True)
    state = ckpt["model"]
    missing, unexpected = model.load_state_dict(state, strict=False)
    unexpected = [k for k in unexpected if not k.startswith("backbone.")]
    assert not missing and not unexpected, f"state_dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}"
    del state, ckpt
    gc.collect()

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    for name in DREAM_FILES:
        src = base_dir / name
        if src.exists():
            shutil.copy2(src, out_dir / name)

    meta = {
        "backbone": backbone,
        "step": step,
        "source_ckpt_sha256": _sha256(ckpt_path),
        "selector_exported": False,
    }
    (out_dir / "vedi_export.json").write_text(json.dumps(meta, indent=2))
    print(f"[export:{backbone}] step {meta['step']} -> {out_dir}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backbone", required=True, choices=["flexmdm", "dreamon", "dream"])
    parser.add_argument("--ckpt", required=True, help="Trained ckpt_*.pt from scripts/06_train.py")
    parser.add_argument("--base-checkpoint", required=True, help="Released base model directory")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args(argv)

    ckpt_path = Path(args.ckpt)
    base_dir = Path(args.base_checkpoint)
    out_dir = Path(args.out_dir)

    if args.backbone == "flexmdm":
        return _export_flexmdm(ckpt_path, base_dir, out_dir, args.max_length)
    return _export_dream(args.backbone, ckpt_path, base_dir, out_dir)


if __name__ == "__main__":
    sys.exit(main())
