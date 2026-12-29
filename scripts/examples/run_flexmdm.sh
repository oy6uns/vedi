#!/usr/bin/env bash
# End-to-end VEDI training, export, and evaluation example for FlexMDM (8B).
# Configure local paths in configs/paths.env (copied from configs/paths.env.example).
set -euo pipefail

[ -f configs/paths.env ] && source configs/paths.env
VEDI_STORAGE="${VEDI_STORAGE:-./data}"
FLEXMDM_CKPT="${FLEXMDM_CKPT:?Set FLEXMDM_CKPT to your local FlexMDM checkpoint directory}"
SEED="${SEED:-42}"
METHOD="${METHOD:-vedi_min}"

# 1. Train VEDI-Min (Table 1 & Table 5 defaults)
python scripts/06_train.py \
  --backbone flexmdm \
  --method "$METHOD" \
  --alignment-mode exact_lcs \
  --manifest "$VEDI_STORAGE/manifests/flexmdm/${METHOD}/seed0/manifest.jsonl" \
  --student-checkpoint "$FLEXMDM_CKPT" \
  --out-dir "$VEDI_STORAGE/runs/flexmdm_${METHOD}_seed${SEED}" \
  --training-seed "$SEED" \
  --max-steps 1114 \
  --micro-batch 1 \
  --grad-accum 16 \
  --lr 1e-5 \
  --selector-lr 1e-4 \
  --warmup-ratio 0.1 \
  --max-length 1024 \
  --save-every 200 \
  --intermediate-weights-only

# 2. Export trained backbone (discards EditSelector head for inference)
python scripts/07_export_checkpoint.py \
  --backbone flexmdm \
  --ckpt "$VEDI_STORAGE/runs/flexmdm_${METHOD}_seed${SEED}/ckpt_final.pt" \
  --base-checkpoint "$FLEXMDM_CKPT" \
  --out-dir "$VEDI_STORAGE/exported/flexmdm_${METHOD}_seed${SEED}"

# 3. Evaluate on HumanEval (Table 6 settings)
python scripts/09_eval_benchmarks.py \
  --backbone flexmdm \
  --model flexmdm \
  --dataset humaneval \
  --checkpoint-dir "$VEDI_STORAGE/exported/flexmdm_${METHOD}_seed${SEED}" \
  --n-samples 8 \
  --temperature 0.1 \
  --steps 512 \
  --max-length 768 \
  --output-root "$VEDI_STORAGE/eval_out/flexmdm_${METHOD}_seed${SEED}/humaneval"
