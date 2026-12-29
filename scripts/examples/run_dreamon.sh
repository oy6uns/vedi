#!/usr/bin/env bash
# End-to-end VEDI training, export, and evaluation example for DreamOn (7B).
# Configure local paths in configs/paths.env (copied from configs/paths.env.example).
set -euo pipefail

[ -f configs/paths.env ] && source configs/paths.env
VEDI_STORAGE="${VEDI_STORAGE:-./data}"
DREAMON_MODEL="${DREAMON_MODEL:-Dream-org/DreamOn-v0-7B}"
DREAMON_ALIGN_TOKENIZER="${DREAMON_ALIGN_TOKENIZER:?Set DREAMON_ALIGN_TOKENIZER to a byte-level compatible tokenizer (e.g. Dream-Coder-v0-Base-7B)}"
SEED="${SEED:-42}"
METHOD="${METHOD:-vedi_min}"

# 1. Train VEDI-Min on DreamOn (Table 1 & Table 5 defaults)
python scripts/06_train.py \
  --backbone dreamon \
  --method "$METHOD" \
  --alignment-mode exact_lcs \
  --manifest "$VEDI_STORAGE/manifests/dreamon/${METHOD}/seed0/manifest.jsonl" \
  --student-checkpoint "$DREAMON_MODEL" \
  --align-tokenizer "$DREAMON_ALIGN_TOKENIZER" \
  --out-dir "$VEDI_STORAGE/runs/dreamon_${METHOD}_seed${SEED}" \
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
  --backbone dreamon \
  --ckpt "$VEDI_STORAGE/runs/dreamon_${METHOD}_seed${SEED}/ckpt_final.pt" \
  --base-checkpoint "$DREAMON_MODEL" \
  --out-dir "$VEDI_STORAGE/exported/dreamon_${METHOD}_seed${SEED}"

# 3. Evaluate on HumanEval (Table 6 settings)
python scripts/09_eval_benchmarks.py \
  --backbone dreamon \
  --dreamon-sampler upstream \
  --model dreamon \
  --dataset humaneval \
  --dreamon-model "$VEDI_STORAGE/exported/dreamon_${METHOD}_seed${SEED}" \
  --dreamon-init-masks 128 \
  --dreamon-expand-budget 128 \
  --dreamon-match-canvas 768 \
  --n-samples 4 \
  --temperature 0.1 \
  --top-p 0.9 \
  --output-root "$VEDI_STORAGE/eval_out/dreamon_${METHOD}_seed${SEED}/humaneval"
