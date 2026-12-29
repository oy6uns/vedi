#!/usr/bin/env bash
# End-to-end VEDI training, export, and evaluation example for fixed-length backbones
# (Dream-Coder 7B or DiffuCoder 7B; Appendix B.5, Tables 12 & 13).
set -euo pipefail

[ -f configs/paths.env ] && source configs/paths.env
VEDI_STORAGE="${VEDI_STORAGE:-./data}"
BASE_MODEL="${BASE_MODEL:-Dream-org/Dream-Coder-v0-Base-7B}"  # or apple/DiffuCoder-7B-Base
SEED="${SEED:-42}"
METHOD="${METHOD:-vedi_min}"

# 1. Train VEDI with single editable terminal EOS (Appendix B.5)
python scripts/06_train.py \
  --backbone dream \
  --terminal-eos \
  --method "$METHOD" \
  --alignment-mode exact_lcs \
  --manifest "$VEDI_STORAGE/manifests/dream_fixed/${METHOD}/seed0/manifest.jsonl" \
  --student-checkpoint "$BASE_MODEL" \
  --align-tokenizer "$BASE_MODEL" \
  --out-dir "$VEDI_STORAGE/runs/dream_fixed_${METHOD}_seed${SEED}" \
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
  --backbone dream \
  --ckpt "$VEDI_STORAGE/runs/dream_fixed_${METHOD}_seed${SEED}/ckpt_final.pt" \
  --base-checkpoint "$BASE_MODEL" \
  --out-dir "$VEDI_STORAGE/exported/dream_fixed_${METHOD}_seed${SEED}"

# 3. Evaluate on HumanEval using Fast-dLLM dual cache (Table 12 settings)
python scripts/09_eval_benchmarks.py \
  --backbone dream \
  --dream-sampler fastdllm \
  --canvas 512 \
  --steps 512 \
  --block-length 32 \
  --cache dual \
  --model dreamcoder \
  --dataset humaneval \
  --dreamcoder-model "$VEDI_STORAGE/exported/dream_fixed_${METHOD}_seed${SEED}" \
  --n-samples 4 \
  --temperature 0.1 \
  --top-p 0.9 \
  --output-root "$VEDI_STORAGE/eval_out/dream_fixed_${METHOD}_seed${SEED}/humaneval"
