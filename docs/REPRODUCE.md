# Reproducing the Paper

This guide documents the full 4-stage VEDI pipeline and the CLI flags for reproducing
every comparison arm and ablation in *Learning from Failures: Verified Edit Distillation
for Diffusion Language Models*.

---

## 0. External Backbone & Evaluation Setup

Configure local storage and checkpoint paths in `configs/paths.env` (copied from
[`configs/paths.env.example`](../configs/paths.env.example)), and install optional
teacher/evaluation extras as needed:

```bash
pip install -e ".[teacher,eval]"
```

For FlexMDM training and HumanEval(+)/MBPP(+) benchmark evaluation, clone the pinned
upstream FlexMDM repository and apply the DreamOn evaluation adapter patch (see
[`third_party/README.md`](../third_party/README.md)):

```bash
git clone https://github.com/SeunggeunKimkr/genuine-any-order.git third_party/genuine-any-order
cd third_party/genuine-any-order
git checkout 77c2124074f6d89933dd05c34f920516b82bc65f
git apply ../patches/flexmdm_dreamon_eval.patch
```

---

## 1. Stage-by-Stage Pipeline

### Stage 1 — Prepare & Decontaminate TACO

```bash
python scripts/01_prepare_taco.py \
  --split train \
  --taco-glob "$HF_HOME/hub/datasets--BAAI--TACO/snapshots/*/ALL/train-*.parquet" \
  --out-dir "$VEDI_STORAGE/datasets/taco_filtered" \
  --checkpoint "$FLEXMDM_CKPT"

python scripts/01b_decontaminate.py \
  --problems "$VEDI_STORAGE/datasets/taco_filtered/problems.jsonl" \
  --taco-test-glob "$HF_HOME/hub/datasets--BAAI--TACO/snapshots/*/ALL/test-*.parquet" \
  --out-dir "$VEDI_STORAGE/datasets/taco_filtered" \
  --allow-missing
```

### Stage 2 — Collect Rollouts, Score, & Generate Verified Teacher Repairs

```bash
# Student rollouts (--backbone flexmdm | dreamon | dream)
python scripts/02_collect_rollouts.py \
  --backbone flexmdm \
  --problems "$VEDI_STORAGE/datasets/taco_filtered/problems.decontaminated.jsonl" \
  --corpus-digest <corpus_sha256> \
  --checkpoint "$FLEXMDM_CKPT" \
  --out-dir "$VEDI_STORAGE/rollouts/flexmdm" \
  --samples-per-prompt 2

# Isolated CPU sandbox scoring
python scripts/03_score_rollouts.py \
  --rollout-dir "$VEDI_STORAGE/rollouts/flexmdm" \
  --problems "$VEDI_STORAGE/datasets/taco_filtered/problems.decontaminated.jsonl" \
  --out-dir "$VEDI_STORAGE/scores/flexmdm" \
  --corpus-digest <corpus_sha256>

# Execution-verified teacher repairs (K=4, Qwen2.5-Coder-32B-Instruct)
python scripts/04_teacher_repair.py \
  --failed-drafts "$VEDI_STORAGE/scores/flexmdm/failed_drafts.json" \
  --failure-dir "$VEDI_STORAGE/scores/flexmdm/failures" \
  --verdict-dir "$VEDI_STORAGE/scores/flexmdm/verdicts" \
  --rollout-dir "$VEDI_STORAGE/rollouts/flexmdm" \
  --problems "$VEDI_STORAGE/datasets/taco_filtered/problems.decontaminated.jsonl" \
  --student-checkpoint "$FLEXMDM_CKPT" \
  --out-dir "$VEDI_STORAGE/states/flexmdm"
```

### Stage 3 — Build Training Manifests & Train

```bash
# Build VEDI-Min (or vedi_random, repair_sft, repair_sft_draft, synthetic_corruption, reference_edit)
python scripts/05_build_dataset.py \
  --method vedi_min \
  --states-dir "$VEDI_STORAGE/states/flexmdm" \
  --stop-dir "$VEDI_STORAGE/states/flexmdm_stop" \
  --problems "$VEDI_STORAGE/datasets/taco_filtered/problems.decontaminated.jsonl" \
  --student-checkpoint "$FLEXMDM_CKPT" \
  --out-dir "$VEDI_STORAGE/manifests/flexmdm"

# Train (see configs/backbones/*.yaml and scripts/examples/ for backbone-specific flags)
python scripts/06_train.py \
  --backbone flexmdm \
  --method vedi_min \
  --alignment-mode exact_lcs \
  --manifest "$VEDI_STORAGE/manifests/flexmdm/vedi_min/seed0/manifest.jsonl" \
  --student-checkpoint "$FLEXMDM_CKPT" \
  --out-dir "$VEDI_STORAGE/runs/flexmdm_vedi_min_seed42" \
  --training-seed 42 \
  --max-steps 1114
```

### Stage 4 — Validation Checkpoint Selection, Export, & Evaluation

```bash
# Select checkpoint on frozen TACO validation subsets (Appendix A.3)
python scripts/08_select_checkpoint.py \
  --eval-root "$VEDI_STORAGE/val_eval" \
  --base-subsets "$VEDI_STORAGE/val_eval/base_subsets.json" \
  --methods vedi_min \
  --out "$VEDI_STORAGE/val_eval/selection.json"

# Export trained backbone (discards EditSelector head for inference)
python scripts/07_export_checkpoint.py \
  --backbone flexmdm \
  --ckpt "$VEDI_STORAGE/runs/flexmdm_vedi_min_seed42/ckpt_final.pt" \
  --base-checkpoint "$FLEXMDM_CKPT" \
  --out-dir "$VEDI_STORAGE/exported/flexmdm_vedi_min_seed42"
```

See [`scripts/examples/`](../scripts/examples/) for full training, export, and HumanEval(+)/MBPP(+)
evaluation commands on FlexMDM, DreamOn, and fixed-length backbones.

---

## 2. Paper-to-Code Ablation Map

All comparison arms and ablations run through `scripts/06_train.py` with identical
optimization settings (Table 5):

| Paper Experiment | Flags |
|---|---|
| **VEDI-Min / VEDI-Random** *(Table 1)* | `--method vedi_min` (or `vedi_random`) `--alignment-mode exact_lcs` |
| **Repair SFT / Repair SFT + Draft** *(Table 1)* | `--method repair_sft` (or `repair_sft_draft`) |
| **Reference ProSeCo / Reference Edit** *(Fig. 4)* | `--method reference_proseco --correction-coeff 1.0` / `--method reference_edit` |
| **Synthetic Corruption / Random-Region** *(Fig. 5)* | `--method synthetic_corruption` / `--recon-region random` |
| **w/o alignment** *(Table 2)* | `--alignment-mode positional` |
| **w/o INSERT / DELETE / REMASK** *(Table 2)* | `--selector-exclude-ops insert` (or `delete`, `remask`) |
| **Detached VEDI** *(Table 2)* | `--detach-selector` |
| **AST-hybrid alignment** *(Appendix B.2)* | `--alignment-mode ast_hybrid` |
| **Fixed-length Dream-Coder / DiffuCoder** *(Appendix B.5)* | `--backbone dream --terminal-eos` |

---

## 3. De-identified Provenance Records

Provenance metadata referenced in the paper's Reproducibility Statement is stored under
[`provenance/`](../provenance/):

- [`split_manifest.json`](../provenance/split_manifest.json) — TACO corpus digest and train/validation counts.
- [`decontamination_summary.json`](../provenance/decontamination_summary.json) — decontamination policy SHA-256, benchmark pins, and removal counts.
- [`flexmdm_checkpoint.sha256`](../provenance/flexmdm_checkpoint.sha256) — SHA-256 digests of the released FlexMDM base checkpoint files.
