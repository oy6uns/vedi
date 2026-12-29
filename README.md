<div align="center">

# Learning from Failures: Verified Edit Distillation for Diffusion Language Models

<br>

<!-- TODO: replace # with paper / arXiv URL -->
[![Paper](https://img.shields.io/badge/Paper-arXiv-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white)](#)
[![Project Page](https://img.shields.io/badge/Project-Page-0EA5E9?style=for-the-badge&logo=githubpages&logoColor=white)](https://oy6uns.github.io/vedi/)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-22C55E?style=for-the-badge)](LICENSE)

<br>

[Overview](#overview) &nbsp;&middot;&nbsp;
[Main Results](#main-results) &nbsp;&middot;&nbsp;
[Quickstart](#quickstart) &nbsp;&middot;&nbsp;
[Reproduce](docs/REPRODUCE.md) &nbsp;&middot;&nbsp;
[Citation](#citation)

<br>

<img src="assets/fig1_teaser.png" width="96%" alt="Three ways to learn from the same student failure: reference full rewrite, repair full rewrite, and VEDI edit transition." />

<p><em><strong>Figure 1.</strong> Standard SFT treats a repair as a full rewrite, supervising every token. <strong>VEDI</strong> aligns the student's failure with an execution-verified teacher repair and supervises only where to edit and how to reconstruct the edited region.</em></p>

</div>

---

> [!NOTE]
> **TL;DR:** 97% of execution-verified repairs change response length, breaking fixed-position supervision. **VEDI** aligns each student failure $s$ with its verified repair $r^*$ via exact token-level LCS, jointly trains an `EditSelector` head and backbone-native local reconstruction on a single diffusion backbone, and **discards the selector at inference** so generation uses the original sampler with zero extra test-time steps or teacher calls.

## News
- **[Release]** Official PyTorch implementation, backbone configs, evaluation harness patch, and de-identified provenance records are released.

---

## Overview

<div align="center">
  <img src="assets/vedi_framework.png" width="96%" alt="VEDI training and inference framework." />
  <p><em><strong>VEDI training and inference.</strong> Edit-location supervision (<code>EditSelector</code>) and local edit-region reconstruction jointly update one diffusion backbone; at inference, the selector is discarded and the backbone runs with its original sampler.</em></p>
</div>

<details>
<summary><strong>Failure-Conditioned Repair Construction (Figure 2)</strong></summary>
<br />
<div align="center">
  <img src="assets/failure_to_repair.png" width="56%" alt="Failure-conditioned verified repair construction." />
</div>
</details>

---

## Supported Backbones

| Backbone | Family | Length Control | Training Config | Inference Sampler |
|---|---|---|---|---|
| **FlexMDM (8B)** | Variable-length | Insertion head ($\bar{a}=2.9$) | [`configs/backbones/flexmdm.yaml`](configs/backbones/flexmdm.yaml) | Native FlexMDM (512 steps) |
| **DreamOn (7B)** | Variable-length | `[expand]` / `[delete]` | [`configs/backbones/dreamon.yaml`](configs/backbones/dreamon.yaml) | Native DreamOn (adaptive) |
| **Dream-Coder (7B)** | Fixed-length *(App. B.5)* | Terminal EOS (512 canvas) | [`configs/backbones/dream_coder.yaml`](configs/backbones/dream_coder.yaml) | Fast-dLLM dual cache |
| **DiffuCoder (7B)** | Fixed-length *(App. B.5)* | Terminal EOS (512 canvas) | [`configs/backbones/diffucoder.yaml`](configs/backbones/diffucoder.yaml) | Fast-dLLM dual cache |

---

## Core Mechanism in 15 Lines

VEDI's core modules live in [`src/vedi/editing/align_lcs.py`](src/vedi/editing/align_lcs.py), [`src/vedi/models/edit_selector.py`](src/vedi/models/edit_selector.py), and [`src/vedi/training/objective.py`](src/vedi/training/objective.py):

```python
from vedi.editing.align_lcs import align_texts_lcs
from vedi.models.edit_selector import EditSelector
from vedi.training.objective import edit_mask_nll

# 1. Insertion-aware exact token-LCS alignment: failure s -> verified repair r*
plan = align_texts_lcs(student_draft, verified_repair, tokenizer)
# plan.token_actions: KEEP (0) / REMASK (1) / DELETE (2) for each draft token
# plan.gap_actions:   NO_INSERT (0) / INSERT_MASK (1) for each inter-token gap

# 2. EditSelector predicts where to edit from backbone hidden states h(x, s)
selector = EditSelector(hidden_size=hidden_states.size(-1))
logits = selector(hidden_states)

# 3. Group-normalized selector loss L_select (Eq. 3), summed with L_local (Eq. 4)
mask_out = edit_mask_nll(
    logits["token_logits"], logits["gap_logits"],
    token_targets, gap_targets, token_valid, gap_valid,
)
```

---

## Main Results

Pass@1 (%) across five code benchmarks (3-seed mean ± std for trained arms; parentheses show $\Delta$ vs. Base):

| Backbone | Method | TACO | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|---:|
| **FlexMDM (8B)** | Base | 1.93 | 50.00 | 46.57 | 64.00 | 54.35 |
| | Synthetic Corruption | 2.63 ± 0.26 | 44.82 ± 0.97 | 41.35 ± 1.26 | 63.45 ± 2.42 | 53.90 ± 2.41 |
| | Repair SFT | 2.94 ± 0.31 | 47.76 ± 0.71 | 43.95 ± 1.00 | 64.40 ± 0.76 | 54.63 ± 1.13 |
| | Repair SFT + Draft | 3.41 ± 0.42 | 48.21 ± 2.55 | 44.70 ± 2.52 | 65.10 ± 1.63 | 55.51 ± 1.46 |
| | VEDI-Random | **3.70 ± 0.68** | 53.76 ± 1.11 | 50.67 ± 0.89 | **68.28 ± 1.30** | **58.69 ± 1.36** |
| | **VEDI-Min** | 3.54 ± 0.28 `(+1.61)` | **54.42 ± 0.70** `(+4.42)` | **51.04 ± 0.65** `(+4.47)` | 67.50 ± 0.94 `(+3.50)` | 58.05 ± 0.77 `(+3.70)` |
| **DreamOn (7B)** | Base | 3.11 | 52.44 | 48.17 | 70.37 | 58.99 |
| | Synthetic Corruption | 3.15 ± 0.68 | 51.22 ± 1.83 | 47.92 ± 1.37 | 69.75 ± 1.07 | 59.88 ± 0.55 |
| | Repair SFT | 3.94 ± 0.14 | 55.49 ± 1.06 | 52.85 ± 1.54 | 71.52 ± 0.66 | 59.70 ± 0.55 |
| | Repair SFT + Draft | 3.90 ± 0.08 | 59.55 ± 1.27 | 55.84 ± 1.01 | **75.57 ± 0.93** | 63.40 ± 0.55 |
| | VEDI-Random | **4.73 ± 0.25** | 62.80 ± 0.61 | 59.50 ± 0.61 | 72.57 ± 2.02 | 62.70 ± 0.92 |
| | **VEDI-Min** | 4.65 ± 0.40 `(+1.54)` | **64.84 ± 2.88** `(+12.40)` | **60.87 ± 1.11** `(+12.70)` | 72.75 ± 0.70 `(+2.38)` | **63.58 ± 0.81** `(+4.59)` |

<details>
<summary><strong>Fixed-Length Backbones (Appendix B.5, Table 13: Dream-Coder 7B &amp; DiffuCoder 7B)</strong></summary>
<br />

| Backbone | Method | TACO | HumanEval | HumanEval+ | MBPP | MBPP+ |
|---|---|---:|---:|---:|---:|---:|
| **Dream-Coder (7B)** | Base | 4.86 | 63.41 | 58.54 | **74.60** | **61.90** |
| | Reference SFT | 4.23 ± 0.25 | 60.98 ± 3.23 | 57.72 ± 3.57 | 70.63 ± 0.26 | 58.02 ± 0.55 |
| | Teacher-Solution SFT | 3.94 ± 0.90 | 59.96 ± 1.53 | 56.30 ± 2.75 | 73.19 ± 1.33 | 59.79 ± 1.65 |
| | Repair SFT | 5.60 ± 0.43 | 61.38 ± 2.54 | 57.93 ± 2.66 | 73.90 ± 0.67 | 60.67 ± 1.00 |
| | **VEDI** | **6.48 ± 0.12** | **68.09 ± 2.14** | **63.41 ± 1.06** | 73.99 ± 1.25 | 61.20 ± 0.61 |
| **DiffuCoder (7B)** | Base | 4.98 | 73.78 | 72.56 | 70.37 | 57.67 |
| | Reference SFT | 4.65 ± 0.63 | 71.14 ± 1.27 | 68.09 ± 0.93 | 74.43 ± 1.86 | 62.61 ± 1.30 |
| | Teacher-Solution SFT | 4.86 ± 0.87 | 69.11 ± 2.31 | 65.45 ± 2.82 | 74.34 ± 0.70 | 62.79 ± 1.07 |
| | Repair SFT | 5.48 ± 1.32 | 71.95 ± 1.06 | 67.68 ± 1.06 | 75.40 ± 0.70 | 63.67 ± 1.59 |
| | **VEDI** | **6.72 ± 0.45** | **77.24 ± 0.35** | **73.37 ± 0.35** | **76.46 ± 0.70** | **65.34 ± 0.53** |

</details>

---

## Quickstart

```bash
git clone https://github.com/oy6uns/vedi.git
cd vedi
pip install -e .
cp configs/paths.env.example configs/paths.env
```

For FlexMDM training and HumanEval(+)/MBPP(+) evaluation, set up the pinned upstream
harness via [`third_party/README.md`](third_party/README.md). Ready-to-run training,
export, and evaluation recipes for all backbones are in [`scripts/examples/`](scripts/examples/):

```bash
bash scripts/examples/run_flexmdm.sh       # FlexMDM (8B) — Table 1
bash scripts/examples/run_dreamon.sh       # DreamOn (7B) — Table 1
bash scripts/examples/run_fixed_length.sh  # Dream-Coder / DiffuCoder (7B) — Appendix B.5
```

For the full 4-stage pipeline (TACO preparation, rollout collection, verified teacher
repair, validation checkpoint selection, and all Table 2 / Figure 4–5 ablation flags),
see **[`docs/REPRODUCE.md`](docs/REPRODUCE.md)**.

---

## Repository Structure

| Directory | Contents |
|---|---|
| [`src/vedi/`](src/vedi/) | Core library: `EditSelector`, exact-LCS & AST alignment, backbone objectives, execution sandbox, and samplers. |
| [`scripts/`](scripts/) | Stage-by-stage pipeline (`01_`–`09_`) and runnable recipes in [`scripts/examples/`](scripts/examples/). |
| [`configs/`](configs/) | Hyperparameter YAMLs (Tables 5, 6, 12), teacher config, and local path template. |
| [`provenance/`](provenance/) | De-identified corpus split, decontamination summary, and base checkpoint SHA-256 records. |
| [`third_party/`](third_party/) | Pinned upstream commits and DreamOn evaluation harness patch. |
| [`docs/`](docs/REPRODUCE.md) | Full reproduction guide and Paper-to-Code ablation table. |

---

## Citation

```bibtex
@misc{vedi2027,
  title = {Learning from Failures: Verified Edit Distillation for Diffusion Language Models},
  year  = {2027},
  url   = {https://oy6uns.github.io/vedi/}
}
```

## Acknowledgments

This codebase builds on [FlexMDM](https://github.com/SeunggeunKimkr/genuine-any-order), [DreamOn](https://github.com/DreamLM/DreamOn), [Dream-Coder](https://huggingface.co/Dream-org/Dream-Coder-v0-Base-7B), [DiffuCoder](https://github.com/apple/ml-diffucoder), [Fast-dLLM](https://github.com/NVlabs/Fast-dLLM), [TACO](https://huggingface.co/datasets/BAAI/TACO), and [EvalPlus](https://github.com/evalplus/evalplus).
