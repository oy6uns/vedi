# Third-Party Dependencies

VEDI builds on the following open-source diffusion language model repositories.
Clone the pinned commits below before running FlexMDM training or HumanEval/MBPP benchmark evaluation.

| Repository | Role | Pinned Commit | License |
|---|---|---|---|
| [FlexMDM (`genuine-any-order`)](https://github.com/SeunggeunKimkr/genuine-any-order) | FlexMDM (8B) model, training process, and HumanEval/MBPP evaluation harness | `77c2124074f6d89933dd05c34f920516b82bc65f` | Apache-2.0 |
| [DreamOn](https://github.com/DreamLM/DreamOn) | DreamOn (7B) reference checkpoint (`Dream-org/DreamOn-v0-7B`) | `8a0a54918412eda9402a327646f7f067f7160ec8` | Apache-2.0 |
| [Fast-dLLM](https://github.com/NVlabs/Fast-dLLM) | Block-wise KV-cache inference for fixed-length Dream-Coder & DiffuCoder (vendored minimal Dream utilities in `src/vedi/sampling/fastdllm_dream/`) | `a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b` | See `LICENSE.fast_dllm` |

## Setup (FlexMDM + Benchmark Harness Patch)

```bash
git clone https://github.com/SeunggeunKimkr/genuine-any-order.git third_party/genuine-any-order
cd third_party/genuine-any-order
git checkout 77c2124074f6d89933dd05c34f920516b82bc65f
git apply ../patches/flexmdm_dreamon_eval.patch
```

The patch (`third_party/patches/flexmdm_dreamon_eval.patch`) adds the `--model dreamon`
adapter to `FlexMDM/evals/humaneval_compare/generate.py` so DreamOn can be evaluated
through the same HumanEval(+)/MBPP(+) harness as FlexMDM and Dream-Coder.
