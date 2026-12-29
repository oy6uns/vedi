"""Vendored Fast-dLLM v1 Dream inference utilities (NVlabs/Fast-dLLM @ a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b;
license in LICENSE.fast_dllm), used for fixed-length evaluation (Appendix B.5)."""
from .configuration_dream import DreamConfig
from .modeling_dream import DreamModel

FAST_DLLM_COMMIT = "a9b81e4caa240c8cad4f7dc1889ff4852a0fca5b"


def load_fastdllm_dream(checkpoint: str, device: str = "cuda"):
    """Dream-Coder/DiffuCoder weights (snapshot or exported checkpoint) in the cache-capable Fast-dLLM modeling class, with the block-wise
    sampler bound exactly as Fast-dLLM's eval.py binds it (diffusion_generate and _sample from generation_utils_block)."""
    import types
    import torch
    from .generation_utils_block import DreamGenerationMixin as BlockMixin
    model = DreamModel.from_pretrained(checkpoint, torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().to(device)
    if getattr(model.config, "expand_token_id", None):
        raise RuntimeError("checkpoint carries <|expand|>: a DreamOn model, not fixed-length Dream")
    model.diffusion_generate = types.MethodType(BlockMixin.diffusion_generate, model)
    model._sample = types.MethodType(BlockMixin._sample, model)
    return model
