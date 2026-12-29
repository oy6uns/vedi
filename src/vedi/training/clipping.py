"""Per-module gradient clipping (`split_clip`).

Optionally clips the backbone and EditSelector parameter groups separately at
`max_norm` each rather than pooling them into a single global norm.
"""
from __future__ import annotations

from typing import Iterable

import torch


def split_clip(backbone_params: Iterable[torch.nn.Parameter], selector_params: Iterable[torch.nn.Parameter],
               max_norm: float = 1.0) -> dict[str, float]:
    """Clip the two parameter sets separately at `max_norm` each (in place, like `clip_grad_norm_`).

    Returns the pre-clip norms, whether each set was clipped and the scale applied, plus `grad/total_norm`
    = sqrt(backbone^2 + selector^2) of the pre-clip norms (comparable to the global mode's logged value).
    A set with no gradient (e.g. the selector on a step whose loss never reached it) has norm 0 and is not clipped.
    """
    bb = [p for p in backbone_params if p.grad is not None]
    sel = [p for p in selector_params if p.grad is not None]
    nb = float(torch.nn.utils.clip_grad_norm_(bb, max_norm)) if bb else 0.0
    ns = float(torch.nn.utils.clip_grad_norm_(sel, max_norm)) if sel else 0.0
    return {
        "grad/backbone_norm": nb,
        "grad/selector_norm": ns,
        "grad/backbone_clipped": 1.0 if nb > max_norm else 0.0,
        "grad/selector_clipped": 1.0 if ns > max_norm else 0.0,
        "grad/backbone_scale": min(1.0, max_norm / nb) if nb > 0 else 1.0,
        "grad/selector_scale": min(1.0, max_norm / ns) if ns > 0 else 1.0,
        "grad/total_norm": (nb * nb + ns * ns) ** 0.5,
        "grad/clipped": 1.0 if (nb > max_norm or ns > max_norm) else 0.0,
    }


__all__ = ["split_clip"]
