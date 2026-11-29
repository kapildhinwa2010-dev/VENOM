"""Conv1D <-> Linear conversion (#72 of the 100-feature plan).

GPT-2 stores its attention and FFN projections as `Conv1D` modules - a
Linear with the weight TRANSPOSED (weight shape (in, out) instead of Linear's
(out, in)). Most pruning/quantization tooling speaks Linear, not Conv1D, so
the conversion is the first step of any structured-pruning pass on a GPT-2
family host.

`to_linear(model)` walks every `Conv1D` and replaces it with an `nn.Linear`
holding the transposed weight (and the same bias). The output is bit-identical
for the same input: y = x @ W + b either way.

What it does NOT do: it does not convert back (Linear -> Conv1D), because a
model converted for pruning is a working copy, not a checkpoint to save over
the original. It also does not touch anything but the module swap - configs,
masking hooks and pruning state are the caller's business.
"""
from __future__ import annotations

from typing import List


def to_linear(model) -> dict:
    """Replace every Conv1D with the equivalent nn.Linear, in place."""
    try:
        import torch.nn as nn
        from transformers.pytorch_utils import Conv1D
    except ModuleNotFoundError:
        return {"ok": False, "error": "torch_or_transformers_unavailable"}

    converted: List[str] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, Conv1D):
                linear = nn.Linear(child.weight.shape[0],
                                   child.weight.shape[1],
                                   bias=child.bias is not None)
                with __import__("torch").no_grad():
                    linear.weight.copy_(child.weight.T)
                    if child.bias is not None:
                        linear.bias.copy_(child.bias)
                setattr(module, child_name, linear)
                converted.append(f"{name}.{child_name}".lstrip("."))
    return {"ok": True, "converted": converted, "n_converted": len(converted),
            "note": ("weights transposed in place; outputs are bit-identical "
                     "for the same inputs")}
