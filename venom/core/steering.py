"""Activation steering (#2C-4): reasoning vectors, no weight changes.

`venom.dial` scales a block's whole output. Steering is narrower: build a
direction (the mean hidden-state difference between prompts that should
behave positively and negatively - the ActAdd recipe), then ADD a scaled
copy of that direction to one layer's residual stream during the forward
pass. Weights never move; undo is removing a hook, which restores the
original path bit-for-bit.

What it does NOT prove: that a steering vector helps. Building and
attaching a vector is an intervention mechanism, not a quality claim.
The norm cap (`max_norm`) is a guard rail against runaway additions, the
same role `max_delta` plays for dials.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

__all__ = ["SteeringVector", "Steerer"]


def _blocks(model) -> List[Any]:
    """Find the transformer blocks of a GPT-2-style (or HF causal) model."""
    for attr in ("h", "layers", "layer"):
        mod = getattr(model, attr, None)
        if mod is None and hasattr(model, "transformer"):
            mod = getattr(model.transformer, attr, None)
        if mod is not None:
            return list(mod)
    raise ValueError("could not locate transformer blocks on this model")


class SteeringVector:
    """A direction in one layer's residual stream."""

    def __init__(self, layer: int, vector: torch.Tensor, source: str = "mean_difference"):
        self.layer = int(layer)
        self.vector = vector.detach().clone()
        self.source = source

    @classmethod
    def build(cls, model, tokenizer, positive_prompts: List[str],
              negative_prompts: List[str], layer: int) -> "SteeringVector":
        """Mean positive activation minus mean negative activation.

        Activations are the block outputs at `layer`, mean-pooled over
        positions. A wrong layer index raises - building a vector for a
        layer that does not exist must fail loudly, not steer nothing.
        """
        if not positive_prompts or not negative_prompts:
            raise ValueError("need both positive and negative prompts")
        blocks = _blocks(model)
        if not 0 <= layer < len(blocks):
            raise ValueError(f"layer {layer} out of range (model has "
                             f"{len(blocks)} blocks)")

        captured: List[torch.Tensor] = []

        def hook(module, inputs, output):
            out = output[0] if isinstance(output, tuple) else output
            captured.append(out.detach().float().mean(dim=1))

        handle = blocks[layer].register_forward_hook(hook)
        try:
            with torch.no_grad():
                for prompt in positive_prompts:
                    _run(model, tokenizer, prompt)
            pos = torch.cat(captured).mean(dim=0)
            captured.clear()
            with torch.no_grad():
                for prompt in negative_prompts:
                    _run(model, tokenizer, prompt)
            neg = torch.cat(captured).mean(dim=0)
        finally:
            handle.remove()
        return cls(layer, pos - neg)


def _run(model, tokenizer, prompt: str) -> None:
    ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([ids], dtype=torch.long)
    try:
        model(input_ids)
    except TypeError:
        model(input_ids=input_ids)


class Steerer:
    """Attaches additive steering hooks to block outputs.

    attach(model, {layer: (vector, alpha)}). Each hook computes
    out = out + alpha * vector, clamped to `max_norm` when set. With
    alpha=0.0 the hook returns None and the output is untouched - a
    bit-exact no-op, verified by test like the loop gates.
    """

    def __init__(self, max_norm: Optional[float] = None):
        self.max_norm = max_norm
        self._handles: List[Any] = []
        self.attached: Dict[int, float] = {}

    def attach(self, model, vectors: Dict[int, Tuple[torch.Tensor, float]]) -> "Steerer":
        blocks = _blocks(model)
        for layer, (vector, alpha) in vectors.items():
            if not 0 <= layer < len(blocks):
                raise ValueError(f"layer {layer} out of range")
            if self.max_norm is not None and self.max_norm > 0:
                norm = float(vector.float().norm())
                if norm > self.max_norm:
                    vector = vector * (self.max_norm / norm)
            handle = blocks[layer].register_forward_hook(
                self._make_hook(vector.detach(), float(alpha)))
            self._handles.append(handle)
            self.attached[layer] = float(alpha)
        return self

    @staticmethod
    def _make_hook(vec: torch.Tensor, alpha: float):
        def hook(module, inputs, output):
            if alpha == 0.0:
                return None  # bit-exact no-op: a None hook changes nothing
            out = output[0] if isinstance(output, tuple) else output
            v = vec.to(out.dtype)
            if out.dim() == 3:
                shifted = out + alpha * v.reshape(1, 1, -1)
            else:
                shifted = out + alpha * v
            if isinstance(output, tuple):
                return (shifted,) + tuple(output[1:])
            return shifted
        return hook

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.attached.clear()
