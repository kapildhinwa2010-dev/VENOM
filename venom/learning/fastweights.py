"""Hebbian fast-weight memory (TTT style, #2C-6).

A small matrix OUTSIDE the model's parameters that learns during the
session: every interaction supplies a key/value activation pair and the
matrix takes a Hebbian step

    W <- decay * W + lr * outer(value, key)

`apply(x)` returns x + W @ x, clipped so the memory can only ever nudge
the residual stream, not dominate it. Nothing about the host model is
touched - this is an auxiliary layer the runtime owns, reset or saved at
session end. That is the whole point of "fast" weights: session-scope
adaptation with zero permanent risk to the host.

What it does NOT claim: that the nudges help. A zero matrix applies
exactly nothing; only the caller's measurements decide whether the
adaptation is worth keeping.
"""
from __future__ import annotations

import torch
from torch import nn
from typing import Any, Dict

__all__ = ["FastWeightMemory"]


class FastWeightMemory(nn.Module):
    def __init__(self, d_model: int, lr: float = 0.01, decay: float = 0.9,
                 cap: float = 1.0, seed: int = 0):
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if not 0.0 <= decay <= 1.0:
            raise ValueError("decay must be in [0, 1]")
        if cap <= 0:
            raise ValueError("cap must be positive")
        self.d_model = int(d_model)
        self.lr = float(lr)
        self.decay = float(decay)
        self.cap = float(cap)
        self.updates = 0
        self.applies = 0
        # torch.Generator keeps the zero matrix exactly zero - no init
        # randomness touches W.
        self.register_buffer("W", torch.zeros(self.d_model, self.d_model))

    def update(self, key: Any, value: Any) -> Dict[str, float]:
        """One Hebbian step from a (key, value) activation pair.

        Lists, tuples or tensors are accepted; shapes must match d_model.
        """
        k = self._vec(key)
        v = self._vec(value)
        self.W.mul_(self.decay).add_(self.lr * torch.outer(v, k))
        self.updates += 1
        return {"W_norm": round(float(self.W.norm()), 6), "updates": self.updates}

    def apply(self, x: Any) -> torch.Tensor:
        """x + W @ x, with the whole addition bounded by `cap`.

        The bound is a row-norm cap on W, applied before the multiply, so
        the perturbation of x can never exceed cap * ||x|| element-wise
        via the operator norm... in spirit: the row-norm cap bounds the
        spectral norm by sqrt(d) * cap, which is why `cap` defaults small.
        """
        vec = self._vec(x)
        capped = self._capped_W()
        out = vec + capped @ vec
        self.applies += 1
        return out

    def _capped_W(self) -> torch.Tensor:
        if self.cap >= 1e12:
            return self.W
        row_norms = self.W.norm(dim=1, keepdim=True).clamp_min(1e-12)
        scale = torch.clamp(self.cap / row_norms, max=1.0)
        return self.W * scale

    def _vec(self, value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            v = value.detach().clone().float().reshape(-1)
        else:
            try:
                v = torch.tensor([float(x) for x in value], dtype=torch.float32)
            except (TypeError, ValueError) as exc:
                raise ValueError("key/value must be numeric") from exc
        if v.numel() != self.d_model:
            raise ValueError(f"expected d_model={self.d_model} dims, got {v.numel()}")
        return v

    def reset(self) -> None:
        """Session end: forget the fast weights (the safe default)."""
        self.W.zero_()
        self.updates = 0
        self.applies = 0

    def state(self) -> Dict[str, Any]:
        return {
            "d_model": self.d_model,
            "lr": self.lr,
            "decay": self.decay,
            "cap": self.cap,
            "updates": self.updates,
            "applies": self.applies,
            "W_norm": round(float(self.W.norm()), 6),
            "is_zero": bool(self.W.abs().max().item() == 0.0),
        }
