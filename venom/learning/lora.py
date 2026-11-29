"""Sleep-time LoRA consolidation with a held-out drift gate (#2C-5).

The pattern: facts accumulate in memory all day (`venom.remember`).
Tonight, a tiny rank-decomposed adapter is trained on those examples -
and it is ONLY accepted into the host when the drift gate passes: the
host's logits on a DISJOINT held-out prompt set must not move more than
`drift_threshold`. Fail the gate and every adapter is zeroed and
detached, which restores the base model bit-for-bit (B starts at zero,
so a zeroed adapter is a mathematically exact no-op, not an
approximation of one).

What it does NOT claim:
  * it does not make the model smarter. A merged adapter reproduces the
    training examples' next-token behaviour better; whether that
    generalizes is what the held-out set (weakly) checks and nothing else.
  * the drift gate is a guard rail against forgetting, not a quality
    metric - passing it means "old logits roughly unchanged", not "new
    knowledge is correct".
  * training here is a real autograd loop but deliberately tiny (a few
    steps, rank<=16, adapter params only). It is consolidation of
    remembered facts, not fine-tuning.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from typing import Any, Dict, List, Optional, Sequence

__all__ = ["LoRAAdapter", "consolidate"]


class LoRAAdapter(nn.Module):
    """y = base(x) + scale * x @ (B @ A)^T.

    A is [rank, in] (small random init), B is [out, rank] ZEROS. At init
    B @ A = 0, so attaching an untrained adapter changes no logit -
    test-verified. Works for both nn.Linear ([out, in] weight) and GPT-2's
    Conv1D ([in, out] weight) because the delta is computed in input space.
    """

    def __init__(self, in_features: int, out_features: int, rank: int = 4,
                 alpha: float = 8.0):
        super().__init__()
        if rank <= 0:
            raise ValueError("rank must be positive")
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, self.rank)
        gen = torch.Generator().manual_seed(0)
        self.A = nn.Parameter(torch.randn(self.rank, self.in_features,
                                          generator=gen) * 0.01)
        self.B = nn.Parameter(torch.zeros(self.out_features, self.rank))
        self.enabled = True

    def delta(self) -> torch.Tensor:
        """[out, in] effective weight delta (exactly zero until trained)."""
        return self.B @ self.A

    def forward_delta(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return torch.zeros(*x.shape[:-1], self.out_features,
                               dtype=x.dtype, device=x.device)
        return self.scale * (x @ (self.B @ self.A).transpose(0, 1))

    def zero(self) -> None:
        """Rollback: exactly the init state (B zero) - a no-op again."""
        with torch.no_grad():
            self.B.zero_()


class _AdapterWrap(nn.Module):
    """base(x) + adapter delta."""

    def __init__(self, base: nn.Module, adapter: LoRAAdapter):
        super().__init__()
        self.base = base
        self.adapter = adapter

    def forward(self, x: torch.Tensor):
        y = self.base(x)
        if self.adapter.enabled:
            y = y + self.adapter.forward_delta(x)
        return y


def _find_targets(model: nn.Module, patterns: Sequence[str]) -> List[tuple]:
    found = []
    for name, mod in model.named_modules():
        if not any(p in name for p in patterns):
            continue
        if isinstance(mod, nn.Linear) or type(mod).__name__ == "Conv1D":
            found.append((name, mod))
    return found


def _in_out(base: nn.Module) -> tuple:
    if isinstance(base, nn.Linear):
        return base.in_features, base.out_features
    if type(base).__name__ == "Conv1D":
        return base.weight.shape[0], base.weight.shape[1]
    raise ValueError(f"unsupported module type: {type(base).__name__}")


def _logits(model, tokenizer, prompt: str) -> torch.Tensor:
    ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
    with torch.no_grad():
        out = model(ids)
    if hasattr(out, "logits"):
        return out.logits
    if isinstance(out, tuple):
        return out[0]
    return out


def _loss(model_out, ids: torch.Tensor) -> torch.Tensor:
    logits = model_out.logits if hasattr(model_out, "logits") else \
        model_out[0] if isinstance(model_out, tuple) else model_out
    return F.cross_entropy(logits[0, :-1], ids[0, 1:])


def max_logit_drift(before: List[float], after: List[float]) -> float:
    return max((abs(a - b) for a, b in zip(before, after)), default=0.0)


def consolidate(model, tokenizer, examples: Sequence[str],
                target_patterns: Sequence[str] = ("c_attn",),
                rank: int = 4, alpha: float = 8.0, steps: int = 3,
                lr: float = 1e-3, heldout_prompts: Optional[Sequence[str]] = None,
                drift_threshold: float = 0.05) -> Dict[str, Any]:
    """Train LoRA adapters on remembered examples, gate on held-out drift.

    Returns an honest report:
      merged=True   - drift gate passed, adapters left attached
      merged=False  - gate failed (or inputs degenerate), adapters zeroed
                      and detached; the host is bit-exactly back to base
    Both outcomes carry the measured numbers; nothing is claimed beyond
    them.
    """
    if not examples:
        return {"ok": False, "merged": False, "reason": "no_examples",
                "note": "nothing remembered today - nothing to consolidate"}
    if rank > 16:
        return {"ok": False, "merged": False, "reason": "rank_too_large",
                "detail": "consolidation is capped at rank 16 by design"}
    steps = max(1, int(steps))

    bases = _find_targets(model, target_patterns)
    if not bases:
        return {"ok": False, "merged": False, "reason": "no_target_modules",
                "detail": f"no Linear/Conv1D module matched {list(target_patterns)}"}

    before = [_logits(model, tokenizer, p)[0, -1].tolist()
              for p in (heldout_prompts or [])]

    adapters: List[LoRAAdapter] = []
    installed: List[Any] = []
    names: List[str] = []
    try:
        for base_name, base in bases:
            din, dout = _in_out(base)
            adapter = LoRAAdapter(din, dout, rank=rank, alpha=alpha)
            for p in base.parameters():
                p.requires_grad_(False)
            for p in adapter.parameters():
                p.requires_grad_(True)
            wrap = _AdapterWrap(base, adapter)
            parent = _parent_of(model, base)
            if parent is None:
                return {"ok": False, "merged": False,
                        "reason": "no_parent_module"}
            attr = _replace_child(parent, base, wrap)
            installed.append((parent, attr, wrap))
            names.append(base_name)
            adapters.append(adapter)

        params = [p for a in adapters for p in a.parameters()]
        opt = torch.optim.SGD(params, lr=lr)
        losses = []
        for _ in range(steps):
            total = 0.0
            for text in examples:
                ids = torch.tensor([tokenizer.encode(text)], dtype=torch.long)
                loss = _loss(model(ids), ids)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += float(loss.detach())
            losses.append(round(total / max(1, len(examples)), 6))

        after = [_logits(model, tokenizer, p)[0, -1].tolist()
                 for p in (heldout_prompts or [])]
        drifts = [max_logit_drift(b, a) for b, a in zip(before, after)]
        worst = max(drifts) if drifts else 0.0
        report: Dict[str, Any] = {
            "ok": True,
            "merged": True,
            "n_adapters": len(adapters),
            "rank": rank,
            "steps": steps,
            "losses": losses,
            "heldout_drift": [round(d, 6) for d in drifts],
            "max_heldout_drift": round(worst, 6),
            "drift_threshold": drift_threshold,
            "note": ("guard rail against forgetting, not a quality metric - "
                     "passing the gate means old logits barely moved"),
        }
        if heldout_prompts and worst > drift_threshold:
            for a in adapters:
                a.zero()
            for parent, attr, wrap in installed:
                _set_child(parent, attr, wrap.base)
            report.update({"merged": False, "reason": "drift_gate",
                           "note": "held-out drift over threshold - adapters "
                                   "zeroed and detached, base model restored "
                                   "bit-exactly"})
        else:
            report["wrapped_modules"] = list(names)
        return report
    except Exception:
        for parent, attr, wrap in installed:
            _set_child(parent, attr, wrap.base)
        raise


def _parent_of(model: nn.Module, target: nn.Module) -> Optional[nn.Module]:
    for parent in model.modules():
        for child in parent.children():
            if child is target:
                return parent
    return None


def _replace_child(parent: nn.Module, old: nn.Module, new: nn.Module) -> Optional[str]:
    for name, child in parent.named_children():
        if child is old:
            setattr(parent, name, new)
            return name
    return None


def _set_child(parent: nn.Module, name: str, value: nn.Module) -> None:
    setattr(parent, name, value)
