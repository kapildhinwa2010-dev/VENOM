"""MoE expert-routing hooks (#91 of the 100-feature plan).

Detection + measurement for Mixture-of-Experts hosts: find modules that
look like expert banks (a ModuleList of parallel feed-forward experts with
a gate), attach forward COUNTERS (never modifies outputs), and report the
load balance across experts.

What it is: an expert census and per-expert call counters.

What it is NOT: routing control. VENOM does not steer the gate, does not
train it, and does not assume every MoE layout is discovered - a layout the
detector cannot recognise is reported as `no_experts_found`, honestly.
"""
from __future__ import annotations

from typing import Any, Dict, List


def moe_map(model) -> Dict[str, Any]:
    """Find expert banks in a host model.

    A ModuleList qualifies when every member has the SAME parameter shapes
    (parallel experts) and the list has > 1 member. Returns each bank's
    path, expert count and per-expert parameter signature size.
    """
    if model is None:
        return {"ok": False, "error": "model_required"}
    import torch.nn as nn

    banks: List[dict] = []
    for path, mod in model.named_modules():
        if not isinstance(mod, nn.ModuleList) or len(mod) < 2:
            continue
        sigs = [tuple(sorted((n, tuple(p.shape))
                             for n, p in e.named_parameters()))
                for e in mod]
        if sigs and all(s == sigs[0] for s in sigs):
            banks.append({"path": path or "<root>",
                          "experts": len(mod),
                          "signature_params": len(sigs[0])})
    if not banks:
        return {"ok": True, "found": False,
                "note": "no same-shape ModuleList expert bank found",
                "what_it_is_not": "a claim the host is not MoE - only that "
                                  "this detector cannot see one"}
    return {"ok": True, "found": True, "banks": banks}


class ExpertCounter:
    """Forward counters for one expert bank. Read-only: outputs untouched."""

    def __init__(self, bank_path: str, experts):
        self.path = bank_path
        self.counts = [0] * len(experts)
        self._handles = []
        for i, expert in enumerate(experts):
            def make_hook(idx):
                def hook(module, args, output):
                    self.counts[idx] += 1
                    return output
                return hook
            self._handles.append(
                expert.register_forward_hook(make_hook(i)))

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    def report(self) -> dict:
        total = sum(self.counts)
        n = len(self.counts) or 1
        even = total / n
        chi_sq = sum((c - even) ** 2 / even for c in self.counts) if even else 0.0
        balance = round(1.0 - min(1.0, chi_sq / (n * max(even, 1))), 6) \
            if total else None
        return {
            "path": self.path,
            "counts": list(self.counts),
            "total": total,
            "load_balance": balance,
            "what_it_is": "measured per-expert call counts over the run",
            "what_it_is_not": "routing control - the gate was never touched",
        }


def attach_expert_counters(model) -> Dict[str, Any]:
    """Attach read-only counters to every detected expert bank."""
    m = moe_map(model)
    if not m.get("found"):
        return m
    counters: List[ExpertCounter] = []
    for bank in m["banks"]:
        mod = model
        for part in bank["path"].split("."):
            if not part or part == "<root>":
                continue
            mod = getattr(mod, part, None)
            if mod is None:
                break
        if mod is None:
            continue
        counters.append(ExpertCounter(bank["path"], mod))
    return {"ok": True, "found": True, "counters": counters,
            "what_it_is": "read-only forward counters",
            "what_it_is_not": "output modification of any kind"}


def expert_report(counters: List[ExpertCounter]) -> Dict[str, Any]:
    """Collect counter reports and detach the hooks."""
    rows = [c.report() for c in counters]
    for c in counters:
        c.detach()
    return {"ok": True, "banks": rows,
            "what_it_is_not": "a claim that balanced routing is optimal"}
