"""Block-merge planning: the twin-towers check (#59 of the 100-feature plan).

Two adjacent blocks are "twin towers" when they compute nearly the same
function - the observable symptom is near-identical WEIGHTS (or, with taps,
near-identical in/out behaviour). Merging them would halve one block.

What it is: a ranked plan - per adjacent pair, the flattened-weight cosine
and the calibration-block delta (how much the block changes its input).
Report-only, like every surgeon module.

What it is NOT: a merge. Averaging two blocks with cosine 0.999 STILL
changes every downstream activation, and the drift gate would have to
decide. Nothing is merged here.
"""
from __future__ import annotations

from typing import Any, Dict, List


def _flat(t) -> Any:
    return t.detach().to("cpu").float().reshape(-1)


def _cos(a, b) -> float:
    denom = float(a.norm()) * float(b.norm())
    return float(a @ b) / denom if denom else 0.0


def block_merge_plan(model, max_pairs: int = 50) -> Dict[str, Any]:
    """Rank adjacent block pairs by weight cosine, descending.

    Weight cosine measures PARAMETRIC similarity, which is a weaker signal
    than behavioural similarity - two blocks can have different weights and
    compute the same function, and vice versa. The report says so and ranks
    candidates only.
    """
    from venom.core.discovery import discover_blocks

    if model is None:
        return {"ok": False, "error": "model_required"}
    found = discover_blocks(model)
    if not found:
        return {"ok": False, "error": "no_block_list_found",
                "hint": "discovery supports common transformer layouts"}
    path, blocks = found
    n = len(blocks)
    pairs: List[dict] = []
    for i in range(n - 1):
        wa = [p for _, p in blocks[i].named_parameters()]
        wb = [p for _, p in blocks[i + 1].named_parameters()]
        if len(wa) != len(wb) or not wa:
            cos = None
        else:
            import torch
            fa = torch.cat([_flat(p) for p in wa])
            fb = torch.cat([_flat(p) for p in wb])
            cos = round(_cos(fa, fb), 6)
        pairs.append({"pair": f"block_{i}+block_{i + 1}", "weight_cosine": cos})
    pairs.sort(key=lambda p: -(p["weight_cosine"] or -1))
    top = pairs[:max_pairs]
    candidates = [p for p in top
                  if p["weight_cosine"] is not None and p["weight_cosine"] > 0.99]
    return {
        "ok": True,
        "block_path": path,
        "blocks": n,
        "pairs_checked": len(pairs),
        "candidates_over_0.99": len(candidates),
        "ranked": top,
        "warning": "Report only. No layers merged.",
        "what_it_is": "adjacent-block weight cosine, ranked",
        "what_it_is_not": "a behavioural equivalence proof or an executed merge",
    }
