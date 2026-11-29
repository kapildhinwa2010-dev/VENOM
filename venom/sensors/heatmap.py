"""Layer-wise entropy heatmap (#37 of the 100-feature plan).

For every captured layer, project the hidden state through the final norm +
LM head (the logit lens) and measure the ENTROPY of the resulting softmax.
Low entropy = the layer's readout is nearly decided; high entropy = the
readout is spread thin. Rendered as a compact ASCII heatmap.

What it is: a per-layer description of how spread out the logit-lens
distribution is, at the last position of the captured sequence.

What it is NOT: a claim that high entropy means confusion or hallucination.
Entropy is measured over the FULL vocabulary; a uniform-ish distribution can
also mean genuinely many plausible continuations. The numbers carry no
verdict beyond "this layer's readout is more/less spread out".
"""
from __future__ import annotations

from typing import Any, Dict, List

from venom.sensors.consensus import _layer_order


def entropy_heatmap(taps: Dict[str, Any], norm_module, lm_head, tokenizer,
                    width: int = 40) -> Dict[str, Any]:
    caveat = (
        "Entropy is the Shannon entropy (nats) of the logit-lens softmax over "
        "the full vocabulary, per layer. It describes how spread out each "
        "layer's readout is; it is NOT a hallucination or confusion score."
    )
    if not taps:
        return {"error": "no taps captured - attach the bus before calling this",
                "caveat": caveat}
    if norm_module is None or lm_head is None:
        return {"error": "norm_module and lm_head are required", "caveat": caveat}

    import math

    import torch

    order = _layer_order(taps)
    per_layer: List[Dict[str, Any]] = []
    with torch.no_grad():
        for name in order:
            hidden = taps[name]
            if hidden.dim() >= 3:
                hidden = hidden[0, -1, :]
            else:
                hidden = hidden[-1, :]
            logits = lm_head(norm_module(hidden))
            probs = torch.softmax(logits, dim=-1)
            entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
            top = torch.max(probs)
            per_layer.append({
                "layer": int(str(name).rsplit("_", 1)[-1]),
                "entropy": round(entropy, 4),
                "max_prob": round(float(top.item()), 4),
            })

    if not per_layer:
        return {"error": "no usable layers", "caveat": caveat}

    lo = min(r["entropy"] for r in per_layer)
    hi = max(r["entropy"] for r in per_layer)
    span = (hi - lo) or 1.0
    filled = "\u2588"
    empty = "\u00b7"
    lines = []
    for r in per_layer:
        bar = int(round((r["entropy"] - lo) / span * width))
        lines.append(f"L{r['layer']:>3} |{filled * bar}{empty * (width - bar)}| "
                     f"{r['entropy']:.3f}")
    heatmap = "\n".join(lines)
    n = len(per_layer)
    mean = sum(r["entropy"] for r in per_layer) / n
    var = sum((r["entropy"] - mean) ** 2 for r in per_layer) / n
    return {
        "ok": True,
        "layers": per_layer,
        "entropy": {"min": round(lo, 4), "max": round(hi, 4),
                    "mean": round(mean, 4),
                    "std": round(math.sqrt(var), 4)},
        "heatmap": heatmap,
        "note": ("bar length is relative: shortest-entropy layer = 0 blocks, "
                 "highest = full width"),
        "caveat": caveat,
    }
