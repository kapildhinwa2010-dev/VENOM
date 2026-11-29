"""Quantization-aware pruning reports (#60 of the 100-feature plan).

The plan asks for pruning that ACCOUNTS FOR post-prune quantization. The
honest core of that idea is measurable without any runtime: simulate
symmetric int8 quantization per tensor (scale = max|w| / 127, round,
dequantize) and report what the weights would cost and how much error the
rounding introduces - for the CURRENT weights, or for a hypothetical prune
level (zeroed rows keep their zero after quantization, so size/error can be
projected).

What it is: a per-tensor int8 simulation with measured errors.

What it is NOT: an int8 runtime. Nothing is quantized in place; no kernel
runs int8; the numbers describe a hypothetical dtype, not an executed one.
"""
from __future__ import annotations

from typing import Any, Dict, List


def _quantize_sim(t, bits: int = 8):
    """Symmetric per-tensor quantization, measured, not applied."""
    import torch

    w = t.detach().to(torch.float32)
    qmax = (1 << (bits - 1)) - 1  # 127 for int8
    f32_bytes = int(w.numel() * 4)
    int_bytes = int(w.numel() * bits / 8)
    max_abs = float(w.abs().max()) if w.numel() else 0.0
    if max_abs == 0.0:
        # an all-zero tensor costs the same bytes and adds no rounding error
        return {"scale": 0.0, "max_abs_error": 0.0, "relative_error_pct": 0.0,
                "float32_bytes": f32_bytes, "int_bytes": int_bytes}
    scale = max_abs / qmax
    q = torch.clamp(torch.round(w / scale), -qmax, qmax)
    dq = q * scale
    err = (w - dq).abs()
    return {
        "scale": round(scale, 8),
        "max_abs_error": round(float(err.max()), 8),
        "relative_error_pct": round(float(err.sum()) / float(w.abs().sum())
                                    * 100, 6) if float(w.abs().sum()) else 0.0,
        "float32_bytes": f32_bytes,
        "int_bytes": int_bytes,
    }


def quantize_report(model, bits: int = 8, limit: int = 50) -> Dict[str, Any]:
    """Simulated int8 cost + error for every parameter tensor.

    `prune_fraction` style projections belong to the caller: zeroed rows
    contribute zero error and full savings in this simulation, so a caller
    can re-run after pruning to measure the real post-prune numbers.
    """
    if model is None:
        return {"ok": False, "error": "model_required"}
    if not 2 <= bits <= 16:
        return {"ok": False, "error": "bits_must_be_2..16"}
    rows: List[dict] = []
    f32_total = i_total = 0
    worst = None
    for name, p in model.named_parameters():
        sim = _quantize_sim(p, bits)
        sim["name"] = name
        rows.append(sim)
        f32_total += sim["float32_bytes"]
        i_total += sim["int_bytes"]
        if worst is None or sim["relative_error_pct"] > worst["relative_error_pct"]:
            worst = sim
    rows.sort(key=lambda r: -r["relative_error_pct"])
    shown = rows[:limit]
    reduction = round(f32_total / i_total, 4) if i_total else None
    return {
        "ok": True,
        "bits": bits,
        "tensors": len(rows),
        "float32_bytes": f32_total,
        "int_bytes": i_total,
        "reduction_x": reduction,
        "worst_relative_error": {"name": worst["name"],
                                 "pct": worst["relative_error_pct"]} if worst else None,
        "per_tensor": shown,
        "what_it_is": "a simulated per-tensor int8 cost and rounding-error table",
        "what_it_is_not": "an int8 runtime; nothing was quantized in place",
    }
