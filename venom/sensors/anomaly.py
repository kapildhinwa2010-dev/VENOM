"""Layer anomaly detection from the captured hidden states (#38 of the plan).

The plan asked for "attention pattern anomaly detection". The Bus captures
per-layer HIDDEN STATES, not attention matrices, so this is the honest
version of that idea: per-layer activation norms, z-scored across the
network's own layers; a layer whose norm is many standard deviations from
the network's usual is flagged as an outlier.

What it is: a statistical outlier detector over the captured residual-stream
norms. Cheap, gradient-free, works on any host that exposes taps.

What it is NOT: attention analysis. The bus does not capture attention
weights, so nothing here can say "head 5 of layer 9 attended strangely". A
flagged layer is "unusually large/small activation", a hint about where to
look next, never a verdict.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

from venom.sensors.consensus import _layer_order


def detect_layer_anomalies(taps: Dict[str, Any],
                           threshold: float = 2.5) -> Dict[str, Any]:
    caveat = (
        "Statistical outlier detection over per-layer hidden-state L2 norms, "
        "z-scored across the captured layers. The bus captures hidden states, "
        "not attention weights, so this is NOT attention anomaly detection; a "
        "flag is a hint about where to look, never a verdict."
    )
    if not taps:
        return {"error": "no taps captured - attach the bus before calling this",
                "caveat": caveat}
    if not 0.0 < float(threshold):
        return {"error": "threshold must be positive", "caveat": caveat}

    order = _layer_order(taps)
    norms: List[float] = []
    rows: List[Dict[str, Any]] = []
    for name in order:
        hidden = taps[name]
        try:
            norm_val = float(hidden.norm().item())
        except AttributeError:
            norm_val = float(math.sqrt(sum(float(x) ** 2 for x in hidden)))
        norms.append(norm_val)
        rows.append({"layer": int(str(name).rsplit("_", 1)[-1]),
                     "norm": round(norm_val, 4)})

    n = len(norms)
    if n < 3:
        return {"error": "need_at_least_3_layers", "n": n, "caveat": caveat}
    mean = sum(norms) / n
    var = sum((v - mean) ** 2 for v in norms) / n
    std = math.sqrt(var)
    # A constant signal has zero spread: every layer is "normal" because
    # nothing varies, and inventing a z-score there would be a lie.
    if std == 0.0:
        for r in rows:
            r["z"] = 0.0
        return {"ok": True, "layers": rows, "anomalies": [],
                "threshold": float(threshold),
                "note": "all layer norms are identical; no z-score exists",
                "caveat": caveat}
    anomalies = []
    for r in rows:
        z = (r["norm"] - mean) / std
        r["z"] = round(z, 4)
        if abs(z) > float(threshold):
            anomalies.append({"layer": r["layer"], "z": r["z"],
                              "direction": "high" if z > 0 else "low"})
    return {"ok": True, "layers": rows, "anomalies": anomalies,
            "threshold": float(threshold),
            "norm_stats": {"mean": round(mean, 4), "std": round(std, 4)},
            "caveat": caveat}
