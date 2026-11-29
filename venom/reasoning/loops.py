"""Pure-python half of the layer-loop feature (#2C-3).

  * `complexity_score` - ComplexityRouter's score (norm x entropy mix)
    that measures HOW HARD an input is.
  * `loops_for` - maps that score to a loop count, TMU difficulty-boost
    style, clamped to [min_loops, max_loops], monotone by construction.

The torch-side refiner that consumes these loop counts is
`venom.reasoning.refine.LayerLoopRefiner` (import lazily; torch needed).

Design sources, read and re-implemented natively (not imported):
  * TMU `src/tmu/looping.py` (DLR-IA): zero-init tanh gates, per-layer
    loops, difficulty boost.
  * ComplexityRouter `complexityrouter.py`: complexity_score.

What it does NOT claim: that looping improves anything. Loop counts are
a compute-spending policy, not a quality claim.
"""
from __future__ import annotations

import math
from typing import Any

def complexity_score(vector: Any) -> float:
    """ComplexityRouter's score: L2 norm x (0.5 + 0.5 * norm-entropy).

    Entropy is computed over the absolute activations as an unnormalized
    distribution. Returns 0.0 for an empty/degenerate vector rather than
    raising.
    """
    try:
        vals = [abs(float(v)) for v in vector.tolist()] if hasattr(vector, "tolist") \
            else [abs(float(v)) for v in vector]
    except Exception:  # noqa: BLE001 - degenerate input scores zero
        return 0.0
    vals = [v for v in vals if not math.isnan(v)]
    if not vals:
        return 0.0
    norm = math.sqrt(sum(v * v for v in vals))
    total = sum(vals)
    if total <= 0:
        return norm * 0.5
    ent = -sum((v / total) * math.log(v / total + 1e-12) for v in vals if v > 0)
    max_ent = math.log(len(vals))
    norm_ent = ent / max_ent if max_ent > 0 else 0.0
    return norm * (0.5 + 0.5 * norm_ent)


def loops_for(score: float, max_loops: int = 3,
              difficulty_boost: float = 1.5, min_loops: int = 0,
              score_ceiling: float = 1.5) -> int:
    """Map a ComplexityRouter-style score to a loop count.

    score ~ 0 -> min_loops; score >= score_ceiling -> max_loops, linear in
    between with the TMU difficulty boost multiplying the share. Clamped
    and monotone by construction.
    """
    if max_loops < min_loops:
        raise ValueError("max_loops must be >= min_loops")
    ceiling = score_ceiling if score_ceiling > 0 else 1.5
    share = max(0.0, min(1.0, score / ceiling))
    share = min(1.0, share * difficulty_boost)
    raw = min_loops + share * (max_loops - min_loops)
    return int(round(raw))
