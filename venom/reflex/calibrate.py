"""Measure the host's margin distribution and derive the low_margin threshold.

The reflex's `margin_threshold` was a fixed 0.15 for every host. That is a
guess. This module replaces the guess with a measurement: run the host over
calibration prompts, collect the margin (top1 - top2) of the final position
of each prompt, and let the caller pick a percentile of that distribution.

What this does NOT prove: that the calibration prompts resemble real traffic.
The percentile is a policy choice; the module only computes it from measured
margins and reports the whole distribution alongside the suggestion.
"""
from __future__ import annotations

from typing import Any, Dict, List


def collect_margins(model, tokenizer, prompts: List[str]) -> Dict[str, Any]:
    """Run each prompt once and record the last-position margin (top1 - top2).

    Failures are reported per prompt, not raised: a prompt that cannot be
    tokenized is a data point ("unusable"), not a crash.
    """
    import torch

    margins: List[float] = []
    failures: List[dict] = []
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    with torch.no_grad():
        for p in prompts:
            try:
                ids = tokenizer(p, return_tensors="pt")
                logits = model(**ids).logits[0, -1]
                top2 = torch.topk(logits, 2).values
                margins.append(float(top2[0] - top2[1]))
            except Exception as exc:  # noqa: BLE001 - one bad prompt is one point
                failures.append({"prompt": p, "error": str(exc)})
    if was_training and hasattr(model, "train"):
        model.train()
    return {
        "ok": True,
        "margins": [round(m, 6) for m in margins],
        "failures": failures,
        "n_ok": len(margins),
        "n_failed": len(failures),
    }


def calibrate(model, tokenizer, prompts: List[str],
              percentile: float = 25.0) -> Dict[str, Any]:
    """Measure margins over the prompts and suggest a low_margin threshold.

    Returns the Reflex.calibrated_threshold verdict plus the measured
    distribution, so the suggested number can always be audited against the
    data that produced it.
    """
    from venom.reflex.triggers import Reflex

    collected = collect_margins(model, tokenizer, prompts)
    verdict = Reflex.calibrated_threshold(collected["margins"],
                                          percentile=percentile)
    return {
        "ok": verdict.get("ok", False),
        "measurement": collected,
        "verdict": verdict,
        "note": (
            "The suggested threshold is a percentile of the margins these "
            "calibration prompts produced. It transfers to real traffic only "
            "as far as the prompts resemble that traffic."
        ),
    }
