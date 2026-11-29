"""Curve integration: LLM-EQUATION.

LLM-EQUATION turns measured (x, y) curves into closed-form equations. It
fits a library of families (power, exponential, log, sigmoid, linear,
through-origin linear), selects by BIC, and then applies the honest test:
fit on the first half of the curve, predict the unseen second half. An
equation card is issued either way - "equation" or "curve-fit-only".

What it does NOT prove: that the fitted law generalises beyond the curve it
was distilled from. The verdict is bounded by one extrapolation half of one
curve.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence

from venom.integrations._base import fail, guard, ok, require

SOURCE_LLM_EQUATION = "LLM-EQUATION"


def equation_available() -> bool:
    """Is the LLM-EQUATION sibling importable?"""
    from venom.integrations._loader import load
    return load("llm_equation") is not None


def equation_run(x: Optional[Sequence[float]] = None,
                 y: Optional[Sequence[float]] = None,
                 name: str = "venom_curve",
                 holdout: float = 0.8) -> Dict[str, Any]:
    """Distill one (x, y) curve into an equation card.

    What it does: calls LLM-EQUATION's own ``equation_card`` on the points
    supplied. Without points, a small measured-style demo curve (a power law
    with noise) is distilled instead, so the call always has something
    honest to report.

    What it does NOT prove: that the returned family is the true generator
    of the curve, or that the holdout verdict transfers to new data. It also
    needs numpy, which is optional - without it the adapter degrades to
    ``{"ok": False}`` like every other integration.
    """
    def _run():
        module, failure = require("llm_equation", SOURCE_LLM_EQUATION)
        if failure is not None:
            return failure
        import numpy as np

        if x is None or y is None:
            xs = np.arange(1.0, 17.0)
            ys = 5.0 * xs ** -1.5 * (1 + 0.01 * np.sin(xs))
            curve_name = "demo_power_law"
        else:
            if len(x) != len(y):
                return fail(SOURCE_LLM_EQUATION,
                            "x and y must have the same length")
            xs = np.asarray(x, dtype=float)
            ys = np.asarray(y, dtype=float)
            curve_name = name
        card = module.equation_card(curve_name, xs, ys, holdout)
        best = card.get("best") or {}
        return ok(
            SOURCE_LLM_EQUATION,
            curve=card.get("curve"),
            n_points=card.get("n_points"),
            verdict=card.get("verdict"),
            family=best.get("family"),
            equation=best.get("equation"),
            r2=best.get("r2"),
            r2_holdout=best.get("r2_holdout"),
            note=(
                "The verdict comes from one extrapolation half of one "
                "curve. 'equation' means the held-out half was predicted; "
                "it is not a claim that the law generalises further."
            ),
        )
    return guard(SOURCE_LLM_EQUATION, _run)
