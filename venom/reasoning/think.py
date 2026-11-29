"""Uncertainty-triggered thinking (self-correction loop, #2C-1).

When the host's last measured uncertainty is high (low margin, high
entropy), VENOM rewrites the prompt into a scratchpad/Chain-of-Thought
form instead of letting the host answer in one shot. When uncertainty is
low the prompt is returned untouched - confident questions should not
pay a reasoning tax.

What it does: a deterministic prompt rewrite plus a decision function
over a margin (float) or an uncertainty dict (as produced by
`venom.sensors.uncertainty.token_uncertainty`).

What it does NOT do:
  * it does not measure the CURRENT prompt. The only uncertainty VENOM
    has at prompt-rewrite time was measured on the PREVIOUS forward
    pass, so the trigger acts one turn behind. This is a reflex, not a
    prediction, and `should_think` reports which source it used.
  * it does not force the host to reason. A wrapped prompt is a hint;
    a weak host may ignore it entirely.
  * it does not change any weight or tensor. Undo = do not wrap.
"""
from __future__ import annotations

from typing import Dict, Optional, Union

COT_SUFFIX = "Think step by step before giving the final answer."
SCRATCHPAD_SUFFIX = (
    "Work through this on a scratchpad: state what is being asked, "
    "what you know, then conclude."
)

_STYLES = {"cot": COT_SUFFIX, "scratchpad": SCRATCHPAD_SUFFIX}


def should_think(uncertainty: Union[float, Dict[str, float], None],
                 threshold: float = 0.1) -> Dict[str, object]:
    """Decide whether the next prompt should be wrapped for reasoning.

    `uncertainty` may be:
      * None            -> no measurement exists: do not think, and say why.
      * a float margin  -> think when margin < threshold.
      * an uncertainty dict -> uses the `margin` key when present, else
        the `is_uncertain` flag.

    The threshold compares against the MARGIN (top1 - top2 probability),
    matching the reflex's margin semantics, not entropy.
    """
    if not 0.0 < threshold < 1.0:
        return {"think": False, "reason": "bad_threshold",
                "detail": "threshold must be in (0, 1)"}
    if uncertainty is None:
        return {"think": False, "reason": "no_measurement",
                "note": "uncertainty must be measured, never assumed"}
    if isinstance(uncertainty, (int, float)):
        margin = float(uncertainty)
        source = "margin"
    else:
        source = "uncertainty_dict"
        if "margin" in uncertainty:
            margin = float(uncertainty["margin"])
        else:
            return {"think": bool(uncertainty.get("is_uncertain")),
                    "reason": "is_uncertain_flag", "source": source}
    return {"think": margin < threshold, "margin": margin,
            "threshold": threshold, "reason": "margin_below_threshold",
            "source": source}


def wrap_scratchpad(prompt: str, style: str = "cot") -> str:
    """Rewrite a prompt into scratchpad form. Idempotent by construction
    check: wrapping an already-wrapped prompt appends the directive again,
    which callers avoid by only wrapping when `should_think` flipped."""
    suffix = _STYLES.get(style)
    if suffix is None:
        raise ValueError(f"unknown style: {style!r} (use 'cot' or 'scratchpad')")
    if not prompt or not prompt.strip():
        raise ValueError("empty prompt")
    return f"{prompt.rstrip()}\n{suffix}"


class ThinkGate:
    """Stateful wrapper the runtime uses per prompt.

    Holds the last uncertainty the host reported and the style to use,
    so `runtime.prompt_for()` stays a one-liner. Counts rewrites in
    `rewrites` - the honest overhead number.
    """

    def __init__(self, threshold: float = 0.1, style: str = "cot"):
        self.threshold = threshold
        self.style = style
        self.rewrites = 0
        self.last_reason: Optional[Dict[str, object]] = None

    def maybe(self, prompt: str,
              uncertainty: Union[float, Dict[str, float], None]) -> str:
        decision = should_think(uncertainty, self.threshold)
        self.last_reason = decision
        if not decision.get("think"):
            return prompt
        self.rewrites += 1
        return wrap_scratchpad(prompt, self.style)
