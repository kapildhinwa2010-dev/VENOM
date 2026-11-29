"""Gradual pruning schedules (#62 of the 100-feature plan).

One-shot pruning at a target sparsity is the most destructive way to prune.
A schedule spreads the same target over `steps` increasing fractions, so a
host can re-calibrate (or at least re-measure) between steps.

What it is: a plan - fractions per step, monotone, ending exactly at the
target. `describe()` renders it.

What it is NOT: an executed prune. VENOM's surgeon stays report-only; the
caller applies each step with its own tooling (e.g. `venom.prune`), and the
drift gate still decides whether anything survives.
"""
from __future__ import annotations

from typing import List


def plan(target: float, steps: int = 4, warmup: int = 0) -> dict:
    """Build a monotone sparsity schedule reaching `target` in `steps` steps.

    A LINEAR ramp: step i prunes to `target * i / active` (active = steps -
    warmup), so the first cut is the gentlest and the last step lands exactly
    on the target. `warmup` initial steps hold at 0.0 (measure-only rounds).
    """
    if not 0.0 < target < 1.0:
        return {"ok": False, "error": "target_must_be_in_(0,1)"}
    if steps < 1:
        return {"ok": False, "error": "steps_must_be_ge_1"}
    if warmup < 0 or warmup >= steps:
        return {"ok": False, "error": "warmup_must_be_0..<steps"}

    active = steps - warmup
    fracs: List[float] = [0.0] * warmup
    for i in range(1, active + 1):
        # linear ramp from target/active to target; last step IS the target
        fracs.append(round(target * i / active, 6))
    fracs[-1] = round(target, 6)

    # enforce monotone (rounding can only tie, never invert, but be exact)
    for i in range(1, len(fracs)):
        if fracs[i] < fracs[i - 1]:
            fracs[i] = fracs[i - 1]

    schedule = [{"step": i, "fraction": f,
                 "describe": "measure-only" if f == 0.0 else f"prune to {f:.4f} sparsity"}
                for i, f in enumerate(fracs)]
    return {
        "ok": True,
        "target": round(target, 6),
        "steps": steps,
        "warmup": warmup,
        "schedule": schedule,
        "monotone": all(fracs[i - 1] <= fracs[i] for i in range(1, len(fracs))),
        "ends_at_target": abs(fracs[-1] - target) < 1e-9,
        "what_it_is": "a monotone sparsity plan; execution is the caller's job",
        "what_it_is_not": "an executed prune or a guarantee the host survives it",
    }


def check_progress(schedule: dict, current_fraction: float) -> dict:
    """Where an executed prune stands relative to its schedule.

    Honest about drift in BOTH directions: ahead of schedule is reported as
    `ahead`, not celebrated, because an overshoot is also off-plan.
    """
    if not schedule.get("ok"):
        return {"ok": False, "error": "plan_required"}
    fracs = [s["fraction"] for s in schedule["schedule"]]
    target = schedule["target"]
    cf = round(float(current_fraction), 6)
    step = 0
    for i, f in enumerate(fracs):
        if cf >= f - 1e-9:
            step = i
    if cf > target + 1e-9:
        state = "ahead_of_plan"
    elif cf < fracs[min(step + 1, len(fracs) - 1)] - 1e-9:
        state = "behind_plan"
    else:
        state = "on_plan"
    return {"ok": True, "current": cf, "target": target,
            "step_index": step, "state": state,
            "what_it_is_not": "a quality assessment of the pruned model"}
