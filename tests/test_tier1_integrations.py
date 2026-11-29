"""Tier-1 sibling integrations: fluidtech's exact register, TMU's clock.

These tests run against the REAL sibling code. When a sibling is not
importable (no install, no VENOM_SIBLINGS_DIR checkout) the tests skip -
a missing sibling is a supported configuration, not a failure. Tier 2 is
asserted NOT wired: the exact register and the clock are the whole tier-1
surface.
"""
from __future__ import annotations

import pytest

from venom.integrations._loader import load

FLUID_OK = load("fluidlayer") is not None
TMU_OK = load("tmu") is not None


# ------------------------------------------------------------------ fluidtech
@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_tier1_exact_round_trip():
    from venom.integrations.tier1 import FluidTier1
    reg = FluidTier1(capacity=16)
    for key, val in (("capital of france", "Paris"),
                     ("capital of japan", "Tokyo"),
                     ("k", "short-key value")):
        out = reg.remember(key, val)
        assert out["ok"] is True and out["append_only"] is True
        got = reg.recall(key)
        assert got["ok"] is True and got["status"] == "hit"
        assert got["value"] == val
        assert got["trust"] == 0


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_tier1_append_only_latest_wins():
    from venom.integrations.tier1 import FluidTier1
    reg = FluidTier1(capacity=16)
    reg.remember("capital of france", "Paris")
    reg.remember("capital of france", "Lutetia")
    got = reg.recall("capital of france")
    assert got["value"] == "Lutetia"
    assert got["slot"] == 1
    assert reg.stats()["used_slots"] == 2


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_tier1_fails_loud_on_corrupted_signature():
    from venom.integrations.tier1 import FluidTier1
    reg = FluidTier1(capacity=16)
    reg.remember("capital of france", "Paris")
    reg._register.sig[0] = reg._register.sig[0] + 1
    got = reg.recall("capital of france")
    assert got["ok"] is False
    assert got["status"] == "abstain"
    assert got["reason"] == "not_found_or_signature_mismatch"


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_tier1_refuses_overflow_instead_of_growing():
    from venom.integrations.tier1 import FluidTier1
    reg = FluidTier1(capacity=2)
    assert reg.remember("a", "1")["ok"] is True
    assert reg.remember("b", "2")["ok"] is True
    full = reg.remember("c", "3")
    assert full["ok"] is False and full["error"] == "register_full"
    assert reg.recall("a")["value"] == "1"
    assert reg.stats()["fill_fraction"] == 1.0


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_tier1_empty_inputs_refused():
    from venom.integrations.tier1 import FluidTier1
    reg = FluidTier1(capacity=4)
    assert reg.remember("", "x")["ok"] is False
    assert reg.remember("x", "")["ok"] is False


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_tier1_tier2_not_wired():
    from venom.integrations.tier1 import FluidTier1
    reg = FluidTier1(capacity=4)
    assert reg.TIER == 1
    for tier2_name in ("sheaf", "diffuse", "graft", "fluid_state", "combined"):
        assert not hasattr(reg, tier2_name)


# ------------------------------------------------------------------------ TMU
@pytest.mark.skipif(not TMU_OK, reason="TMU sibling not importable")
def test_tmu_clock_ticks_and_state():
    from venom.integrations.tier1 import TmuClockTier1
    clock = TmuClockTier1(budget_s=2.0)
    first = clock.tick(tokens=3)
    assert first["ok"] is True and first["step"] == 1 and first["tokens"] == 3
    assert first["delta_ms"] >= 0.0
    second = clock.tick(tokens=1)
    assert second["step"] == 2
    state = clock.state()
    assert state["step"] == 2 and state["tokens"] == 4
    assert state["budget_s"] == 2.0


@pytest.mark.skipif(not TMU_OK, reason="TMU sibling not importable")
def test_tmu_clock_budget_is_settable():
    from venom.integrations.tier1 import TmuClockTier1
    clock = TmuClockTier1()
    assert clock.set_budget(0.5) == {"ok": True, "budget_s": 0.5}
    assert clock.state()["budget_s"] == 0.5


@pytest.mark.skipif(not TMU_OK, reason="TMU sibling not importable")
def test_tmu_tier2_not_wired():
    from venom.integrations.tier1 import TmuClockTier1
    clock = TmuClockTier1()
    assert clock.TIER == 1
    for tier2_name in ("time_management_unit", "encode_time", "condition"):
        assert not hasattr(clock, tier2_name)


# -------------------------------------------------------------- plugin tools
@pytest.mark.skipif(not (FLUID_OK and TMU_OK),
                    reason="both siblings required for the tool surface")
def test_tier1_plugin_tools_register_and_call():
    from venom.integrations.tier1 import register_tier1_tools
    from venom.tools.plugins import PluginRegistry

    plugins = PluginRegistry()
    out = register_tier1_tools(plugins, capacity=16)
    assert out["ok"] is True and out["skipped_missing"] == []
    for name in ("venom.fluid_remember", "venom.fluid_recall",
                 "venom.fluid_stats", "venom.clock_tick", "venom.clock_state"):
        assert plugins.has(name)

    assert plugins.call("venom.fluid_remember",
                        {"key": "language of brazil",
                         "value": "portuguese"})["ok"] is True
    got = plugins.call("venom.fluid_recall", {"key": "language of brazil"})
    assert got["status"] == "hit" and got["value"] == "portuguese"
    assert plugins.call("venom.clock_tick", {"tokens": 1})["ok"] is True
    assert plugins.call("venom.clock_state", {})["ok"] is True
