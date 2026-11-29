"""Full fluidtech + TMU surface: the capability registry tests.

Runs against the REAL sibling code. When a sibling is not importable the
tests skip - a missing sibling is a supported configuration, not a failure.

Layering: tier 1 (exact register + clock) is asserted in
``test_tier1_integrations.py``; this module covers EVERYTHING ELSE in both
repositories. Reports are honest: a capability that the sibling's own code
cannot run in this environment shows up as ok=False in the report and is
asserted only for its reporting shape, never faked.
"""
from __future__ import annotations

import pytest

from venom.integrations._loader import load

FLUID_OK = load("fluidlayer") is not None
TMU_OK = load("tmu") is not None


# ------------------------------------------------------------------ fluidtech
@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_full_report_runs_every_capability():
    from venom.integrations.fluidtech_full import fluidtech_full_report
    rep = fluidtech_full_report()
    assert rep["ok"] is True
    assert rep["total"] == 20
    assert rep["ok_count"] == 20
    for name, cap in rep["capabilities"].items():
        assert cap["ok"] is True, f"{name}: {cap.get('error')}"


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_capability_map_lists_tier1_pointer():
    from venom.integrations.fluidtech_full import fluidtech_capability_map
    names = [c["name"] for c in fluidtech_capability_map()]
    assert "register_exact" in names
    assert len(names) == 21


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_sheaf_balanced_laplacian():
    from venom.integrations.fluidtech_full import cap_sheaf
    out = cap_sheaf()
    assert out["ok"] is True
    assert out["balanced"] is True
    assert out["balance_residual"] == 0.0


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_diffusion_spectrum_measured():
    from venom.integrations.fluidtech_full import cap_diffusion
    out = cap_diffusion()
    assert out["ok"] is True
    assert out["lam_max"] > out["lam2"] > 0.0
    assert len(out["cheb_coeffs"]) == 5  # m=4 -> DCT-I gives m+1 coefficients
    assert len(out["band_times"]) == 4  # n_bands=3 -> 4 band edges


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_quantization_roundtrip_bounded():
    from venom.integrations.fluidtech_full import cap_quantize
    out = cap_quantize([1.0, -2.0, 3.0])
    assert out["ok"] is True
    assert out["reduction_x"] == 4.0
    assert out["max_abs_error"] <= out["scale"]


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_kv_caches_bounded():
    from venom.integrations.fluidtech_full import cap_kv_sharded, cap_kv_superfluid
    sharded = cap_kv_sharded(max_size=6, tokens=10)
    assert sharded["ok"] is True and sharded["bounded"] is True
    assert sharded["size"] <= 6
    superfluid = cap_kv_superfluid(max_size=2, tokens=6)
    assert superfluid["ok"] is True
    assert superfluid["cache_size"] <= 2
    assert superfluid["evicted_tokens"] == [0, 1, 2, 3]
    assert superfluid["superfluid_tokens"] == 4
    assert superfluid["superfluid_retrieved_shape"] == [1, 4]


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_kv_base_layer_forward():
    from venom.integrations.fluidtech_full import cap_kv_base
    out = cap_kv_base(d=8, seq=4)
    assert out["ok"] is True
    assert out["output_shape"] == [4, 8]


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_graft_branches_forward():
    from venom.integrations.fluidtech_full import (cap_graft_numpy,
                                                   cap_graft_refactored,
                                                   cap_graft_torch)
    assert cap_graft_numpy()["ok"] is True
    assert cap_graft_torch()["ok"] is True
    ref = cap_graft_refactored()
    assert ref["ok"] is True
    assert ref["mask_unmask_roundtrip"] == 7


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_bulletproof_reports_forward_honestly():
    from venom.integrations.fluidtech_full import cap_graft_bulletproof
    out = cap_graft_bulletproof()
    assert out["ok"] is True
    assert out["mask_unmask_roundtrip"] == 42
    assert out["hash_store_roundtrip"] == 42
    assert "gguf" in out["gguf_schema_keys"][0] or out["gguf_schema_keys"]
    assert "forward_probe" in out


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_autodiff_grads_measured():
    from venom.integrations.fluidtech_full import cap_autodiff
    out = cap_autodiff()
    assert out["ok"] is True
    assert out["grad_a"] == [3.0, 4.0]
    assert out["grad_b"] == [1.0, 2.0]


@pytest.mark.skipif(not FLUID_OK, reason="fluidtech sibling not importable")
def test_fluid_tokenizers_and_memory_adapter():
    from venom.integrations.fluidtech_full import cap_memory_adapter, cap_tokenizers
    tok = cap_tokenizers()
    assert tok["ok"] is True and tok["bpe_roundtrip"] is True
    adapter = cap_memory_adapter(d=4)
    assert adapter["ok"] is True
    assert adapter["read_shape"] is not None


# ---------------------------------------------------------------------- TMU
@pytest.mark.skipif(not TMU_OK, reason="tmu sibling not importable")
def test_tmu_full_report_runs_every_capability():
    from venom.integrations.tmu_full import tmu_full_report
    rep = tmu_full_report()
    assert rep["ok"] is True
    assert rep["total"] == 17
    assert rep["ok_count"] == 17
    for name, cap in rep["capabilities"].items():
        assert cap["ok"] is True, f"{name}: {cap.get('error')}"


@pytest.mark.skipif(not TMU_OK, reason="tmu sibling not importable")
def test_tmu_core_reports_identity_at_init():
    from venom.integrations.tmu_full import cap_tmu_core
    out = cap_tmu_core(hidden_dim=16)
    assert out["ok"] is True
    assert out["identity_at_init"] is True


@pytest.mark.skipif(not TMU_OK, reason="tmu sibling not importable")
def test_tmu_pace_and_loop_plan_measured():
    from venom.integrations.tmu_full import cap_loop_plan, cap_pacing
    pace = cap_pacing(num_layers=8, pace=0.8, budget=0.5)
    assert pace["ok"] is True
    assert 1 <= pace["decision"]["active_layers"] <= 8
    plan = cap_loop_plan(num_layers=6)
    assert plan["ok"] is True
    assert "plan" in plan and "advanced_plan" in plan


@pytest.mark.skipif(not TMU_OK, reason="tmu sibling not importable")
def test_tmu_difficulty_heuristic_ordered():
    from venom.integrations.tmu_full import cap_difficulty
    easy = cap_difficulty("Hi?")
    hard = cap_difficulty("Derive the spectral gap bound and explain its "
                          "consequences for mixing time in detail")
    assert easy["ok"] is True and hard["ok"] is True
    assert hard["heuristic"] >= easy["heuristic"]


@pytest.mark.skipif(not TMU_OK, reason="tmu sibling not importable")
def test_tmu_traffic_snapshot_counts():
    from venom.integrations.tmu_full import cap_traffic
    out = cap_traffic("req-1", prompt_tokens=12, generated_tokens=30)
    assert out["ok"] is True
    snap = out["snapshot"]
    assert snap["completed_in_window"] == 1
    assert snap["active_requests"] == 0


@pytest.mark.skipif(not TMU_OK, reason="tmu sibling not importable")
def test_tmu_cuda_timer_honest_degradation():
    from venom.integrations.tmu_full import cap_cuda_cycle_timer
    out = cap_cuda_cycle_timer()
    assert out["ok"] is True
    import torch
    if not torch.cuda.is_available():
        assert out["available"] is False
        assert out["reason"] == "cuda_required"


@pytest.mark.skipif(not TMU_OK, reason="tmu sibling not importable")
def test_tmu_system_monitor_snapshot():
    from venom.integrations.tmu_full import cap_system_monitor
    out = cap_system_monitor("cpu")
    assert out["ok"] is True
    assert "mem_pressure" in out["snapshot"]


# ------------------------------------------------------------- plugin tools
@pytest.mark.skipif(not (FLUID_OK and TMU_OK), reason="siblings not importable")
def test_full_plugin_tools_register_and_call():
    from venom.integrations.fluidtech_full import register_full_tools as reg_f
    from venom.integrations.tmu_full import register_full_tools as reg_t
    from venom.integrations.tier1 import register_tier1_tools
    from venom.tools.plugins import PluginRegistry

    plugins = PluginRegistry()
    t1 = register_tier1_tools(plugins)
    f1 = reg_f(plugins)
    t2 = reg_t(plugins)
    assert len(t1["registered"]) == 5
    assert len(f1["registered"]) == 7
    assert len(t2["registered"]) == 7
    all_names = [n for reg in (t1, f1, t2) for n in reg["registered"]]
    assert len(all_names) == len(set(all_names))

    assert plugins.call("venom.fluid_sheaf", {"n": 5})["ok"] is True
    assert plugins.call("venom.fluid_kv", {})["sharded"]["ok"] is True
    assert plugins.call("venom.tmu_pace", {})["ok"] is True
    assert plugins.call("venom.tmu_report", {})["ok_count"] == 17
    assert plugins.call("venom.fluid_report", {})["ok_count"] == 20


def test_reports_degrade_without_siblings(monkeypatch):
    import venom.integrations._loader as loader
    from venom.integrations import fluidtech_full, tmu_full

    monkeypatch.setattr(loader, "load", lambda name: None)
    monkeypatch.setattr(fluidtech_full, "load", lambda name: None)
    monkeypatch.setattr(tmu_full, "load", lambda name: None)

    fr = fluidtech_full.fluidtech_full_report()
    assert fr["ok_count"] == 0
    assert all(not cap["ok"] for cap in fr["capabilities"].values())
    tr = tmu_full.tmu_full_report()
    assert tr["ok_count"] == 0
    assert all(not cap["ok"] for cap in tr["capabilities"].values())
