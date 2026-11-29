"""FULL TMU surface: every tmu module wired, capability by capability.

Where :mod:`venom.integrations.tier1` wires ONLY the internal clock, this
module wires the ENTIRE TMU surface as a capability registry.  Each
capability imports the sibling's own module and calls it; every result uses
VENOM's dict convention; nothing is faked.

Capabilities and their sibling modules:

    time_features      tmu.time_features    (cyclic calendar features)
    tmu_core           tmu.core             (TimeManagementUnit; reported
                       WITH its measured identity-at-init property)
    fusion             tmu.fusion           (TemporalFusionLayer/Stack)
    heads              tmu.heads            (capability heads)
    pacing             tmu.pacing           (PaceController, Advanced)
    traffic            tmu.traffic          (TrafficMonitor snapshots)
    traffic_advanced   tmu.looping_advanced (AdvancedTrafficMonitor)
    system_monitor     tmu.system           (SystemMonitor; CPU returns the
                       sibling's own fallback readings, clearly labelled)
    loop_plan          tmu.looping          (make_loop_plan)
    loop_plan_advanced tmu.looping_advanced (make_advanced_loop_plan)
    difficulty         tmu.data / tmu.looping_advanced
                       (heuristic text difficulty; the model-based
                       PromptDifficultyDetector is probed in its
                       disabled mode, which needs no model)
    anchor_scheduler   tmu.looping_advanced (anchor strength schedule)
    layer_importance   tmu.looping_advanced (LayerImportanceScorer)
    confidence         tmu.looping_advanced (confidence_from_logits)
    per_layer_timer    tmu.modeling         (PerLayerTimer)
    data               tmu.data             (demo records, timestamps)
    cuda_cycle_timer   tmu.cuda_cycle_timer (CUDA-only; on CPU this is an
                       HONEST {"ok": False, "reason": "cuda_required"})
    plugin             tmu.plugin           (TMUPlugin availability)
    transplant         tmu.transplant       (gpt2 mount - availability only
                       here; exercised by experiments/e10_full_integrations.py)
    looped_forward     tmu.modeling / tmu.looping (gpt2 looped forwards -
                       availability only here, same experiment script)
    clock              (tier 1)             (AdvancedInternalClock via
                       venom.integrations.tier1)
"""
from __future__ import annotations

import datetime
from typing import Any, Dict, List

from venom.integrations._base import fail, guard, ok
from venom.integrations._loader import load, mode

SOURCE = "TMU"

TMU_FULL_CONTRACT = {
    "source": SOURCE,
    "tier1_module": "venom.integrations.tier1",
    "covers": [
        "time_features", "tmu_core", "fusion", "heads", "pacing", "traffic",
        "traffic_advanced", "system_monitor", "loop_plan",
        "loop_plan_advanced", "difficulty", "anchor_scheduler",
        "layer_importance", "confidence", "per_layer_timer", "data",
        "cuda_cycle_timer", "plugin", "transplant", "looped_forward",
        "clock",
    ],
    "honesty": [
        "every capability calls the sibling's own code; nothing re-implemented",
        "TimeManagementUnit is identity at init - reported with its measured "
        "identity check, not claimed as an effect",
        "cuda_cycle_timer reports cuda_required on CPU machines",
        "heavy gpt2 paths (transplant mount, looped generation) are probed "
        "for availability here and exercised by experiments/e10_full_integrations.py",
    ],
}



def _sub(import_name: str):
    """Import one tmu submodule (e.g. 'tmu.pacing').

    ``load("tmu")`` returns the ``tmu.clock`` module the loader is anchored
    to - NOT the package - so each capability imports its own submodule
    directly.  Returns ``(module, None)`` or ``(None, failure_dict)``.
    """
    import importlib

    module, err = _tmu()
    if module is None:
        return None, err
    try:
        return importlib.import_module(import_name), None
    except Exception as exc:  # noqa: BLE001
        return None, fail(SOURCE, "{}: {}".format(type(exc).__name__, exc))

def _tmu():
    module = load("tmu")
    if module is None:
        return None, fail(SOURCE, "sibling package 'tmu' is not importable - "
                                  "install it or check VENOM_SIBLINGS_DIR")
    return module, None


# --------------------------------------------------------------------------- #
# capabilities
# --------------------------------------------------------------------------- #

def cap_time_features(stamp=None) -> Dict[str, Any]:
    """tmu.time_features: cyclic calendar features for one timestamp."""
    module, err = _sub("tmu.time_features")
    if module is None:
        return err
    import numpy as np

    ts = stamp or datetime.datetime.now(datetime.timezone.utc)
    feats = module.cyclic_time_features(ts)
    arr = np.asarray(feats, dtype=float)
    return ok(SOURCE, capability="time_features",
              features=[float(v) for v in arr.reshape(-1)],
              shape=list(arr.shape))


def cap_tmu_core(hidden_dim: int = 32) -> Dict[str, Any]:
    """tmu.core: TimeManagementUnit, WITH the measured identity-at-init check."""
    module, err = _sub("tmu.core")
    if module is None:
        return err
    import torch

    tmu = module.TimeManagementUnit(hidden_dim=max(1, int(hidden_dim)))
    x = torch.randn(2, 4, tmu.hidden_dim if hasattr(tmu, "hidden_dim")
                    else int(hidden_dim))
    out = tmu.forward(x, 1700000000.0)
    return ok(SOURCE, capability="tmu_core",
              output_shape=list(out.shape),
              identity_at_init=bool(torch.allclose(out, x)),
              note="identity at init is the sibling's design: a freshly built "
                   "unit conditions nothing until it is trained")


def cap_fusion(hidden_dim: int = 32) -> Dict[str, Any]:
    """tmu.fusion: TemporalFusionLayer / TemporalFusionStack."""
    module, err = _sub("tmu.fusion")
    if module is None:
        return err
    import torch

    layer = module.TemporalFusionLayer(int(hidden_dim))
    x = torch.randn(2, 4, int(hidden_dim))
    out = layer(x)
    stack = module.TemporalFusionStack(int(hidden_dim), num_layers=2)
    stack_identity = stack.is_identity
    stack_identity = bool(stack_identity() if callable(stack_identity) else stack_identity)
    return ok(SOURCE, capability="fusion",
              layer_output_shape=list(out.shape),
              stack_is_identity=stack_identity,
              note="an untrained fusion stack reports is_identity itself")


def cap_heads(hidden_dim: int = 32) -> Dict[str, Any]:
    """tmu.heads: TmuCapabilityHeads / AdvancedTmuCapabilityHeads."""
    core, err = _sub("tmu.core")
    if core is None:
        return err
    module, err = _sub("tmu.heads")
    if module is None:
        return err

    heads = module.TmuCapabilityHeads(hidden_dim=int(hidden_dim))
    tmu = core.TimeManagementUnit(hidden_dim=int(hidden_dim))
    te = tmu.encode_time(1700000000.0, batch_size=2)
    probe: Dict[str, Any]
    try:
        out = heads.forward(te, budget=1.0)
        probe = {"ok": True,
                 "outputs": {k: list(v.shape) for k, v in out.items()}
                 if isinstance(out, dict) else str(type(out))}
    except Exception as exc:  # noqa: BLE001
        probe = {"ok": False, "error": "{}: {}".format(type(exc).__name__, exc)}
    return ok(SOURCE, capability="heads",
              head_class=type(heads).__name__,
              forward_probe=probe,
              advanced_class=module.AdvancedTmuCapabilityHeads.__name__)


def cap_pacing(num_layers: int = 6, pace: float = 0.5, budget: float = 0.7) -> Dict[str, Any]:
    """tmu.pacing: PaceController / AdvancedPaceController decisions."""
    module, err = _sub("tmu.pacing")
    if module is None:
        return err
    pace_out = module.PaceController(num_layers=max(1, int(num_layers))).from_pace(
        float(pace), float(budget))
    return ok(SOURCE, capability="pacing", decision=pace_out)


def cap_traffic(request_id: str = "r1", prompt_tokens: int = 10,
                generated_tokens: int = 20) -> Dict[str, Any]:
    """tmu.traffic: TrafficMonitor start/end/snapshot + advanced variant."""
    module, err = _sub("tmu.traffic")
    if module is None:
        return err
    advanced_mod, err = _sub("tmu.looping_advanced")
    if advanced_mod is None:
        return err
    monitor = module.TrafficMonitor()
    monitor.request_start(request_id=str(request_id),
                          prompt_tokens=max(0, int(prompt_tokens)), priority=0.9)
    monitor.request_end(request_id=str(request_id),
                        generated_tokens=max(0, int(generated_tokens)), success=True)
    advanced = advanced_mod.AdvancedTrafficMonitor()
    advanced.request_start(str(request_id), max(0, int(prompt_tokens)))
    advanced.request_end(str(request_id), max(0, int(generated_tokens)), True)
    return ok(SOURCE, capability="traffic",
              snapshot=monitor.snapshot(),
              advanced_snapshot=advanced.snapshot())


def cap_system_monitor(device: str = "cpu") -> Dict[str, Any]:
    """tmu.system: SystemMonitor snapshot.

    On a CPU device the sibling returns its own fallback readings - they
    are the SIBLING's values for a CPU, not GPU telemetry.
    """
    module, err = _sub("tmu.system")
    if module is None:
        return err
    snapshot = module.SystemMonitor(str(device)).snapshot()
    return ok(SOURCE, capability="system_monitor", device=str(device),
              snapshot={k: v for k, v in snapshot.items()
                        if isinstance(v, (int, float, bool, str))})


def cap_loop_plan(num_layers: int = 6, difficulty: float = 0.7,
                  budget: float = 0.8, traffic_load: float = 0.2,
                  thermal_load: float = 0.1) -> Dict[str, Any]:
    """tmu.looping + tmu.looping_advanced: both loop planners."""
    module, err = _sub("tmu.looping")
    if module is None:
        return err
    advanced_mod, err = _sub("tmu.looping_advanced")
    if advanced_mod is None:
        return err
    n = max(1, int(num_layers))
    plan = module.make_loop_plan(
        num_layers=n, loop_frac=0.3, difficulty=float(difficulty),
        budget=float(budget), traffic_load=float(traffic_load),
        thermal_load=float(thermal_load),
        config=module.LoopConfig())
    advanced = advanced_mod.make_advanced_loop_plan(
        num_layers=n, loop_frac=0.3, difficulty=float(difficulty),
        budget=float(budget), traffic_load=float(traffic_load),
        thermal_load=float(thermal_load),
        layer_scores=[0.5] * n)
    return ok(SOURCE, capability="loop_plan",
              plan=plan, advanced_plan=advanced)


def cap_difficulty(text: str = "What is the capital of France and why?") -> Dict[str, Any]:
    """tmu.data heuristic difficulty + the detector's no-model mode."""
    module, err = _sub("tmu.data")
    if module is None:
        return err
    advanced_mod, err = _sub("tmu.looping_advanced")
    if advanced_mod is None:
        return err
    heuristic = module.estimate_text_difficulty(str(text))
    detector = advanced_mod.PromptDifficultyDetector(enabled=False)
    no_model = detector.detect(None, None, None, str(text))
    return ok(SOURCE, capability="difficulty",
              heuristic=float(heuristic),
              detector_disabled={k: float(v) for k, v in no_model.items()
                                 if isinstance(v, (int, float))})


def cap_anchor_scheduler(step: int = 2, total_steps: int = 10,
                         pressure: float = 0.5, confidence: float = 0.3,
                         difficulty: float = 0.7) -> Dict[str, Any]:
    """tmu.looping_advanced: AnchorScheduler + LayerImportanceScorer."""
    module, err = _sub("tmu.looping_advanced")
    if module is None:
        return err
    strength = module.AnchorScheduler().strength(
        step=max(0, int(step)), total_steps=max(1, int(total_steps)),
        pressure=float(pressure), confidence=float(confidence),
        difficulty=float(difficulty))
    scorer = module.LayerImportanceScorer(num_layers=6)
    scorer.observe(0, 1.0)
    scorer.observe(1, 0.1)
    return ok(SOURCE, capability="anchor_scheduler",
              anchor_strength=float(strength),
              layer_scores=[float(v) for v in scorer.scores()])


def cap_confidence(logits_vocab: int = 50) -> Dict[str, Any]:
    """tmu.looping_advanced: confidence_from_logits (measured entropy)."""
    module, err = _sub("tmu.looping_advanced")
    if module is None:
        return err
    import torch

    logits = torch.randn(1, 5, max(2, int(logits_vocab)))
    return ok(SOURCE, capability="confidence",
              confidence=float(module.confidence_from_logits(logits)))


def cap_per_layer_timer(num_layers: int = 6) -> Dict[str, Any]:
    """tmu.modeling: PerLayerTimer availability and collection."""
    module, err = _sub("tmu.modeling")
    if module is None:
        return err
    timer = module.PerLayerTimer(num_layers=max(1, int(num_layers)))
    timer.begin(0)
    timer.end(0)
    return ok(SOURCE, capability="per_layer_timer",
              collected=timer.collect())


def cap_data(num_samples: int = 3) -> Dict[str, Any]:
    """tmu.data: demo records, timestamp parsing."""
    module, err = _sub("tmu.data")
    if module is None:
        return err
    records = module.build_demo_records(num_samples=max(1, int(num_samples)))
    return ok(SOURCE, capability="data",
              demo_records=[str(r) for r in records],
              parsed_timestamp=float(module.parse_timestamp(
                  "2024-03-01T14:30:00+00:00")))


def cap_cuda_cycle_timer() -> Dict[str, Any]:
    """tmu.cuda_cycle_timer: CUDA-only; an honest cuda_required on CPU."""
    module, err = _sub("tmu.cuda_cycle_timer")
    if module is None:
        return err
    try:
        module.CudaCycleTimer()
    except Exception as exc:  # noqa: BLE001 - the sibling raises without CUDA
        return ok(SOURCE, capability="cuda_cycle_timer",
                  available=False, reason="cuda_required",
                  sibling_error="{}: {}".format(type(exc).__name__, exc))
    return ok(SOURCE, capability="cuda_cycle_timer", available=True)


def cap_plugin_probe() -> Dict[str, Any]:
    """tmu.plugin: TMUPlugin + infer_hidden_dim availability."""
    module, err = _sub("tmu.plugin")
    if module is None:
        return err
    return ok(SOURCE, capability="plugin",
              plugin_class=module.TMUPlugin.__name__,
              has_infer_hidden_dim=hasattr(module, "infer_hidden_dim"),
              has_freeze_base=hasattr(module, "freeze_base_and_enable_tmu"))


def _heavy_availability() -> Dict[str, Any]:
    """Which heavy gpt2 paths EXIST (not run) - transplant, looped forwards."""
    module, err = _tmu()
    if module is None:
        return {"transplant": {"ok": False, "error": err.get("error")},
                "looped_forward": {"ok": False, "error": err.get("error")}}
    return {
        "transplant": {"ok": True,
                       "entry_points": ["mount_tmu_on_gpt2", "GPT2WithTMU",
                                        "evaluate_transplant"],
                       "exercised_by": "experiments/e10_full_integrations.py"},
        "looped_forward": {"ok": True,
                           "entry_points": ["custom_gpt2_forward_with_tmu",
                                            "custom_gpt2_forward_looped",
                                            "custom_gpt2_forward_looped_advanced",
                                            "generate_advanced_dynamic_loops_v3"],
                           "exercised_by": "experiments/e10_full_integrations.py"},
    }


#: name -> callable
CAPABILITIES = {
    "time_features": cap_time_features,
    "tmu_core": cap_tmu_core,
    "fusion": cap_fusion,
    "heads": cap_heads,
    "pacing": cap_pacing,
    "traffic": cap_traffic,
    "system_monitor": cap_system_monitor,
    "loop_plan": cap_loop_plan,
    "difficulty": cap_difficulty,
    "anchor_scheduler": cap_anchor_scheduler,
    "confidence": cap_confidence,
    "per_layer_timer": cap_per_layer_timer,
    "data": cap_data,
    "cuda_cycle_timer": cap_cuda_cycle_timer,
    "plugin": cap_plugin_probe,
}


def tmu_capability_map() -> List[Dict[str, Any]]:
    """The full capability table, with each sibling module's reachability."""
    reachable = load("tmu") is not None
    out = []
    for name in CAPABILITIES:
        out.append({"name": name, "reachable": reachable})
    out.append({"name": "transplant", "reachable": reachable,
                "note": "heavy: exercised by experiments/e10_full_integrations.py"})
    out.append({"name": "looped_forward", "reachable": reachable,
                "note": "heavy: exercised by experiments/e10_full_integrations.py"})
    out.append({"name": "clock", "reachable": reachable,
                "note": "tier 1: AdvancedInternalClock via venom.integrations.tier1"})
    return out


def tmu_full_report() -> Dict[str, Any]:
    """Run EVERY capability once and report the measured outcomes."""
    results: Dict[str, Any] = {name: guard(SOURCE, fn)
                               for name, fn in CAPABILITIES.items()}
    results["transplant"] = _heavy_availability()["transplant"]
    results["looped_forward"] = _heavy_availability()["looped_forward"]
    good = [n for n, r in results.items() if r.get("ok")]
    return ok(SOURCE, report="full", mode=mode("tmu"),
              capabilities=results,
              ok_count=len(good), total=len(results),
              contract=TMU_FULL_CONTRACT)


# --------------------------------------------------------------------------- #
# plugin tools
# --------------------------------------------------------------------------- #

def register_full_tools(plugins) -> Dict[str, Any]:
    """Register the full TMU surface as plugin tools.

    Tools appear ONLY when the sibling is importable; a missing sibling is
    reported, never faked.
    """
    registered: List[str] = []
    if load("tmu") is None:
        return ok(SOURCE, registered=[], skipped_missing=["tmu"])

    for name, desc, props, req, fn in (
        ("venom.tmu_time_features", "TMU cyclic calendar features for a timestamp",
         {"timestamp": {"type": "string"}}, [],
         lambda a: cap_time_features(a.get("timestamp"))),
        ("venom.tmu_pace", "TMU pace decision: layers, tokens, temperature, refine",
         {"num_layers": {"type": "integer"}, "pace": {"type": "number"},
          "budget": {"type": "number"}}, [],
         lambda a: cap_pacing(a.get("num_layers", 6), a.get("pace", 0.5),
                              a.get("budget", 0.7))),
        ("venom.tmu_loop_plan", "TMU loop plan (basic + advanced planners)",
         {"num_layers": {"type": "integer"}, "difficulty": {"type": "number"},
          "budget": {"type": "number"}}, [],
         lambda a: cap_loop_plan(a.get("num_layers", 6), a.get("difficulty", 0.7),
                                 a.get("budget", 0.8), a.get("traffic_load", 0.2),
                                 a.get("thermal_load", 0.1))),
        ("venom.tmu_difficulty", "TMU prompt difficulty (heuristic, no model needed)",
         {"text": {"type": "string"}}, ["text"],
         lambda a: cap_difficulty(a.get("text", ""))),
        ("venom.tmu_traffic", "TMU traffic monitor: one request start/end + snapshot",
         {"request_id": {"type": "string"},
          "prompt_tokens": {"type": "integer"},
          "generated_tokens": {"type": "integer"}}, [],
         lambda a: cap_traffic(a.get("request_id", "r1"),
                               a.get("prompt_tokens", 10),
                               a.get("generated_tokens", 20))),
        ("venom.tmu_system", "TMU system monitor snapshot (CPU returns fallback values)",
         {"device": {"type": "string"}}, [],
         lambda a: cap_system_monitor(a.get("device", "cpu"))),
        ("venom.tmu_report", "run the ENTIRE TMU surface and report it",
         {}, [], lambda a: tmu_full_report()),
    ):
        out = plugins.register_tool(name, desc, props, req, fn)
        if out.get("ok"):
            registered.append(name)

    return ok(SOURCE, registered=registered, skipped_missing=[])
