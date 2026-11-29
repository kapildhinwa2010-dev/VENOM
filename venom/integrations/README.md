# Sibling integrations

The master plan's TABLE 2 named 20 sibling repositories as the sources for
the consolidation; v0.6.2 added two more from the account (RULE-FORAGER for
rule mining over factual triples, LLM-EQUATION for BIC-selected, extrapolation-gated
curve distillation). This package **calls those repos** instead of
re-implementing them. Every adapter has the same shape:

```python
<name>_available() -> bool
<name>_run(...) -> {"ok": bool, "source": "<REPO>", ...}
```

`ok: False` means the sibling is missing or failed — never an exception.
VENOM installs and runs with **none** of the siblings present; the built-in
implementations under `venom/sensors/` and `venom/memory/` are the fallback.

## The repos and what they provide

| Sibling repo | Integration key | Provides | VENOM uses it for |
|---|---|---|---|
| NEVER_LIE | `never_lie` | digest-guarded memory + fuzz | `venom/memory/` |
| FactBase | `factbase` | fact triples | `venom/memory/` |
| KNOW-VAULT | `know_vault` | key/activation store | `venom/memory/` |
| fluidtech | `fluidlayer` | combined layer, deployment | `venom/memory/`, `venom/shell/`, **tier 1**: `venom/integrations/tier1.py` (exact register), **full surface**: `venom/integrations/fluidtech_full.py` (20 capabilities) |
| INNER-VOTE- | `inner_vote` | layer-wise consensus | `venom.check_myself` |
| LOGIT-STREAM | `logit_stream` | logit tracing | `venom.why` |
| STATE-MIRROR | `state_mirror` | state comparison | `venom.check_myself` |
| VARIEANCE-LIES | `variance_lies` | variance / rank analysis | `venom/report/` |
| LAYER-CENSUS- | `layer_census` | effective rank, layer stats | `venom/sensors/audit.py` |
| DEAD-CELL | `dead_cell` | dead rows/columns/neurons | `venom.audit` |
| TWIN-TOWER | `twin_tower` | weight redundancy | `venom/sensors/audit.py` |
| SKIP-RUN- | `skip_run` | layer skipping analysis | `venom/surgeon/` |
| POWERLAW-PROBE | `powerlaw_probe` | scaling probes | `venom/surgeon/` |
| BUS-TRACE | `bus_trace` | hook bus analysis | `venom/core/bus.py` |
| TRACE-PATH | `trace_path` | activation patching | `venom.where` |
| GEOMETRY-SCAN | `geometry_scan` | representation geometry | `venom/sensors/attribution.py` |
| Draft_ponit_harness | `drift_point` | verification harness | `venom.verify` |
| NOISE-STORM | `noise_storm` | robustness under noise | `venom/verify/drift.py` |
| TMU | `tmu` | internal clock | `venom.time_now`, **tier 1**: `venom/integrations/tier1.py` (internal clock), **full surface**: `venom/integrations/tmu_full.py` (17 capabilities) |
| ComplexityRouter | `complexityrouter` | routing by complexity | `venom/reflex/` |

## Tier 1: the two fully-wired backends

fluidtech and TMU are wired one level deeper than the rest: their exact,
verifiable cores are available as first-class backends in
`venom/integrations/tier1.py` — `FluidTier1` (the FrozenRegister: exact,
append-only, fail-loud) and `TmuClockTier1` (elapsed/step time, budget
pressure), plus MCP plugin tools (`venom.fluid_remember`, `venom.fluid_recall`,
`venom.fluid_stats`, `venom.clock_tick`, `venom.clock_state`) registered via
`register_tier1_tools(plugins)`.

## The full surfaces (v0.12.0): EVERY module of both repos

Since v0.12.0 the whole remaining surface of both siblings is wired as a
capability registry — the layering is now:

1. **tier 1** (`tier1.py`) — the exact, verifiable cores (`FrozenRegister`,
   `AdvancedInternalClock`) as drop-in backends with fail-loud semantics;
2. **full surface** (`fluidtech_full.py`, `tmu_full.py`) — EVERY other
   module of both repos, one capability each, calling the sibling's own
   code, probed and reported as measured.

| Module | Registry |
|---|---|
| fluidtech: sheaf, diffusion, topology, quantization, multi_gpu (sharded KV), kv_cache (superfluid), base_kv_layer, graft × 4 branches, SheafMemoryAdapter, logit_override/budget_split, optim (Adam), autodiff, losses, bpe/data tokenizers, blocks, model, acceleration | `fluidtech_full.CAPABILITIES` — 20 capabilities, all measured OK |
| TMU: time_features, core, fusion, heads, pacing, traffic (basic + advanced), system, looping (both planners), difficulty, anchor scheduler, layer importance, confidence, PerLayerTimer, data, cuda_cycle_timer, plugin, transplant, looped-forward | `tmu_full.CAPABILITIES` — 17 capabilities, all measured OK |

Reports: `fluidtech_full_report()` / `tmu_full_report()` — run every
capability, return `{"ok": True, "ok_count": N, "total": M, "capabilities":
{...}}`. A capability the sibling's own code cannot run here reports
`ok: False` with the real error (e.g. `cuda_required` for the CUDA cycle
timer on CPU) — measured, never faked. 14 MCP plugin tools
(`venom.fluid_sheaf` … `venom.fluid_report`, `venom.tmu_time_features` …
`venom.tmu_report`) register via `register_full_tools(plugins)` in each
module. Tests: `tests/test_full_integrations.py`. Artifact:
`e10_full_integrations.json` (rebuild with
`python experiments/e10_full_integrations.py`).

Known sibling-code notes, reported as measured: the numpy graft's forward
returns lazy autodiff tensors (the superfluid wrapper unwraps `.data`); the
bulletproof/refactored graft forward passes are probed and their outcome
reported; `TimeManagementUnit` is the identity at init (the report measures
and states this). Missing siblings degrade to `{"ok": False, ...}`; nothing
here is required to run VENOM.

## Install

```bash
pip install -e ".[integrations]"          # from PyPI-style git URLs
# or, from a checkout of the siblings:
export VENOM_SIBLINGS_DIR=/path/to/siblings
```

`VENOM_SIBLINGS_DIR` points at a directory holding the sibling checkouts; the
loader falls back to it when a package is not pip-installed.

## What these integrations do NOT prove

- **NEVER_LIE's digest guard is corruption detection, not security.** The
  sibling says so itself: use an HMAC for adversarial settings.
- **TRACE-PATH's activation patching localises a *fact*, not a *decision*.**
  The logit-lens `why`/`where` in VENOM are readouts, not causal proofs.
- **DEAD-CELL's "dead" neurons are dead only for the prompts that were
  run.** A unit that never fired on 10 prompts has not been shown to be
  prunable — see `experiments/e4_gated_prune.py`, where the gate correctly
  refuses.
- **No integration inherits a performance claim.** They are analysis tools.
