"""Reasoning helpers (v0.9.0, Phase 2C).

Three primitives, all native implementations:

  * think  - uncertainty-triggered scratchpad/CoT prompt rewrite
  * vote   - best-of-N sampling with memory-verified selection
  * loops  - TMU-inspired loop-count policy (pure python) and the
    torch-side LayerLoopRefiner with zero-init gates (`refine`)

Design sources (read, credited, re-implemented natively - not imported):
  * TMU (github: kapildhinwa2010-dev/TMU) `src/tmu/looping.py` - the DLR-IA
    per-layer loop pattern: zero-init tanh gates mean the refinement is a
    bit-exact no-op until the gates are trained away from zero.
  * ComplexityRouter `complexityrouter.py` - the complexity score
    (norm x entropy mix) used to decide HOW MANY loops a layer earns.
"""
