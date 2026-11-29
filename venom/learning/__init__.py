"""Real-time learning primitives (v0.9.0, Phase 2C).

Two bounded mechanisms, both honoring VENOM's core rule: never change the
host faster than the drift gate can verify.

  * fastweights - a session-scope Hebbian fast-weight matrix (TTT style).
    Updated per interaction, applied additively, reset or saved at session
    end. Lives outside the model's parameters entirely.
  * lora - a rank-decomposed adapter (B zero-init: merged no-op at start)
    plus `consolidate()`, a sleep-time training pass over remembered
    examples that is ACCEPTED only when a held-out logit drift gate
    passes; otherwise it rolls back to bit-exact zero effect.
"""
from venom.learning.fastweights import FastWeightMemory
from venom.learning.lora import LoRAAdapter, consolidate

__all__ = ["FastWeightMemory", "LoRAAdapter", "consolidate"]
