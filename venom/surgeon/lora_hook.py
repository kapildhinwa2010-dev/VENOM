"""Post-prune LoRA recovery hook (#63 of the 100-feature plan).

After a prune, the host usually needs a little adaptation to recover. The
plan asks for a LoRA fine-tune HOOK. The honest implementation is a thin,
gated pipeline over the EXISTING `venom.learning.lora.consolidate`: the
same rank cap, the same autograd loop, and the same held-out drift gate -
adapters survive ONLY if the pruned host's old logits barely move.

What it is: prune-recovery consolidation with a guard rail, reported with
its measured numbers.

What it is NOT: a claim that recovery works. A gate pass means "the host's
held-out logits did not move much while fitting the examples" - it is not
a quality metric, and the LoRA docstring's limits apply word for word.
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence


def prune_recovery_hook(model, tokenizer, examples: Sequence[str],
                        heldout_prompts: Optional[Sequence[str]] = None,
                        target_patterns: Sequence[str] = ("c_attn",),
                        rank: int = 4, steps: int = 3,
                        drift_threshold: float = 0.05) -> Dict[str, Any]:
    """Run LoRA consolidation AS the post-prune recovery step.

    Deliberately a pipeline over `consolidate` - no second training loop,
    no second drift gate, one implementation to audit.
    """
    from venom.learning.lora import consolidate

    if model is None or tokenizer is None:
        return {"ok": False, "error": "model_and_tokenizer_required"}
    out = consolidate(model, tokenizer, examples,
                      target_patterns=target_patterns, rank=rank,
                      steps=steps, heldout_prompts=heldout_prompts,
                      drift_threshold=drift_threshold)
    out["context"] = "post-prune-recovery"
    out["what_it_is_not"] = ("a quality metric - a gate pass means held-out "
                             "logits barely moved, not that recovery worked")
    return out
