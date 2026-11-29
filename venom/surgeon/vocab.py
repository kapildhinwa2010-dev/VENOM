"""Vocabulary pruning: plan + zero-execution (#58 of the 100-feature plan).

Two honest layers:

  * `vocab_usage_report` - which token ids NEVER appear in a calibration
    text. Report only.
  * `zero_unused_rows(..., execute=True)` - the executable form: set the
    unused rows of the INPUT EMBEDDING (and the output head, if untied) to
    zero. Shapes are KEPT, so token ids never shift - a row removal would
    renumber every later token id and silently corrupt the tokenizer.

What it is: a measured usage census and an optional, restorable zeroing of
rows that the calibration text provably never hits.

What it is NOT: a size reduction (shapes are unchanged - this removes
CONTRIBUTIONS, not parameters), and not a proof the zeroed tokens are
useless forever - a different domain will hit them, and `execute=False`
stays the safe default.
"""
from __future__ import annotations

from typing import Any, Dict, List


def _used_ids(tokenizer, calibration_text: str) -> set:
    ids = tokenizer(calibration_text, return_tensors=None)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    elif hasattr(ids, "input_ids"):
        ids = ids.input_ids
    if hasattr(ids, "tolist"):
        ids = ids.tolist()

    def _flatten(node) -> List[int]:
        out: List[int] = []
        if isinstance(node, (list, tuple)):
            for item in node:
                out.extend(_flatten(item))
        else:
            out.append(int(node))
        return out

    return set(_flatten(ids))


def vocab_usage_report(model, tokenizer, calibration_text: str) -> Dict[str, Any]:
    """Census of token ids never seen in the calibration text."""
    if model is None or tokenizer is None:
        return {"ok": False, "error": "model_and_tokenizer_required"}
    if not str(calibration_text).strip():
        return {"ok": False, "error": "calibration_text_required"}
    emb = model.get_input_embeddings()
    vocab = int(emb.weight.shape[0])
    used = _used_ids(tokenizer, calibration_text)
    unused = sorted(set(range(vocab)) - used)
    return {
        "ok": True,
        "vocab": vocab,
        "used": len(used & set(range(vocab))),
        "unused": len(unused),
        "unused_pct": round(len(unused) / vocab * 100, 4) if vocab else 0.0,
        "unused_ids_sample": unused[:50],
        "what_it_is": "ids absent from THIS calibration text, not ids absent from language",
        "what_it_is_not": "a prune-safe guarantee - another domain will use them",
    }


def zero_unused_rows(model, tokenizer, calibration_text: str,
                     execute: bool = False) -> Dict[str, Any]:
    """Zero the unused embedding rows (execute=False: dry run only).

    The input-embedding rows are zeroed; if the LM head is a SEPARATE tensor
    (untied), its rows are zeroed too - a tied head shares the embedding
    weight and is handled by that single write. Bit-exact restore stays the
    caller's job (venom.snapshot / weight_diff digests cover it).
    """
    plan = vocab_usage_report(model, tokenizer, calibration_text)
    if not plan.get("ok"):
        return plan
    import torch

    emb = model.get_input_embeddings()
    unused = plan["unused_ids_sample"] if execute else []
    if execute:
        unused = sorted(set(range(plan["vocab"]))
                        - _used_ids(tokenizer, calibration_text))
    untied_head = None
    head = getattr(model, "lm_head", getattr(model, "get_output_embeddings",
                                             lambda: None)())
    if head is not None and head.weight is not emb.weight \
            and hasattr(head, "weight"):
        untied_head = head
    touched = ["input_embeddings.weight"]
    if untied_head is not None:
        touched.append("output_head.weight")
    if not execute:
        return {**plan, "execute": False,
                "would_zero_rows": plan["unused"],
                "touched_tensors": touched,
                "note": "dry run - pass execute=True to zero the rows"}
    with torch.no_grad():
        emb.weight[unused] = 0.0
        if untied_head is not None:
            untied_head.weight[unused] = 0.0
    return {**plan, "execute": True,
            "zeroed_rows": len(unused),
            "touched_tensors": touched,
            "what_it_is_not": "a size reduction - shapes are unchanged",
            "note": "token ids did not move; embeddings of unused ids are "
                    "now exactly zero"}
