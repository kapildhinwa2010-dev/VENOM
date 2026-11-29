"""Gradient-free self-read probes (#39, #42, #44, #48, #50, #53, #54).

Every probe in this module is READ-ONLY and needs no gradients: they read
captured taps, re-run forward passes, or compare stored fingerprints. Each
function returns what it actually measured, never a verdict.

What these are: numeric descriptions of the host's internals and of a
session's memory coverage.

What these are NOT: hallucination detectors, knowledge proofs, or health
verdicts. A probe's number describes a measurement; the interpretation is
the caller's.
"""
from __future__ import annotations

from typing import Any, Dict, List


# ------------------------------------------------------------------ helpers
def _stat(vals: List[float]) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    n = len(s)

    def pct(p: float) -> float:
        i = min(n - 1, max(0, int(round(p * (n - 1)))))
        return round(s[i], 6)

    return {
        "n": n,
        "mean": round(sum(s) / n, 6),
        "std": round((sum((v - sum(s) / n) ** 2 for v in s) / n) ** 0.5, 6),
        "min": round(s[0], 6),
        "p50": pct(0.5),
        "p95": pct(0.95),
        "max": round(s[-1], 6),
    }


# ------------------------------------------- #42 activation magnitude monitor
def activation_magnitude_report(taps: Dict[str, Any]) -> Dict[str, Any]:
    """Per-layer L2 norm of the captured residual stream (#42).

    What it is: for each captured tap, the L2 norm of the hidden state at the
    last position, with summary statistics across layers.

    What it is NOT: a claim that large norms are bad or small norms are dead.
    Norms grow with depth in most residual architectures; the baseline shape
    matters, not any single number.
    """
    from venom.sensors.consensus import _layer_order

    if not taps:
        return {"error": "no taps captured - attach the bus first"}
    import torch

    per_layer: List[dict] = []
    for name in _layer_order(taps):
        t = taps[name]
        tensor = t if torch.is_tensor(t) else getattr(t, "hidden", None)
        if tensor is None:
            continue
        vec = tensor.reshape(-1, tensor.shape[-1])[-1].detach().float()
        nrm = float(vec.norm())
        per_layer.append({"layer": name, "l2": round(nrm, 6)})
    if not per_layer:
        return {"error": "no usable taps"}
    norms = [p["l2"] for p in per_layer]
    growth = round(norms[-1] / norms[0], 6) if norms[0] else None
    return {
        "ok": True,
        "per_layer": per_layer,
        "summary": _stat(norms),
        "first_to_last_ratio": growth,
        "what_it_is": "per-layer residual-stream L2 norm at the last position",
        "what_it_is_not": "a health verdict; depth growth is the norm, not a symptom",
    }


# ------------------------------------------- #44 position embedding health
def position_embedding_health(model) -> Dict[str, Any]:
    """Similarity structure of the position embedding table (#44).

    What it is: cosine similarity of each position's embedding against
    position 0 and position 1, for the first `span` positions of the host's
    positional embedding (wpe / position_embeddings / similar).

    What it is NOT: a correctness proof. A table with no smooth decay may
    still work perfectly; the numbers describe geometry, not function.
    """
    if model is None:
        return {"ok": False, "error": "model_required"}
    import torch

    emb = None
    for name in ("transformer.wpe", "wpe"):
        mod = model
        for part in name.split("."):
            mod = getattr(mod, part, None)
            if mod is None:
                break
        if mod is not None:
            emb = mod
            break
    if emb is None:
        try:
            emb = model.get_input_embeddings()  # last resort: absolute sim
        except Exception:
            emb = None
    if emb is None or not hasattr(emb, "weight"):
        return {"ok": False, "error": "no_position_embedding_found"}

    w = emb.weight.detach().float()
    span = min(64, w.shape[0])
    if span < 2:
        return {"ok": False, "error": "position_table_too_small",
                "rows": int(w.shape[0])}
    base = torch.nn.functional.cosine_similarity(
        w[1:span], w[0].unsqueeze(0).expand(span - 1, -1), dim=1)
    sims = [round(float(x), 6) for x in base]
    decay = round(sims[0] - sims[-1], 6) if sims else None
    return {
        "ok": True,
        "rows": int(w.shape[0]),
        "span_measured": span,
        "sim_to_pos0": sims,
        "decay_pos1_to_end": decay,
        "what_it_is": "cosine similarity of positions 1..span against position 0",
        "what_it_is_not": "a correctness verdict; geometry only",
    }


# ------------------------------------------- #48 layer dropout sensitivity
def layer_sensitivity(model, tokenizer, text: str,
                      max_layers: int = 12) -> Dict[str, Any]:
    """Ablate each block to identity, one at a time (#48).

    For block i: run the model once normally, then once with block i replaced
    by an identity function (its input is returned untouched), and measure
    the top-1 token change and the KL divergence between the two final
    distributions. Gradient-free; costs n_forwards = blocks+1.

    What it is: how much the FINAL distribution moves when one block is
    silenced. Also reports the untouched-vs-rerun baseline (should be 0).

    What it is NOT: an importance ranking for pruning - ablation sensitivity
    and prune-safe-ness are different questions.
    """
    if model is None or tokenizer is None:
        return {"ok": False, "error": "model_and_tokenizer_required"}
    blocks = getattr(getattr(model, "transformer", model), "h", None)
    if blocks is None:
        try:
            blocks = model.model.layers
        except AttributeError:
            return {"ok": False, "error": "no_block_list_found",
                    "hint": "supports transformer.h / model.layers layouts"}
    n = min(len(blocks), max_layers)
    try:
        dev = next(model.parameters()).device
    except (AttributeError, StopIteration):
        dev = None

    def last_logits() -> Any:
        ids = tokenizer(text, return_tensors="pt")
        if dev is not None and hasattr(ids, "to"):
            ids = ids.to(dev)
        with torch.no_grad():
            return model(**ids).logits[0, -1].float()

    import torch

    base = last_logits()
    base_top = int(base.argmax())
    rows: List[dict] = []
    for i in range(n):
        blk = blocks[i]
        orig = blk.forward

        def passthrough(hidden_states, *a, **k):
            return hidden_states

        blk.forward = passthrough
        try:
            ablated = last_logits()
        finally:
            blk.forward = orig
        kl = float(torch.nn.functional.kl_div(
            torch.log_softmax(ablated, -1),
            torch.log_softmax(base, -1),
            reduction="sum", log_target=True))
        rows.append({
            "layer": i,
            "top1_changed": int(ablated.argmax()) != base_top,
            "kl_to_base": round(kl, 6),
        })
    changed = sum(1 for r in rows if r["top1_changed"])
    return {
        "ok": True,
        "blocks": len(blocks),
        "ablated": n,
        "rows": rows,
        "top1_changed_count": changed,
        "baseline_top1": tokenizer.decode([base_top]) if hasattr(tokenizer, "decode") else base_top,
        "what_it_is": "final-distribution shift (KL, top-1) when one block is silenced",
        "what_it_is_not": "a prune-safety ranking",
    }


# ------------------------------------------- #50 embedding drift detector
def embedding_drift_fingerprint(model, rows: int = 512) -> Dict[str, Any]:
    """A deterministic fingerprint of the embedding table (#50).

    What it is: row-norm statistics and the mean pairwise cosine of a
    deterministic (strided, seedless) sample of embedding rows. Two
    fingerprints of the SAME unchanged table match exactly.

    What it is NOT: a semantic drift measure - token embeddings can move
    while behaviour stays fixed, and vice versa.
    """
    if model is None:
        return {"ok": False, "error": "model_required"}
    import torch

    emb = model.get_input_embeddings()
    w = emb.weight.detach().float()
    n = w.shape[0]
    idx = torch.linspace(0, n - 1, min(rows, n)).long().unique()
    sample = w[idx]
    norms = sample.norm(dim=1)
    if sample.shape[0] > 1:
        sims = torch.nn.functional.cosine_similarity(
            sample[1:], sample[:-1], dim=1)
        mean_cos = round(float(sims.mean()), 6)
    else:
        mean_cos = None
    return {
        "ok": True,
        "rows_total": int(n),
        "rows_sampled": int(sample.shape[0]),
        "norm": _stat([float(x) for x in norms]),
        "mean_adjacent_cosine": mean_cos,
        "fingerprint": round(float(sample.sum()), 6),
        "what_it_is": "a deterministic geometric fingerprint of the embedding table",
        "what_it_is_not": "a semantic drift measure",
    }


def embedding_drift(fp_a: dict, fp_b: dict) -> dict:
    """Compare two `embedding_drift_fingerprint` outputs (#50).

    Returns the absolute fingerprint delta and norm-stat deltas. A delta of
    0.0 means bit-identical sampling; it does NOT mean nothing changed
    outside the sampled rows.
    """
    if not (fp_a.get("ok") and fp_b.get("ok")):
        return {"ok": False, "error": "both_fingerprints_required"}
    a, b = fp_a["norm"], fp_b["norm"]
    return {
        "ok": True,
        "fingerprint_delta": round(abs(fp_a["fingerprint"] - fp_b["fingerprint"]), 6),
        "mean_norm_delta": round(abs(a.get("mean", 0) - b.get("mean", 0)), 6),
        "mean_cosine_delta": round(abs((fp_a.get("mean_adjacent_cosine") or 0)
                                       - (fp_b.get("mean_adjacent_cosine") or 0)), 6),
        "identical": fp_a["fingerprint"] == fp_b["fingerprint"],
        "what_it_is_not": "a claim that zero delta means zero semantic change",
    }


# ------------------------------------------- #54 model fatigue indicator
def fatigue_report(model, tokenizer, prompt: str, repeats: int = 5,
                   do_sample: bool = False, max_new_tokens: int = 8) -> dict:
    """Instability across repeated identical calls (#54).

    What it is: the same prompt is run `repeats` times; the report measures
    how often the first generated token and the full 8-token continuation
    differ across runs.

    What it is NOT: a claim that identical outputs mean a healthy model.
    Greedy decoding is DETERMINISTIC - identical runs are expected, and the
    report says so. Variance only appears with `do_sample=True`.
    """
    if model is None or tokenizer is None:
        return {"ok": False, "error": "model_and_tokenizer_required"}
    if repeats < 2:
        return {"ok": False, "error": "repeats_must_be_ge_2"}
    import torch

    try:
        dev = next(model.parameters()).device
    except (AttributeError, StopIteration):
        dev = None
    ids = tokenizer(prompt, return_tensors="pt")
    if dev is not None and hasattr(ids, "to"):
        ids = ids.to(dev)
    firsts, texts = [], []
    for _ in range(repeats):
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens,
                                 do_sample=do_sample, pad_token_id=tokenizer.eos_token_id)
        seq = out[0][ids["input_ids"].shape[1]:]
        firsts.append(int(seq[0]))
        texts.append(tokenizer.decode(seq))
    distinct_first = len(set(firsts))
    distinct_texts = len(set(texts))
    # 1 distinct output across N runs is ZERO instability, not 1/N
    instability = 0.0 if distinct_texts <= 1 else \
        (distinct_texts - 1) / (repeats - 1)
    return {
        "ok": True,
        "repeats": repeats,
        "sampling": do_sample,
        "distinct_first_tokens": distinct_first,
        "distinct_continuations": distinct_texts,
        "instability": round(instability, 6),
        "deterministic_note": ("greedy decoding is deterministic; identical "
                               "runs are expected" if not do_sample else None),
        "what_it_is": "output instability across repeated identical calls",
        "what_it_is_not": "a health score; greedy runs SHOULD be identical",
    }


# ------------------------------------------- #53 knowledge boundary detection
def boundary_report(store, questions: List[str],
                    threshold: float = 0.5) -> Dict[str, Any]:
    """Where the memory bank's coverage ENDS (#53).

    For each question, `store.search` is queried; a question is COVERED if
    its best score reaches `threshold`, BARELY covered if 0.3 <= score <
    threshold, and UNCOVERED below that.

    What it is: the boundary of what the memory bank can back. Uncovered
    questions are where the host is on its own.

    What it is NOT: a map of the MODEL's knowledge. A model may know what
    the store lacks, and a covered question may still be answered wrongly.
    """
    if store is None:
        return {"ok": False, "error": "store_required"}
    if not questions:
        return {"ok": False, "error": "questions_required"}
    rows, covered, bare, uncovered = [], 0, 0, 0
    for q in questions:
        # threshold must be > 0 in store.search; 1e-6 admits every score
        # above zero, which is what an UNgated coverage map needs
        out = store.search(q, threshold=1e-06, limit=1)
        hits = out.get("results") or out.get("hits") or []
        best = float(hits[0].get("score", 0.0)) if hits else 0.0
        if best >= threshold:
            state, covered = "covered", covered + 1
        elif best >= 0.3:
            state, bare = "barely", bare + 1
        else:
            state, uncovered = "uncovered", uncovered + 1
        rows.append({"question": q, "best_score": round(best, 6),
                     "state": state,
                     "best_key": hits[0].get("key") if hits else None})
    return {
        "ok": True,
        "questions": len(questions),
        "covered": covered,
        "barely": bare,
        "uncovered": uncovered,
        "coverage": round(covered / len(questions), 6),
        "boundary": [r for r in rows if r["state"] == "uncovered"][:50],
        "rows": rows,
        "threshold": threshold,
        "what_it_is": "the memory bank's coverage boundary over a question set",
        "what_it_is_not": "a map of the host model's internal knowledge",
    }
