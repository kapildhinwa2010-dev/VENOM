"""Token-level confidence timeline (#40 of the 100-feature plan).

For a given text, run ONE forward pass and report, for every position: the
entropy and top1-top2 margin of the model's prediction, and the token the
model would have chosen. This is the trajectory `venom.uncertainty` shows
for one position, unrolled across the whole input.

What it is: a per-position measurement of the model's next-token
distribution over the given text.

What it is NOT: a claim that low margin at position i means the model is
"confused at word i". Next-token uncertainty is not word importance, and a
high-entropy position can simply be a genuinely open-ended continuation.
"""
from __future__ import annotations

from typing import Any, Dict, List


def confidence_timeline(model, tokenizer, text: str) -> Dict[str, Any]:
    caveat = (
        "Per-position next-token entropy and margin over the given text. "
        "These describe how open the prediction distribution was at each "
        "position; they are NOT word-importance or hallucination scores."
    )
    if not text or not text.strip():
        return {"error": "empty_text", "caveat": caveat}
    try:
        import torch
    except ModuleNotFoundError:
        return {"error": "torch_unavailable", "caveat": caveat}

    try:
        enc = tokenizer(text, return_tensors="pt")
        ids = enc["input_ids"]
    except Exception as exc:  # noqa: BLE001 - a tokenizer failure is a report
        return {"error": "tokenization_failed", "message": str(exc),
                "caveat": caveat}
    if ids.shape[1] < 2:
        return {"error": "need_at_least_2_tokens", "caveat": caveat}

    positions: List[Dict[str, Any]] = []
    with torch.no_grad():
        logits = model(ids).logits[0]  # (seq, vocab)
        for pos in range(ids.shape[1] - 1):
            row = logits[pos]
            probs = torch.softmax(row, dim=-1)
            entropy = float(-(probs * torch.log(probs.clamp_min(1e-12))).sum())
            top2 = torch.topk(probs, 2)
            margin = float(top2.values[0] - top2.values[1])
            nxt = int(ids[0, pos + 1])
            positions.append({
                "position": pos,
                "token": tokenizer.decode([int(ids[0, pos])]),
                "next_token": tokenizer.decode([nxt]),
                "entropy": round(entropy, 4),
                "margin": round(margin, 4),
                "next_token_prob": round(float(probs[nxt]), 4),
            })
    margins = [p["margin"] for p in positions]
    entropies = [p["entropy"] for p in positions]
    return {
        "ok": True,
        "n_positions": len(positions),
        "positions": positions,
        "summary": {
            "min_margin": min(margins), "max_margin": max(margins),
            "mean_entropy": round(sum(entropies) / len(entropies), 4),
        },
        "caveat": caveat,
    }
