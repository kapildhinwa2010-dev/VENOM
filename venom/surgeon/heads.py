"""Attention-head surgery (#57 of the 100-feature plan) - GPT2-style blocks.

The existing surgeon prunes FFN units. This module extends the same idea to
ATTENTION HEADS: enumerate the heads of a layer, report their structural
profile, and zero selected heads (a shape-preserving, reversible edit).

Assumptions, stated honestly:

  * this targets GPT2-style blocks: `attn.c_attn` projecting n_embd ->
    3*n_embd (q|k|v concatenated) followed by `attn.c_proj`. Head h of a
    layer owns output columns [h*d, (h+1)*d) in each of the q, k and v
    segments, where d = n_embd // n_head;
  * `head_layout` reports WEIGHT norms, which are structural, not usage. A
    head with large weights can still be near-useless on real traffic and
    vice versa; nothing here measures behaviour;
  * `zero_heads` CHANGES WEIGHTS. It returns an explicit backup dict; the
    caller holds it and passes it to `restore_heads`. Nothing is written to
    disk, nothing is journaled behind the caller's back.

What this does NOT do: it does not run the full drift gate that FFN surgery
runs. The gate lives in `venom.surgeon.kill` / `pipeline`; a head-zero is a
raw write, and the caller is expected to verify drift on a held-out set
exactly as the FFN path does before accepting the result.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch


def _block(model, layer: int):
    blocks = getattr(getattr(model, "transformer", model), "h", None)
    if blocks is None:
        return None, "no_transformer_blocks"
    if not 0 <= int(layer) < len(blocks):
        return None, "layer_out_of_range"
    return blocks[int(layer)], None


def head_layout(model, layer: int = 0) -> dict:
    """Structural profile of every head in one layer. Read-only."""
    block, err = _block(model, layer)
    if err:
        return {"ok": False, "error": err, "layer": int(layer)}
    attn = getattr(block, "attn", None)
    c_attn = getattr(attn, "c_attn", None)
    if c_attn is None:
        return {"ok": False, "error": "no_gpt2_style_c_attn", "layer": int(layer)}
    cfg = model.config
    n_head = int(cfg.n_head)
    n_embd = int(cfg.n_embd)
    if n_embd % n_head:
        return {"ok": False, "error": "n_embd_not_divisible", "layer": int(layer)}
    d = n_embd // n_head
    with torch.no_grad():
        w = c_attn.weight  # (3*n_embd, n_embd) for GPT2 Conv1D
        heads = []
        for h in range(n_head):
            lo, hi = h * d, (h + 1) * d
            heads.append({
                "head": h,
                "q_norm": round(float(w[lo:hi].norm()), 4),
                "k_norm": round(float(w[n_embd + lo:n_embd + hi].norm()), 4),
                "v_norm": round(float(w[2 * n_embd + lo:2 * n_embd + hi].norm()), 4),
            })
    return {"ok": True, "layer": int(layer), "n_head": n_head,
            "head_dim": d, "heads": heads,
            "note": ("weight norms are STRUCTURAL, not usage - they say what "
                     "the head could do, not what it does on real traffic")}


def zero_heads(model, layer: int, heads, write=None) -> dict:
    """Zero the q/k/v projections (and the c_proj input columns) of heads.

    Shape-preserving and reversible via the returned backup. If a
    `WriteAccess` journal is wired, the mutation is journaled through it.
    """
    block, err = _block(model, layer)
    if err:
        return {"ok": False, "error": err, "layer": int(layer)}
    attn = getattr(block, "attn", None)
    c_attn = getattr(attn, "c_attn", None)
    c_proj = getattr(attn, "c_proj", None)
    if c_attn is None or c_proj is None:
        return {"ok": False, "error": "no_gpt2_style_attention", "layer": int(layer)}
    cfg = model.config
    n_head, n_embd = int(cfg.n_head), int(cfg.n_embd)
    d = n_embd // n_head
    wanted = sorted({int(h) for h in heads})
    bad = [h for h in wanted if not 0 <= h < n_head]
    if bad:
        return {"ok": False, "error": "head_out_of_range", "heads": bad,
                "n_head": n_head}
    backup: Dict[str, Any] = {}
    with torch.no_grad():
        for h in wanted:
            lo, hi = h * d, (h + 1) * d
            for seg, off in (("q", 0), ("k", n_embd), ("v", 2 * n_embd)):
                rows = slice(off + lo, off + hi)
                backup[f"weight.{seg}.{h}"] = c_attn.weight[rows].detach().clone()
                c_attn.weight[rows] = 0.0
                if c_attn.bias is not None:
                    backup[f"bias.{seg}.{h}"] = c_attn.bias[rows].detach().clone()
                    c_attn.bias[rows] = 0.0
            backup[f"cproj.{h}"] = c_proj.weight[:, lo:hi].detach().clone()
            c_proj.weight[:, lo:hi] = 0.0
    if write is not None:
        try:
            write.journal()
        except Exception:  # noqa: BLE001 - journaling must not break the write
            pass
    return {"ok": True, "layer": int(layer), "zeroed": wanted,
            "head_dim": d, "backup": backup,
            "note": ("weights changed. Verify drift on a held-out set before "
                     "accepting; restore with restore_heads().")}


def restore_heads(model, layer: int, backup: Optional[dict]) -> dict:
    """Undo a zero_heads edit from its backup dict."""
    if not backup:
        return {"ok": False, "error": "no_backup"}
    block, err = _block(model, layer)
    if err:
        return {"ok": False, "error": err, "layer": int(layer)}
    attn = getattr(block, "attn", None)
    c_attn, c_proj = getattr(attn, "c_attn", None), getattr(attn, "c_proj", None)
    if c_attn is None or c_proj is None:
        return {"ok": False, "error": "no_gpt2_style_attention", "layer": int(layer)}
    cfg = model.config
    n_head, n_embd = int(cfg.n_head), int(cfg.n_embd)
    d = n_embd // n_head
    restored = []
    with torch.no_grad():
        for key, tensor in backup.items():
            parts = key.split(".")
            if parts[0] in ("weight", "bias"):
                seg, h = parts[1], int(parts[2])
                off = {"q": 0, "k": n_embd, "v": 2 * n_embd}[seg]
                rows = slice(off + h * d, off + (h + 1) * d)
                target = c_attn.weight if parts[0] == "weight" else c_attn.bias
                target[rows] = tensor
            elif parts[0] == "cproj":
                h = int(parts[1])
                c_proj.weight[:, h * d:(h + 1) * d] = tensor
            restored.append(key)
    return {"ok": True, "layer": int(layer), "restored": restored}
