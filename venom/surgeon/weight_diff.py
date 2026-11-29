"""Weight diff export/import (#67 of the 100-feature plan).

The trust contract already requires bit-exact restore after surgery. This
module makes the delta PORTABLE: name the tensors that changed, save exactly
those tensors to a file, and load them back onto the same-shaped model.

What it is: a named, per-tensor snapshot of a surgery's effect plus the
checksums needed to verify a restore actually happened.

What it is NOT: a full checkpoint, a safety guarantee, or a transfer between
architectures - names and shapes must match, and they are checked.
"""
from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List


def state_digests(model, names=None) -> Dict[str, Any]:
    """SHA-256 per parameter tensor (float32-normalised), plus a total.

    Digests are over float32 bytes, so a value change always moves the
    digest. DType is normalised to float32 so a dtype-only change does not
    masquerade as a weight edit.
    """
    if model is None:
        return {"ok": False, "error": "model_required"}
    import torch

    per: Dict[str, str] = {}
    for name, p in model.named_parameters():
        if names is not None and name not in names:
            continue
        raw = p.detach().to(torch.float32).cpu().contiguous().numpy().tobytes()
        per[name] = hashlib.sha256(raw).hexdigest()
    if not per:
        return {"ok": False, "error": "no_parameters_matched"}
    total = hashlib.sha256(
        "".join(f"{k}:{per[k]}" for k in sorted(per)).encode()).hexdigest()
    return {"ok": True, "digests": per, "n": len(per), "total": total}


def weight_diff(before: dict, after: dict) -> dict:
    """Compare two `state_digests` outputs. Read-only."""
    if not (before.get("ok") and after.get("ok")):
        return {"ok": False, "error": "two_digest_sets_required"}
    a, b = before["digests"], after["digests"]
    changed = sorted(k for k in a if k in b and a[k] != b[k])
    added = sorted(set(b) - set(a))
    removed = sorted(set(a) - set(b))
    return {
        "ok": True,
        "n_changed": len(changed),
        "changed": changed,
        "added": added,
        "removed": removed,
        "before_total": before.get("total"),
        "after_total": after.get("total"),
        "what_it_is": "which named tensors changed between two snapshots",
        "what_it_is_not": "a judgement of whether the change was good",
    }


def export_weights(model, names: List[str], path: str) -> dict:
    """Save EXACTLY the named tensors to `path` (torch zip format).

    Shapes and dtypes travel with the tensors; a digest of the bundle is
    returned so the file's integrity can be checked on import.
    """
    if model is None:
        return {"ok": False, "error": "model_required"}
    if not names:
        return {"ok": False, "error": "names_required"}
    import torch

    params = dict(model.named_parameters())
    missing = sorted(set(names) - set(params))
    if missing:
        return {"ok": False, "error": "unknown_names", "missing": missing[:50]}
    payload = {n: params[n].detach().cpu() for n in names}
    torch.save(payload, path)
    import hashlib
    with open(path, "rb") as f:
        blob_digest = hashlib.sha256(f.read()).hexdigest()
    return {"ok": True, "path": path, "tensors": sorted(names),
            "n": len(names), "sha256": blob_digest}


def import_weights(model, path: str, dry_run: bool = False) -> dict:
    """Load tensors saved by `export_weights` back onto the model.

    Every tensor is checked for name existence and shape match BEFORE any
    copy. `dry_run=True` performs only the checks and reports what WOULD be
    copied. Returns the bundle digest so a caller can verify it matches the
    export manifest.
    """
    if model is None or not os.path.exists(path):
        return {"ok": False, "error": "model_and_existing_path_required"}
    import torch
    import hashlib

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": "unreadable_bundle", "message": str(exc)}
    if not isinstance(payload, dict) or not payload:
        return {"ok": False, "error": "empty_or_invalid_bundle"}
    params = dict(model.named_parameters())
    problems: List[dict] = []
    for name, tensor in payload.items():
        if name not in params:
            problems.append({"name": name, "problem": "unknown_name"})
        elif tuple(params[name].shape) != tuple(tensor.shape):
            problems.append({"name": name, "problem": "shape_mismatch",
                             "model_shape": list(params[name].shape),
                             "bundle_shape": list(tensor.shape)})
    if problems:
        return {"ok": False, "error": "validation_failed", "problems": problems}
    with open(path, "rb") as f:
        blob_digest = hashlib.sha256(f.read()).hexdigest()
    if not dry_run:
        with torch.no_grad():
            for name, tensor in payload.items():
                params[name].copy_(tensor.to(params[name].device))
    before = state_digests(model, names=list(payload)) if not dry_run else None
    return {
        "ok": True,
        "path": path,
        "restored": sorted(payload) if not dry_run else [],
        "would_restore": sorted(payload) if dry_run else [],
        "sha256": blob_digest,
        "digests_after": before,
        "dry_run": dry_run,
        "what_it_is": "a verified copy of named tensors back onto a matching model",
        "what_it_is_not": "a guarantee the restored weights are GOOD weights",
    }
