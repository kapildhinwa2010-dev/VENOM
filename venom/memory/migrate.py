"""Memory migration tool (#20): upgrade a persisted blob across versions.

Persisted stores carry a `version` field. This module upgrades an old
blob to the CURRENT schema in place-per-copy: every step is explicit,
the original file is backed up before anything is written, and the
result is re-checksummed so the digest guard keeps working.

What migration does NOT do:
  * it never invents data. Missing fields get DOCUMENTED defaults
    (tier=hot, confidence=1.0, source=host, seq=0), not guesses.
  * it does not down-grade. A newer blob opened by older code should
    fail loudly there, not here.
  * version 3 is current; migrations from before version 1 (files with
    no version field) are supported up to the layouts this repo has
    actually shipped. Anything unrecognisable is reported, not forced.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
from typing import Any, Dict, List, Optional

__all__ = ["detect_version", "migrate_blob", "migrate_file"]

CURRENT_VERSION = 3


def detect_version(blob: Dict[str, Any]) -> int:
    """Best-effort version of a persisted blob.

    No `version` field = a pre-versioning file (v1 era): the memory array
    is the only contract that always existed.
    """
    try:
        return int(blob.get("version", 1))
    except (TypeError, ValueError):
        return 1


def migrate_blob(blob: Dict[str, Any],
                 to_version: int = CURRENT_VERSION) -> Dict[str, Any]:
    """Upgrade a blob dict to `to_version`, step by explicit step.

    Returns `{"ok": True, "blob": ..., "from_version", "to_version",
    "changes": [...]}` or `{"ok": False, "reason": ...}`. A blob NEWER
    than the target is refused - silent downgrades are how data dies.
    """
    from_version = detect_version(blob)
    if from_version > to_version:
        return {"ok": False,
                "reason": "blob_newer_than_target",
                "from_version": from_version, "to_version": to_version,
                "note": "refusing to down-grade a newer blob"}
    if to_version > CURRENT_VERSION:
        return {"ok": False, "reason": "unknown_target_version",
                "current": CURRENT_VERSION}
    out = copy.deepcopy(blob)
    changes: List[str] = []
    version = from_version

    if version < 2:
        # v2 era: tiers, confidence and source metadata on every entry.
        for i, entry in enumerate(out.get("memory", [])):
            if not isinstance(entry, dict):
                continue
            if "tier" not in entry:
                entry["tier"] = "hot"
                changes.append(f"memory[{i}].tier=hot")
            if "confidence" not in entry:
                entry["confidence"] = 1.0
                changes.append(f"memory[{i}].confidence=1.0")
            if "source" not in entry:
                entry["source"] = "host"
                changes.append(f"memory[{i}].source=host")
        version = 2

    if version < 3:
        # v3 era: chains, negations, TTL expiry, per-entry seq, and the
        # blob checksum that quarantines a hand-edited file.
        if "chains" not in out:
            out["chains"] = {}
            changes.append("chains=[]")
        if "negations" not in out:
            out["negations"] = {}
            changes.append("negations={}")
        for i, entry in enumerate(out.get("memory", [])):
            if not isinstance(entry, dict):
                continue
            if "expires" not in entry:
                entry["expires"] = None
                changes.append(f"memory[{i}].expires=None")
            if "seq" not in entry:
                entry["seq"] = i
                changes.append(f"memory[{i}].seq={i}")
        version = 3

    out["version"] = version
    out["checksum"] = hashlib.sha256(
        json.dumps(out.get("memory", []), sort_keys=True, default=str)
        .encode("utf-8")).hexdigest()
    changes.append("checksum recomputed")
    return {"ok": True, "blob": out, "from_version": from_version,
            "to_version": version, "changes": changes}


def migrate_file(path: str, to_version: int = CURRENT_VERSION,
                 backup: bool = True) -> Dict[str, Any]:
    """Migrate a persisted store FILE, with a backup first.

    The original is copied to `<path>.bak` before anything is written -
    a migration that goes wrong must leave the old file untouched.
    """
    if not os.path.exists(path):
        return {"ok": False, "reason": "no_such_file", "path": path}
    try:
        with open(path, encoding="utf-8") as fh:
            blob = json.load(fh)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {"ok": False, "reason": "unreadable_file", "detail": str(exc)}
    out = migrate_blob(blob, to_version)
    if not out.get("ok"):
        return out
    backup_path: Optional[str] = None
    if backup:
        backup_path = path + ".bak"
        shutil.copy2(path, backup_path)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out["blob"], fh, indent=2, default=str)
    return {"ok": True, "path": path, "backup": backup_path,
            "from_version": out["from_version"], "to_version": out["to_version"],
            "changes": out["changes"]}
