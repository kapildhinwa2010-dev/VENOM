"""Exact-recall memory with a digest guard. Never guesses (NEVER_LIE principle).

Design rules:
  * exact match only for `recall` - no fuzzy retrieval, no partial credit;
  * every stored value carries a digest so tampering is detectable;
  * bounded LRU so a long session cannot grow without limit;
  * unknown or corrupted -> explicit `abstain`, never a plausible guess.

v0.7.0 additions (all native - the plan's sibling repos HierarchicalMemory,
TemporalMemory, ECC-Memory are template stubs with no usable logic, so the
features are implemented here instead of imported from them):

  * tiers          - hot / warm / cold. A tier changes eviction priority
                     (cold is evicted first, hot last); a hit promotes an
                     entry one tier up. A tier is an eviction hint, NOT a
                     correctness claim.
  * timestamps     - every write records `ts`; a hit reports `age_s`. This
                     is metadata, not decay: nothing expires on its own.
  * namespace      - an optional prefix isolating one store's keys from
                     another's (per-session / per-user isolation).
  * search()       - token-overlap lookup over the keys, with an explicit
                     confidence threshold. This is WORD overlap, not
                     embeddings - it reports scores so the caller judges.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import List, Optional

_PUNCT = re.compile(r"[^\w\s]")
_NS_BAD = re.compile(r"[^\w-]+")

#: Eviction priority: the HIGHER the rank, the SOONER an entry is evicted.
TIERS = ("hot", "warm", "cold")
TIER_RANK = {"hot": 0, "warm": 1, "cold": 2}


def norm(key: str) -> str:
    """Canonical key form: lowercase, collapsed whitespace, punctuation -> space.

    v0.1.1 change: punctuation is stripped here (not only in the reflex layer) so
    that `remember("Paris.")` and `recall("paris")` refer to the same slot.

    v0.1.2 change: punctuation becomes a SPACE, not nothing. Deleting it merged
    distinct keys ("hello,world" -> "helloworld") and silently collapsed
    "don't"/"dont", "U.S.A."/"usa" into one slot, losing a stored fact.
    """
    return " ".join(_PUNCT.sub(" ", key.strip().lower()).split())


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


@dataclass
class Recall:
    status: str  # "hit" | "abstain"
    value: Optional[str] = None
    reason: str = ""
    key: Optional[str] = None
    tier: Optional[str] = None
    age_s: Optional[float] = None

    def as_dict(self):
        return asdict(self)


class MemoryStore:
    """Bounded, LRU, digest-guarded exact memory. No fuzzy match, no guessing."""

    def __init__(self, capacity: int = 1024, session_id: str = "default",
                 persist_path: Optional[str] = None,
                 namespace: str = ""):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.session_id = session_id
        # v0.7.0: namespace isolation. Two stores on the same machine (two
        # users, two agents) can share a persistence file without seeing each
        # other's facts. Empty string = no namespace, the old behaviour.
        # The namespace is sanitised but NOT word-normalised - a hyphen must
        # survive, or "tenant-a" and "tenant a" would be the same tenant.
        self.namespace = _NS_BAD.sub("-", namespace.strip().lower()) if namespace else ""
        self._data: "OrderedDict[str, dict]" = OrderedDict()
        self.evictions = 0
        self.corruptions = 0
        # v0.3.1: optional on-disk persistence. The `persistent` flag in the
        # venom.remember tool schema used to be accepted and then ignored.
        self.persist_path = persist_path
        if persist_path:
            self._load_persisted()

    # ------------------------------------------------------------ keys
    def _k(self, key: str) -> str:
        k = norm(key)
        if self.namespace:
            k = f"{self.namespace}:{k}"
        return k

    # --------------------------------------------------------- writing
    def remember(self, key: str, value: str, tier: str = "hot") -> dict:
        k = self._k(key)
        if not k:
            return {"ok": False, "reason": "empty_key"}
        if tier not in TIER_RANK:
            return {"ok": False, "reason": "bad_tier",
                    "allowed": list(TIERS)}
        if k in self._data:
            self._data.move_to_end(k)
        self._data[k] = {"value": value, "digest": digest(value),
                         "tier": tier, "ts": time.time()}
        self._evict_to_capacity()
        if self.persist_path:
            self._persist()
        return {"ok": True, "key": k, "digest": digest(value), "tier": tier}

    def _evict_to_capacity(self) -> None:
        """Evict coldest-tier-first, LRU within a tier, until under capacity."""
        while len(self._data) > self.capacity:
            victim = max(self._data.items(),
                         key=lambda kv: (TIER_RANK[kv[1]["tier"]],))
            del self._data[victim[0]]
            self.evictions += 1

    def has(self, key: str) -> bool:
        return self._k(key) in self._data

    # --------------------------------------------------------- reading
    def recall(self, query: str) -> Recall:
        k = self._k(query)
        if not k:
            return Recall("abstain", reason="empty_key")
        rec = self._data.get(k)
        if rec is None:
            return Recall("abstain", reason="not_found", key=k)
        if digest(rec["value"]) != rec["digest"]:
            self.corruptions += 1
            return Recall("abstain", reason="digest_mismatch", key=k)
        self._data.move_to_end(k)
        # v0.7.0: a hit promotes the entry one tier up (cold -> warm -> hot).
        # Evidence of use is the only promotion criterion - nothing here
        # re-scores content or guesses importance.
        tier = rec.get("tier", "hot")
        if tier != "hot":
            rec["tier"] = TIERS[max(TIERS.index(tier) - 1, 0)]
            tier = rec["tier"]
        return Recall("hit", value=rec["value"], reason="exact", key=k,
                      tier=tier,
                      age_s=round(time.time() - rec.get("ts", time.time()), 3))

    def search(self, query: str, threshold: float = 0.5,
               limit: int = 5) -> dict:
        """Token-overlap lookup over the keys, gated by a confidence threshold.

        What it is: the overlap coefficient |query ∩ key| / min(|query|,
        |key|) between the query's words and each stored key's words. A key
        wholly contained in the query scores 1.0; a long question containing
        a three-word key is not punished for the question's extra words, the
        way a Jaccard score would punish it.

        What it is NOT: semantic search. No embeddings, no meaning - two keys
        sharing no words score 0.0 even if they mean the same thing. The
        threshold is a confidence gate the caller chooses, and the scores are
        returned with every result so nobody has to trust the cut blindly.
        """
        q = norm(query)
        if not q:
            return {"ok": False, "reason": "empty_query", "results": []}
        if not 0.0 < threshold <= 1.0:
            return {"ok": False, "reason": "bad_threshold", "results": []}
        q_words = set(q.split())
        scored: List[dict] = []
        for k, rec in self._data.items():
            bare = k.split(":", 1)[1] if self.namespace and ":" in k else k
            k_words = set(bare.split())
            if not k_words:
                continue
            score = len(q_words & k_words) / min(len(q_words), len(k_words))
            if score >= threshold:
                scored.append({"key": bare, "value": rec["value"],
                               "score": round(score, 4),
                               "tier": rec.get("tier", "hot")})
        scored.sort(key=lambda r: -r["score"])
        results = scored[:limit]
        return {"ok": True, "query": q, "results": results,
                "n_scanned": len(self._data), "threshold": threshold}

    def delete(self, key: str) -> dict:
        """Remove a fact. The memory is not append-only."""
        k = self._k(key)
        if k not in self._data:
            return {"ok": False, "error": "not_found", "key": k}
        del self._data[k]
        if self.persist_path:
            self._persist()
        return {"ok": True, "key": k, "forgotten": True}

    def _persist(self) -> None:
        """Write the store to disk atomically.

        The persisted digest is the one the value had when it was written. If
        the file is edited by hand, the recall abstains instead of returning
        the tampered value.
        """
        if not self.persist_path:
            return
        blob = {
            "version": 2,
            "session_id": self.session_id,
            "namespace": self.namespace,
            "capacity": self.capacity,
            "memory": [
                {"key": k, "value": v["value"], "digest": v["digest"],
                 "tier": v.get("tier", "hot"), "ts": v.get("ts")}
                for k, v in self._data.items()
            ],
        }
        directory = os.path.dirname(os.path.abspath(self.persist_path)) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(blob, fh, indent=2, default=str)
            os.replace(tmp, self.persist_path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise

    def _load_persisted(self) -> None:
        """Load a persisted store, keeping the persisted digests."""
        if not self.persist_path or not os.path.exists(self.persist_path):
            return
        try:
            with open(self.persist_path, encoding="utf-8") as fh:
                blob = json.load(fh)
        except Exception:  # noqa: BLE001 - a broken file must not kill the host
            self.corruptions += 1
            return
        self.capacity = int(blob.get("capacity", self.capacity))
        file_ns = blob.get("namespace", "") or ""
        prefix = self.namespace + ":" if self.namespace else None
        if self.namespace and file_ns != self.namespace:
            # a shared persistence file: this store only sees its own prefix
            entries = [e for e in blob.get("memory", [])
                       if str(e.get("key", "")).startswith(prefix or "")]
        else:
            entries = blob.get("memory", [])
        for entry in entries:
            # persisted keys already carry the namespace prefix; restore()
            # re-applies it, so strip it here or it would double up
            key = str(entry["key"])
            if prefix and key.startswith(prefix):
                key = key[len(prefix):]
            # restore() keeps the PERSISTED digest so a hand-edited file
            # abstains instead of returning the tampered value
            self.restore(key, entry["value"], entry.get("digest"),
                         tier=entry.get("tier", "hot"),
                         ts=entry.get("ts"))

    def corrupt_for_test(self, key: str, new_value: str) -> None:
        """Deliberately break the digest. Used by the abstain benchmark."""
        k = self._k(key)
        if k not in self._data:
            raise KeyError(f"no such key in store: {key!r}")
        self._data[k]["value"] = new_value

    def restore(self, key: str, value: str, dig: Optional[str] = None,
                tier: str = "hot", ts: Optional[float] = None) -> dict:
        """Re-insert a persisted entry WITH its persisted digest.

        v0.1.2: the digest is deliberately NOT recomputed. `remember()` would
        recompute it from the payload, which means a tampered session file
        would load as a valid hit - destroying the whole point of the digest
        guard at the persistence boundary.
        """
        k = self._k(key)
        if not k:
            return {"ok": False, "reason": "empty_key"}
        self._data[k] = {"value": value, "digest": dig if dig else digest(value),
                         "tier": tier if tier in TIER_RANK else "hot",
                         "ts": ts if ts is not None else time.time()}
        self._data.move_to_end(k)
        return {"ok": True, "key": k}

    def stats(self) -> dict:
        tiers = {"hot": 0, "warm": 0, "cold": 0}
        oldest = None
        now = time.time()
        for rec in self._data.values():
            tiers[rec.get("tier", "hot")] = tiers.get(rec.get("tier", "hot"), 0) + 1
            ts = rec.get("ts")
            if ts is not None:
                age = now - ts
                oldest = age if oldest is None else max(oldest, age)
        return {
            "session": self.session_id,
            "namespace": self.namespace or None,
            "slots": len(self._data),
            "capacity": self.capacity,
            "dead_slots": self.capacity - len(self._data),
            "evictions": self.evictions,
            "corruptions": self.corruptions,
            "tiers": tiers,
            "oldest_age_s": round(oldest, 3) if oldest is not None else None,
        }
