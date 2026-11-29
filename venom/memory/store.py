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

v0.7.1 additions (all native, same honesty contract):

  * chains         - caller-declared links between stored facts (key -> next
                     key) with multi-hop retrieval. The store refuses to
                     link facts it does not hold; it never infers a link.
  * recall_content - content-addressable recall: find a fact by its exact
                     value (sha256 digest match), key optional. Paraphrases
                     miss - a hit is certain, a miss proves nothing.
  * confidence     - every fact carries a caller-supplied confidence in
                     [0, 1] and a source label. Metadata, not scoring: the
                     store never re-weights facts on its own.
  * policies       - eviction policy plugins: tier (default), lru, fifo,
                     lfu, ttl, plus caller-registered policies. TTL entries
                     also expire at recall time (abstain, then removed).
  * persistence    - the persisted blob carries a sha256 checksum over its
                     memory array. A mismatch quarantines the file (nothing
                     is loaded) instead of trusting half of it. This is
                     DETECTION, not error correction - no ECC code is
                     implemented, and claiming otherwise would be a lie.

v0.8.0 additions (all native, same honesty contract):

  * audit trail    - an in-memory, append-only log of every write operation
                     (remember / delete / link / restore). Session-scope only:
                     it is NOT persisted, so "who wrote what" is answered for
                     this process, not for the file's history.
  * export/import  - bulk JSON export and validated JSONL-record import with
                     an explicit on-conflict policy. Semantic dedup is NOT
                     performed - equality is by value digest.
  * deduplicate    - merges entries whose VALUES are exactly equal (same
                     digest); the first-inserted survives and the losers'
                     keys are returned. It cannot and does not claim the
                     merged keys were synonyms.
  * validate()     - a structural integrity report: entry shape, digests,
                     tier and confidence ranges, chain endpoints.
  * gc()           - removes only OBJECTIVE garbage: expired entries and
                     chain links whose endpoints no longer exist. Nothing
                     is judged important or unimportant.
  * negations      - mistake-driven reflex: `negate(key, wrong_value)`
                     records a value the host got WRONG (caller-asserted -
                     usually a user correction or a venom.verify failure).
                     A recall of that key reports the negations so the
                     injector can warn BEFORE the mistake repeats. A
                     negation is a claim the caller makes; the store never
                     decides on its own what was a mistake.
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
from typing import Callable, Dict, List, Optional

_PUNCT = re.compile(r"[^\w\s]")
_NS_BAD = re.compile(r"[^\w-]+")

#: Eviction priority: the HIGHER the rank, the SOONER an entry is evicted.
TIERS = ("hot", "warm", "cold")
TIER_RANK = {"hot": 0, "warm": 1, "cold": 2}

#: Caller-registered eviction policies (see register_eviction_policy). A
#: policy function receives the live OrderedDict (LRU order: least-recently
#: used first) and returns the key to evict, or None to fall back to LRU.
POLICIES: Dict[str, Callable] = {}
_BUILTIN_POLICIES = ("tier", "lru", "fifo", "lfu", "ttl")


def register_eviction_policy(name: str, fn: Callable) -> dict:
    """Register a custom eviction policy available to every store.

    Signature: `fn(data: OrderedDict) -> str | None`. The function must not
    mutate the mapping it inspects - the store does the deleting. A policy
    that raises is treated as having no preference and the store falls back
    to LRU: eviction is a maintenance path that must never take the host
    down.
    """
    name = str(name).strip().lower()
    if not name or not callable(fn):
        return {"ok": False, "error": "bad_policy"}
    if name in _BUILTIN_POLICIES:
        return {"ok": False, "error": "reserved_name", "name": name}
    POLICIES[name] = fn
    return {"ok": True, "name": name}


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
    confidence: Optional[float] = None
    source: Optional[str] = None
    negatives: Optional[List[dict]] = None

    def as_dict(self):
        return asdict(self)


class MemoryStore:
    """Bounded, LRU, digest-guarded exact memory. No fuzzy match, no guessing."""

    def __init__(self, capacity: int = 1024, session_id: str = "default",
                 persist_path: Optional[str] = None,
                 namespace: str = "",
                 policy: str = "tier"):
        if capacity < 1:
            raise ValueError("capacity must be >= 1")
        self.capacity = capacity
        self.session_id = session_id
        # v0.7.1: eviction policy. Unknown names fail at construction - a
        # typo in a policy name that silently meant "tier" would be a lie.
        self.policy = str(policy).strip().lower()
        if self.policy not in _BUILTIN_POLICIES and self.policy not in POLICIES:
            raise ValueError(
                f"unknown eviction policy: {policy!r}; built-ins: "
                f"{', '.join(_BUILTIN_POLICIES)}; registered: {sorted(POLICIES)}")
        # v0.7.0: namespace isolation. Two stores on the same machine (two
        # users, two agents) can share a persistence file without seeing each
        # other's facts. Empty string = no namespace, the old behaviour.
        # The namespace is sanitised but NOT word-normalised - a hyphen must
        # survive, or "tenant-a" and "tenant a" would be the same tenant.
        self.namespace = _NS_BAD.sub("-", namespace.strip().lower()) if namespace else ""
        self._data: "OrderedDict[str, dict]" = OrderedDict()
        self._chains: "OrderedDict[str, str]" = OrderedDict()
        # v0.10.0: named peer stores for explicit cross-session recall (#12)
        self._peers: "OrderedDict[str, MemoryStore]" = OrderedDict()
        self._seq = 0
        self.evictions = 0
        self.expired = 0
        self.quarantined = False
        self.corruptions = 0
        # v0.8.0: append-only audit trail (session scope - NOT persisted).
        self.audit: List[dict] = []
        # v0.9.0: negated values per key (mistake-driven reflex). Persisted
        # with the store: a mistake that is forgotten is a mistake repeated.
        self._negations: "OrderedDict[str, List[dict]]" = OrderedDict()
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
    def remember(self, key: str, value: str, tier: str = "hot",
                 confidence: float = 1.0, source: str = "host",
                 ttl_s: Optional[float] = None) -> dict:
        k = self._k(key)
        if not k:
            return {"ok": False, "reason": "empty_key"}
        if tier not in TIER_RANK:
            return {"ok": False, "reason": "bad_tier",
                    "allowed": list(TIERS)}
        # v0.7.1: caller-supplied confidence and source, stored verbatim.
        try:
            conf = float(confidence)
        except (TypeError, ValueError):
            return {"ok": False, "reason": "bad_confidence"}
        if not 0.0 <= conf <= 1.0:
            return {"ok": False, "reason": "bad_confidence"}
        expires = None
        if ttl_s is not None:
            try:
                ttl = float(ttl_s)
            except (TypeError, ValueError):
                return {"ok": False, "reason": "bad_ttl"}
            if ttl <= 0:
                return {"ok": False, "reason": "bad_ttl"}
            expires = time.time() + ttl
        if k in self._data:
            self._data.move_to_end(k)
        self._seq += 1
        self._data[k] = {"value": value, "digest": digest(value),
                         "tier": tier, "ts": time.time(),
                         "confidence": conf, "source": str(source),
                         "hits": 0, "expires": expires, "seq": self._seq}
        self._evict_to_capacity()
        self._audit("remember", k)
        if self.persist_path:
            self._persist()
        return {"ok": True, "key": k, "digest": digest(value), "tier": tier,
                "confidence": conf, "source": str(source)}

    def _victim_key(self) -> Optional[str]:
        """Pick the next eviction victim according to the active policy."""
        if self.policy == "tier":
            return max(self._data,
                       key=lambda k: (TIER_RANK[self._data[k]["tier"]],))
        if self.policy == "lru":
            return next(iter(self._data))
        if self.policy == "fifo":
            return min(self._data, key=lambda k: self._data[k].get("seq", 0))
        if self.policy == "lfu":
            # min() keeps the FIRST of equal-hit counts in LRU order, so ties
            # break least-recently-used, deterministically.
            return min(self._data, key=lambda k: self._data[k].get("hits", 0))
        if self.policy == "ttl":
            now = time.time()
            expired = [k for k, v in self._data.items()
                       if v.get("expires") is not None and v["expires"] <= now]
            if expired:
                return min(expired, key=lambda k: self._data[k]["expires"])
            return next(iter(self._data))
        fn = POLICIES.get(self.policy)
        if fn is not None:
            try:
                v = fn(self._data)
            except Exception:  # noqa: BLE001 - a broken policy falls back to LRU
                v = None
            if v in self._data:
                return v
        return next(iter(self._data))

    def _evict_to_capacity(self) -> None:
        """Evict by the configured policy until under capacity."""
        while len(self._data) > self.capacity:
            victim = self._victim_key()
            if victim is None or victim not in self._data:
                victim = next(iter(self._data))
            del self._data[victim]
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
        # v0.7.1: a TTL entry past its expiry abstains and is removed. The
        # fact is gone, not "probably still true" - the store does not guess.
        exp = rec.get("expires")
        if exp is not None and exp <= time.time():
            del self._data[k]
            self.expired += 1
            return Recall("abstain", reason="expired", key=k)
        self._data.move_to_end(k)
        rec["hits"] = rec.get("hits", 0) + 1
        # v0.7.0: a hit promotes the entry one tier up (cold -> warm -> hot).
        # Evidence of use is the only promotion criterion - nothing here
        # re-scores content or guesses importance.
        tier = rec.get("tier", "hot")
        if tier != "hot":
            rec["tier"] = TIERS[max(TIERS.index(tier) - 1, 0)]
            tier = rec["tier"]
        return Recall("hit", value=rec["value"], reason="exact", key=k,
                      tier=tier,
                      confidence=rec.get("confidence"),
                      source=rec.get("source"),
                      negatives=self.negatives_for(query),
                      age_s=round(time.time() - rec.get("ts", time.time()), 3))

    def recall_content(self, value: str) -> Recall:
        """Content-addressable recall: find a fact by its value, key optional.

        What it does: hashes the given value exactly the way `remember` does
        and looks for an entry with that digest. The key is not needed.

        What it does NOT do: semantic matching. The comparison is exact text
        equality (via the sha256 of the exact string) - a paraphrase misses,
        and a miss says nothing about similarity. A hit is certain, a miss is
        only "this exact string is not stored".
        """
        if not value:
            return Recall("abstain", reason="empty_value")
        d = digest(value)
        for k, rec in self._data.items():
            if rec["digest"] == d and rec["value"] == value:
                self._data.move_to_end(k)
                rec["hits"] = rec.get("hits", 0) + 1
                return Recall("hit", value=rec["value"], reason="content",
                              key=k, tier=rec.get("tier", "hot"),
                              confidence=rec.get("confidence"),
                              source=rec.get("source"),
                              age_s=round(time.time()
                                          - rec.get("ts", time.time()), 3))
        return Recall("abstain", reason="not_found")

    # ----------------------------------------------------------- chains
    def link(self, key: str, next_key: str) -> dict:
        """Record a caller-declared edge: key -> next_key.

        Both endpoints must already be stored facts. The link is a claim the
        caller makes; the store only refuses to link facts it does not hold,
        and never infers links on its own.
        """
        a, b = self._k(key), self._k(next_key)
        if not a or not b:
            return {"ok": False, "error": "empty_key"}
        if a not in self._data:
            return {"ok": False, "error": "key_not_stored", "key": a}
        if b not in self._data:
            return {"ok": False, "error": "key_not_stored", "key": b}
        self._chains[a] = b
        self._audit("link", f"{a}->{b}")
        if self.persist_path:
            self._persist()
        return {"ok": True, "from": a, "to": b}

    # ------------------------------------------------------- negations
    def negate(self, key: str, wrong_value: str, note: str = "") -> dict:
        """Record that `wrong_value` is a WRONG answer for `key`.

        The key must be a stored fact - a negation attached to nothing is a
        warning nobody will ever read. The negation is caller-asserted: the
        store does not judge what is a mistake, it only remembers the ones
        it was told about.
        """
        k = self._k(key)
        if not k:
            return {"ok": False, "error": "empty_key"}
        if k not in self._data:
            return {"ok": False, "error": "key_not_stored", "key": k}
        wrong = str(wrong_value).strip()
        if not wrong:
            return {"ok": False, "error": "empty_wrong_value"}
        bucket = self._negations.setdefault(k, [])
        if any(n["wrong_value"] == wrong for n in bucket):
            return {"ok": True, "key": k, "already_recorded": True,
                    "n_negations": len(bucket)}
        bucket.append({"wrong_value": wrong, "ts": time.time(),
                       "note": str(note)})
        self._audit("negate", k)
        if self.persist_path:
            self._persist()
        return {"ok": True, "key": k, "n_negations": len(bucket)}

    def negatives_for(self, key: str) -> List[dict]:
        """The recorded wrong values for a key (empty list if none)."""
        return list(self._negations.get(self._k(key), []))

    def _audit(self, op: str, key: str) -> None:
        self.audit.append({"ts": round(time.time(), 3), "op": op,
                           "key": key, "session": self.session_id})

    def audit_trail(self, limit: int = 20) -> dict:
        """The last `limit` write operations, oldest first.

        Session scope: records before the process started do not exist here.
        For the on-disk history, compare the persisted digests - the file
        itself is the only durable record.
        """
        limit = max(int(limit), 0)
        return {"ok": True, "events": self.audit[-limit:],
                "total": len(self.audit),
                "scope": "this session (in-memory, not persisted)"}

    def chain(self, key: str, max_hops: int = 5) -> dict:
        """Walk the stored chain from `key`, returning each hop's fact.

        Multi-hop RETRIEVAL, not inference: the chain is only as good as the
        links the caller recorded. A cycle is cut, not followed.
        """
        start = self._k(key)
        if not start:
            return {"ok": False, "error": "empty_key"}
        if start not in self._data:
            return {"ok": False, "error": "key_not_stored", "key": start}
        if int(max_hops) < 1:
            return {"ok": False, "error": "bad_max_hops"}
        hops: List[dict] = []
        seen = set()
        truncated = False
        cur = start
        while cur is not None and cur not in seen:
            if len(hops) >= int(max_hops):
                truncated = True
                break
            seen.add(cur)
            rec = self._data.get(cur)
            if rec is None:
                break
            hops.append({"key": cur, "value": rec["value"],
                         "digest": rec["digest"]})
            cur = self._chains.get(cur)
        return {"ok": True, "start": start, "hops": hops,
                "truncated": truncated}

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
        self._audit("delete", k)
        if self.persist_path:
            self._persist()
        return {"ok": True, "key": k, "forgotten": True}

    # ------------------------------------------------- bulk + maintenance
    def export(self) -> dict:
        """The full store as a plain dict (JSON-ready, no live objects)."""
        return {
            "version": 3,
            "session_id": self.session_id,
            "namespace": self.namespace,
            "memory": [
                {"key": k, "value": v["value"], "digest": v["digest"],
                 "tier": v.get("tier", "hot"), "ts": v.get("ts"),
                 "confidence": v.get("confidence", 1.0),
                 "source": v.get("source", "host"),
                 "expires": v.get("expires")}
                for k, v in self._data.items()
            ],
            "chains": dict(self._chains),
        }

    def import_entries(self, records, on_conflict: str = "skip") -> dict:
        """Bulk import of exported records, validated one by one.

        Every record is imported through `restore`, which keeps any supplied
        digest - an import is a RESTORE of a previous state, not a re-assert.
        A record missing key or value is rejected and REPORTED, not skipped
        silently. `on_conflict` is explicit: skip (default) or overwrite.
        """
        if on_conflict not in ("skip", "overwrite"):
            return {"ok": False, "error": "bad_on_conflict",
                    "allowed": ["skip", "overwrite"]}
        imported, skipped, rejected = 0, 0, []
        for i, rec in enumerate(records or []):
            if not isinstance(rec, dict) or not rec.get("key") \
                    or not isinstance(rec.get("value"), str):
                rejected.append({"index": i, "reason": "malformed_record"})
                continue
            k = self._k(str(rec["key"]))
            if k in self._data and on_conflict == "skip":
                skipped += 1
                continue
            self.restore(str(rec["key"]), rec["value"], rec.get("digest"),
                         tier=rec.get("tier", "hot"), ts=rec.get("ts"),
                         confidence=rec.get("confidence", 1.0),
                         source=rec.get("source", "import"),
                         expires=rec.get("expires"))
            self._audit("import", k)
            imported += 1
        if imported and self.persist_path:
            self._persist()
        return {"ok": True, "imported": imported, "skipped": skipped,
                "rejected": rejected}

    def deduplicate(self) -> dict:
        """Merge entries with EXACTLY equal values (same digest).

        The first-inserted duplicate survives; the losers' keys are returned
        as `merged` (removed_key -> kept_key). Nothing claims the merged keys
        were synonyms - only that their values were byte-identical. Chain
        links pointing at a removed key are left for gc() to report.
        """
        by_digest: dict = {}
        removed: List[dict] = []
        for k, rec in list(self._data.items()):
            d = rec["digest"]
            if d in by_digest:
                kept = by_digest[d]
                removed.append({"removed": k, "kept": kept,
                                "value": rec["value"]})
                del self._data[k]
                self._chains.pop(k, None)
                self._audit("dedup", f"{k}->{kept}")
            else:
                by_digest[d] = k
        if removed and self.persist_path:
            self._persist()
        return {"ok": True, "merged": removed,
                "n_merged": len(removed), "slots": len(self._data)}

    def compact(self, threshold: float = 0.92) -> dict:
        """Merge NEAR-duplicate entries (#6): similar key AND similar value.

        `deduplicate` only merges byte-identical values. Compact goes one
        step further: two entries merge when the char-ngram cosine of their
        KEYS and of their VALUES both reach `threshold`. The earlier entry
        survives; the loser's key is returned in `merged`.

        What it is: a conservative near-duplicate merge. Both the key AND
        the value must agree - a similar key with a different value is a
        different fact ("tower height" vs "tower age") and is kept.

        What it is NOT: semantic merging. The hashing embedder knows
        character overlap, not meaning; two paraphrased facts with no shared
        character n-grams stay separate. Only the KEPT copy's `hits` are
        preserved; a merged-in copy's hits are reported in `merged`, not
        silently added.
        """
        if not 0.5 <= threshold <= 1.0:
            return {"ok": False, "error": "threshold_must_be_in_[0.5,1]"}
        from venom.memory.semantic import HashingEmbedder, _cosine
        emb = HashingEmbedder()
        kept: "OrderedDict[str, tuple]" = OrderedDict()
        removed: List[dict] = []
        for k, rec in list(self._data.items()):
            bare = k.split(":", 1)[1] if self.namespace and ":" in k else k
            kval = emb.embed(bare)
            vval = emb.embed(rec["value"])
            if kval is None or vval is None:
                kept[k] = (kval, vval)
                continue
            target = None
            for kept_key, (kk, kv) in kept.items():
                if kk is None or kv is None:
                    continue
                if _cosine(kval, kk) >= threshold and \
                        _cosine(vval, kv) >= threshold:
                    target = kept_key
                    break
            if target is None:
                kept[k] = (kval, vval)
                continue
            removed.append({"removed": k, "kept": target,
                            "value": rec["value"],
                            "hits_lost": rec.get("hits", 0)})
            del self._data[k]
            self._chains.pop(k, None)
            self._audit("compact", f"{k}->{target}")
        if removed and self.persist_path:
            self._persist()
        return {"ok": True, "merged": removed, "n_merged": len(removed),
                "threshold": threshold, "slots": len(self._data)}

    def validate(self) -> dict:
        """Structural integrity report. Read-only.

        Checks: entry shape (value/digest/tier/confidence present and in
        range), per-entry digest match, and chain endpoints that exist.
        Each problem is reported individually - a store with problems is
        reported, not silently "fixed".
        """
        problems: List[dict] = []
        checked = 0
        for k, rec in self._data.items():
            checked += 1
            if "value" not in rec or "digest" not in rec:
                problems.append({"key": k, "problem": "missing_fields"})
                continue
            if digest(rec["value"]) != rec["digest"]:
                problems.append({"key": k, "problem": "digest_mismatch"})
            if rec.get("tier", "hot") not in TIER_RANK:
                problems.append({"key": k, "problem": "bad_tier"})
            conf = rec.get("confidence", 1.0)
            if not isinstance(conf, (int, float)) or not 0.0 <= conf <= 1.0:
                problems.append({"key": k, "problem": "bad_confidence"})
        for a, b in self._chains.items():
            for endpoint in (a, b):
                if endpoint not in self._data:
                    problems.append({"chain": f"{a}->{b}",
                                     "problem": "dangling_link",
                                     "key": endpoint})
        return {"ok": True, "checked": checked,
                "problems": problems, "n_problems": len(problems)}

    def gc(self) -> dict:
        """Remove OBJECTIVE garbage only: expired entries and dangling links.

        Nothing is judged important or unimportant - "cold but unexpired" is
        kept, because only the caller knows what its traffic needs.
        """
        now = time.time()
        removed_expired = 0
        for k, rec in list(self._data.items()):
            exp = rec.get("expires")
            if exp is not None and exp <= now:
                del self._data[k]
                self._chains.pop(k, None)
                self.expired += 1
                removed_expired += 1
        dangling = [a for a, b in self._chains.items()
                    if a not in self._data or b not in self._data]
        for a in dangling:
            del self._chains[a]
        if (removed_expired or dangling) and self.persist_path:
            self._persist()
        return {"ok": True, "expired_removed": removed_expired,
                "dangling_links_removed": len(dangling),
                "slots": len(self._data), "chains": len(self._chains)}

    def _blob(self) -> dict:
        """The persistable state of this store, version 3."""
        blob = {
            "version": 3,
            "session_id": self.session_id,
            "namespace": self.namespace,
            "capacity": self.capacity,
            "policy": self.policy,
            "memory": [
                {"key": k, "value": v["value"], "digest": v["digest"],
                 "tier": v.get("tier", "hot"), "ts": v.get("ts"),
                 "confidence": v.get("confidence", 1.0),
                 "source": v.get("source", "host"),
                 "hits": v.get("hits", 0),
                 "expires": v.get("expires"),
                 "seq": v.get("seq", 0)}
                for k, v in self._data.items()
            ],
            "chains": dict(self._chains),
            "negations": {k: list(v) for k, v in self._negations.items()},
        }
        # v0.7.1: blob-level checksum over the memory array. On load, a
        # mismatch QUARANTINES the file - nothing is loaded. Detection only:
        # there is no error-correction code here, and the docstring says so.
        blob["checksum"] = hashlib.sha256(
            json.dumps(blob["memory"], sort_keys=True, default=str)
            .encode("utf-8")).hexdigest()
        return blob

    def _persist(self) -> None:
        """Write the store to disk atomically.

        The persisted digest is the one the value had when it was written. If
        the file is edited by hand, the recall abstains instead of returning
        the tampered value.
        """
        if not self.persist_path:
            return
        blob = self._blob()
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
        # v0.7.1: verify the blob checksum when present. A mismatch means the
        # file was edited or truncated after the last write - loading part of
        # it would mean trusting a half-read memory, so nothing is loaded.
        checksum = blob.get("checksum")
        if checksum is not None:
            expected = hashlib.sha256(
                json.dumps(blob.get("memory", []), sort_keys=True,
                           default=str).encode("utf-8")).hexdigest()
            if expected != checksum:
                self.corruptions += 1
                self.quarantined = True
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
                         ts=entry.get("ts"),
                         confidence=entry.get("confidence", 1.0),
                         source=entry.get("source", "host"),
                         hits=entry.get("hits", 0),
                         expires=entry.get("expires"),
                         seq=entry.get("seq"))
        for a, b in (blob.get("chains") or {}).items():
            if a in self._data and b in self._data:
                self._chains[a] = b
        for a, negs in (blob.get("negations") or {}).items():
            if a in self._data and isinstance(negs, list):
                self._negations[a] = [n for n in negs
                                      if isinstance(n, dict)
                                      and n.get("wrong_value")]

    # -------------------------------------------------- v0.10.0: vault (#18)
    def save_vault(self, path: str, passphrase: str) -> dict:
        """Persist this store ENCRYPTED (see venom.memory.vault.Vault).

        The same version-3 blob, sealed with a passphrase. Honest limits in
        the vault docstring apply here word for word: stdlib construction,
        not an audited cipher suite; protects at rest only.
        """
        from venom.memory.vault import Vault
        Vault(passphrase).save(self._blob(), path)
        return {"ok": True, "path": path, "n_entries": len(self._data),
                "note": "encrypted at rest; while the session runs the "
                        "facts live in process memory as plaintext"}

    @classmethod
    def from_vault(cls, path: str, passphrase: str,
                   session_id: str = "default") -> "MemoryStore":
        """Build a store from a vault file. Tampering -> an empty store
        with `quarantined=True` (the plaintext-blob contract, unchanged)."""
        from venom.memory.vault import open_vault
        store = cls(session_id=session_id)
        out = open_vault(path, passphrase)
        if not out.get("ok"):
            store.quarantined = True
            store.corruptions += 1
            return store
        blob = out["blob"]
        checksum = blob.get("checksum")
        if checksum is not None:
            expected = hashlib.sha256(
                json.dumps(blob.get("memory", []), sort_keys=True,
                           default=str).encode("utf-8")).hexdigest()
            if expected != checksum:
                store.quarantined = True
                store.corruptions += 1
                return store
        for entry in blob.get("memory", []):
            store.restore(entry.get("key", ""), entry.get("value", ""),
                          entry.get("digest"), tier=entry.get("tier", "hot"),
                          ts=entry.get("ts"),
                          confidence=entry.get("confidence", 1.0),
                          source=entry.get("source", "host"),
                          hits=entry.get("hits", 0),
                          expires=entry.get("expires"),
                          seq=entry.get("seq"))
        for a, b in (blob.get("chains") or {}).items():
            if a in store._data and b in store._data:
                store._chains[a] = b
        for a, negs in (blob.get("negations") or {}).items():
            if a in store._data and isinstance(negs, list):
                store._negations[a] = [n for n in negs
                                       if isinstance(n, dict) and n.get("wrong_value")]
        return store

    # ---------------------------------------- v0.10.0: cross-session (#12)
    def link_peer(self, name: str, peer: "MemoryStore") -> dict:
        """Register another session's store as a named peer.

        Peers are READ THROUGH explicitly - `recall_peer` / `recall_all` -
        never silently mixed into local recall: a fact from another session
        must say where it came from, in its `source`.
        """
        if not name or not isinstance(peer, MemoryStore):
            return {"ok": False, "reason": "bad_peer"}
        if peer is self:
            return {"ok": False, "reason": "self_peer"}
        self._peers[str(name)] = peer
        return {"ok": True, "name": str(name),
                "peer_session": peer.session_id,
                "peer_entries": len(peer._data)}

    def recall_peer(self, name: str, query: str) -> Recall:
        """Recall from ONE named peer. The source labels the fact's origin."""
        peer = self._peers.get(str(name))
        if peer is None:
            return Recall(status="miss", reason="unknown_peer", key=query)
        rec = peer.recall(query)
        rec.source = f"peer:{name}" if rec.status == "hit" else rec.source
        return rec

    def recall_all(self, query: str) -> dict:
        """Local recall first, then every peer. Each hit carries its origin."""
        hits = []
        local = self.recall(query)
        if local.status == "hit":
            hits.append({"origin": f"session:{self.session_id}",
                         "key": local.key, "value": local.value,
                         "confidence": local.confidence})
        for name, peer in self._peers.items():
            rec = peer.recall(query)
            if rec.status == "hit":
                hits.append({"origin": f"peer:{name}", "key": rec.key,
                             "value": rec.value, "confidence": rec.confidence})
        return {"ok": True, "query": query, "hits": hits,
                "note": "facts from other sessions are labelled; nothing is "
                        "copied into this session's memory"}

    # --------------------------------------------- v0.10.0: delta sync (#13)
    @property
    def cursor(self) -> int:
        """The current write sequence - a delta bookmark."""
        return self._seq

    def export_delta(self, since_seq: int) -> dict:
        """Entries ADDED OR UPDATED since a sequence number.

        HONEST LIMIT: deletions are NOT captured - there are no tombstones.
        A peer that needs deletions must do a full export/import. Digests
        travel, so tamper-detection survives the delta like a full import.
        """
        try:
            since = int(since_seq)
        except (TypeError, ValueError):
            return {"ok": False, "error": "bad_since_seq"}
        changed = [self._export_entry(k) for k, v in self._data.items()
                   if v.get("seq", 0) > since]
        return {"ok": True, "since_seq": since, "cursor": self._seq,
                "changed": changed, "n_changed": len(changed),
                "note": "additions and updates only - deletions are NOT in "
                        "deltas; use a full export for that"}

    def import_delta(self, records, on_conflict: str = "overwrite") -> dict:
        """Apply a delta (a validated import_entries with overwrite default)."""
        out = self.import_entries(records, on_conflict=on_conflict)
        out["delta"] = True
        return out

    # ------------------------------------------- v0.13.0: replication (#19)
    def pull_from(self, source: "MemoryStore") -> dict:
        """One-way snapshot copy: source -> this store (#19).

        Every entry of `source` is exported (digests travelling) and applied
        here with overwrite-on-conflict. This store's own entries are kept
        unless the source overwrites them by key.

        What it is: a pulled replication snapshot. Call it again to re-sync.

        What it is NOT: live sync, bi-directional merge, or delete
        propagation - deletions in the source are NOT mirrored (no
        tombstones); use a fresh store as the replica if deletions matter.
        """
        if source is None or not hasattr(source, "_data"):
            return {"ok": False, "error": "source_store_required"}
        records = [source._export_entry(k) for k in source._data]
        out = self.import_entries(records, on_conflict="overwrite")
        negs_copied = 0
        for k, negs in getattr(source, "_negations", {}).items():
            if k in self._data:
                self._negations[k] = [dict(n) for n in negs
                                      if isinstance(n, dict)]
                negs_copied += 1
        out["replication"] = True
        out["negations_copied"] = negs_copied
        out["source_session"] = source.session_id
        out["note"] = "one-way snapshot; deletions in the source are not mirrored"
        return out

    def snapshot_replica(self, path: str) -> dict:
        """Write the full blob to `path` as a read-replica file (#19).

        The replica carries the same blob-level checksum as a persistence
        file, so a tampered replica quarantines on load instead of loading.
        """
        if not path:
            return {"ok": False, "error": "path_required"}
        blob = self._blob()
        directory = os.path.dirname(os.path.abspath(path)) or "."
        os.makedirs(directory, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(blob, fh, indent=2, default=str)
            os.replace(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        return {"ok": True, "path": path, "n_entries": len(self._data),
                "cursor": self._seq}

    @classmethod
    def from_replica(cls, path: str, session_id: str = "replica") -> "MemoryStore":
        """Build a store from a replica file written by `snapshot_replica`.

        The blob checksum is verified exactly like a persistence file: a
        mismatch QUARANTINES - nothing is loaded, and the report says so.
        """
        store = cls(session_id=session_id)
        if not os.path.exists(path):
            store.quarantined = True
            return store
        try:
            with open(path, encoding="utf-8") as fh:
                blob = json.load(fh)
        except Exception:  # noqa: BLE001 - a broken file must not kill the host
            store.corruptions += 1
            store.quarantined = True
            return store
        checksum = blob.get("checksum")
        if checksum is not None:
            expected = hashlib.sha256(
                json.dumps(blob.get("memory", []), sort_keys=True,
                           default=str).encode("utf-8")).hexdigest()
            if expected != checksum:
                store.corruptions += 1
                store.quarantined = True
                return store
        for entry in blob.get("memory", []):
            store.restore(str(entry["key"]), entry["value"],
                          entry.get("digest"),
                          tier=entry.get("tier", "hot"), ts=entry.get("ts"),
                          confidence=entry.get("confidence", 1.0),
                          source=entry.get("source", "host"),
                          hits=entry.get("hits", 0),
                          expires=entry.get("expires"),
                          seq=entry.get("seq"))
        for a, b in (blob.get("chains") or {}).items():
            if a in store._data and b in store._data:
                store._chains[a] = b
        for a, negs in (blob.get("negations") or {}).items():
            if a in store._data and isinstance(negs, list):
                store._negations[a] = [n for n in negs
                                       if isinstance(n, dict)
                                       and n.get("wrong_value")]
        return store

    def _export_entry(self, key: str) -> dict:
        v = self._data[key]
        return {"key": key, "value": v["value"], "digest": v["digest"],
                "tier": v.get("tier", "hot"), "ts": v.get("ts"),
                "confidence": v.get("confidence", 1.0),
                "source": v.get("source", "host"),
                "hits": v.get("hits", 0), "expires": v.get("expires"),
                "seq": v.get("seq", 0)}

    def corrupt_for_test(self, key: str, new_value: str) -> None:
        """Deliberately break the digest. Used by the abstain benchmark."""
        k = self._k(key)
        if k not in self._data:
            raise KeyError(f"no such key in store: {key!r}")
        self._data[k]["value"] = new_value

    def restore(self, key: str, value: str, dig: Optional[str] = None,
                tier: str = "hot", ts: Optional[float] = None,
                confidence: float = 1.0, source: str = "host",
                hits: int = 0, expires: Optional[float] = None,
                seq: Optional[int] = None) -> dict:
        """Re-insert a persisted entry WITH its persisted digest.

        v0.1.2: the digest is deliberately NOT recomputed. `remember()` would
        recompute it from the payload, which means a tampered session file
        would load as a valid hit - destroying the whole point of the digest
        guard at the persistence boundary.
        """
        k = self._k(key)
        if not k:
            return {"ok": False, "reason": "empty_key"}
        try:
            conf = min(max(float(confidence), 0.0), 1.0)
        except (TypeError, ValueError):
            conf = 1.0
        # v0.10.0: a persisted seq is restored verbatim (delta cursors depend
        # on it); without one the old hits-based approximation stands.
        if seq is not None:
            self._seq = max(self._seq, int(seq))
        else:
            self._seq = max(self._seq, hits) + 1
        entry_seq = int(seq) if seq is not None else self._seq
        self._data[k] = {"value": value, "digest": dig if dig else digest(value),
                         "tier": tier if tier in TIER_RANK else "hot",
                         "ts": ts if ts is not None else time.time(),
                         "confidence": conf, "source": str(source),
                         "hits": int(hits), "expires": expires,
                         "seq": entry_seq}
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
            "expired": self.expired,
            "policy": self.policy,
            "chains": len(self._chains),
            "quarantined": self.quarantined,
            "corruptions": self.corruptions,
            "tiers": tiers,
            "oldest_age_s": round(oldest, 3) if oldest is not None else None,
        }
