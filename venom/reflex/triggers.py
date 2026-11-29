"""Rule-based reflex. No intelligence, no model call, fires without host permission.

Two triggers:
  * `memory_hit`  - the question text contains a stored key (n-gram match);
  * `low_margin`  - the host is about to emit a low-confidence token.

Both are cheap string/int comparisons, so the reflex path can run per token.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from venom.memory.store import MemoryStore, norm


@dataclass
class Trigger:
    fire: bool
    reason: str
    key: Optional[str] = None
    priority: int = 0


# v0.7.1: trigger priority. A memory hit (there is a stored fact for this
# exact text) outranks a low margin (the host is merely unsure). Callers may
# override the ranking per reflex instance.
DEFAULT_PRIORITY = {"memory_hit": 2, "low_margin": 1, "semantic_hit": 0}


class Reflex:
    def __init__(self, store: MemoryStore, margin_threshold: float = 0.15, max_ngram: int = 6,
                 priorities: Optional[dict] = None,
                 semantic: bool = True, semantic_threshold: float = 0.55):
        self.store = store
        self.margin_threshold = margin_threshold
        self.max_ngram = max_ngram
        self.priorities = dict(DEFAULT_PRIORITY)
        if priorities:
            self.priorities.update({str(k): int(v) for k, v in priorities.items()})
        # v0.10.0: semantic trigger fallback. When no stored key occurs in
        # the text verbatim, the closest stored key by the local hashing
        # embedder may still fire - at the LOWEST priority, and only above
        # `semantic_threshold`. Honest limits: hashing embeddings know
        # morphology and word overlap, not meaning; a memory dense with
        # similar keys can produce a wrong-key fire, which is why the hit's
        # value is injected but the recall keeps its key visible.
        self.semantic = bool(semantic)
        self.semantic_threshold = float(semantic_threshold)
        self._semantic = None

    def set_margin_threshold(self, threshold: float) -> dict:
        """Replace the fixed margin threshold with a measured one.

        Use :meth:`calibrated_threshold` to derive the value from the host's
        own margin distribution - a threshold picked without a measurement is
        a guess, and this module does not guess.
        """
        if not 0.0 < threshold < 1.0:
            return {"ok": False, "error": "threshold_out_of_range",
                    "threshold": threshold}
        old = self.margin_threshold
        self.margin_threshold = threshold
        return {"ok": True, "old": old, "new": threshold}

    @staticmethod
    def calibrated_threshold(margins, percentile: float = 25.0) -> dict:
        """A margin threshold derived from the host's measured margins.

        What it does: given margins (top1 - top2) collected over calibration
        prompts, suggests the value below which the given percentile of
        prompts fell. Prompts under that threshold are the unusually
        uncertain ones - exactly what `low_margin` should fire on.

        What it does NOT prove: that the calibration prompts resemble the
        traffic the host will actually see. The percentile is a policy the
        caller picks; the function only computes it honestly.
        """
        vals = sorted(float(m) for m in margins if m is not None)
        if len(vals) < 8:
            return {"ok": False, "error": "need_at_least_8_margins", "n": len(vals)}
        idx = (len(vals) - 1) * (percentile / 100.0)
        lo, hi = int(idx), min(int(idx) + 1, len(vals) - 1)
        frac = idx - lo
        value = vals[lo] + (vals[hi] - vals[lo]) * frac
        return {"ok": True, "n": len(vals), "percentile": percentile,
                "suggested_threshold": round(value, 6),
                "min": round(vals[0], 6), "max": round(vals[-1], 6)}

    def _candidate_keys(self, text: str):
        words = norm(text).split()
        for n in range(min(self.max_ngram, len(words)), 0, -1):
            for i in range(len(words) - n + 1):
                yield " ".join(words[i:i + n])

    def triggers(self, text: str, top1: Optional[float] = None,
                 top2: Optional[float] = None) -> list:
        """Every trigger that fires, ranked by priority (highest first).

        The priority queue (#22 of the plan): `decide()` returns only the
        winner, but the injector and the explain tool need the full ranked
        picture. Sorting is stable, so equal priorities keep their natural
        order (memory hits longest-first, then the margin trigger).
        """
        out = [Trigger(True, "memory_hit", key, self.priorities.get("memory_hit", 0))
               for key in self.matching_keys(text)]
        if not out and self.semantic:
            sem = self._best_semantic_key(text)
            if sem is not None:
                out.append(Trigger(True, "semantic_hit", sem,
                                   self.priorities.get("semantic_hit", 0)))
        if top1 is not None and top2 is not None and (top1 - top2) < self.margin_threshold:
            out.append(Trigger(True, "low_margin", None,
                               self.priorities.get("low_margin", 0)))
        out.sort(key=lambda t: -t.priority)
        return out

    def _best_semantic_key(self, text: str):
        """Closest stored key above the semantic threshold, or None.

        The semantic index is created lazily and survives with the reflex;
        any failure degrades to 'no trigger' - a broken extra sensor must
        not kill the reflex.
        """
        try:
            if self._semantic is None:
                from venom.memory.semantic import HashingEmbedder, SemanticMemory
                self._semantic = SemanticMemory(self.store,
                                                embedder=HashingEmbedder())
            result = self._semantic.best_key(text, threshold=self.semantic_threshold)
            if result.get("ok") and result.get("found"):
                return result["key"]
        except Exception:  # noqa: BLE001 - the trigger must never take the host down
            return None
        return None

    def decide(self, text: str, top1: Optional[float] = None, top2: Optional[float] = None) -> Trigger:
        ranked = self.triggers(text, top1, top2)
        if ranked:
            return ranked[0]
        return Trigger(False, "no_trigger", None)

    def matching_keys(self, text: str):
        """Every stored key that occurs in the text, longest first.

        v0.1.2: `decide()` used to stop at the first match, which made the
        multi-hit injection branch dead code and left `max_entries` unused.
        """
        seen = set()
        for key in self._candidate_keys(text):
            if not key or key in seen:
                continue
            seen.add(key)
            if self.store.has(key):
                yield key
