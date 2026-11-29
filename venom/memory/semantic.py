"""Semantic / vector search over memory (v0.9.0 bonus feature).

The built-in `MemoryStore.search` is token overlap - two keys sharing no
words score 0.0 even when they mean the same thing. This module adds a
second retrieval mode with a PLUGGABLE embedder:

  * `HashingEmbedder`  - character n-grams hashed into a fixed-size,
    L2-normalised vector. Zero dependencies, zero downloads, fully
    deterministic, works offline. It is NOT deep semantics: it generalises
    word-overlap to CHARACTER overlap, so morphological variants ("running"
    vs "runs") and typos score higher than exact match would give them -
    but "car" vs "automobile" still score near zero.

  * `MiniLMEmbedder`   - a real sentence embedding model, loaded lazily.
    Needs `transformers` (and a model download on first use). Degrades
    with `{"ok": False, "error": ...}` when unavailable - it never
    pretends the hashing fallback is the same thing.

What none of this claims: that cosine similarity above a threshold means
"the same fact". The scores are returned with every result, as everywhere
else in VENOM; the caller judges the cut.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Callable, List, Optional, Tuple

_TOKEN = re.compile(r"[\w']+")


def _cosine(a, b) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class HashingEmbedder:
    """Character n-gram hashing -> fixed-dim vector. Offline, deterministic."""

    def __init__(self, dim: int = 256, ngram: int = 3):
        if dim < 8 or ngram < 1:
            raise ValueError("dim >= 8 and ngram >= 1 required")
        self.dim = int(dim)
        self.ngram = int(ngram)

    def embed(self, text: str) -> List[float]:
        text = " ".join(_TOKEN.findall(text.lower()))
        vec = [0.0] * self.dim
        padded = f"  {text}  "
        for i in range(len(padded) - self.ngram + 1):
            gram = padded[i:i + self.ngram]
            h = int(hashlib.md5(gram.encode("utf-8")).hexdigest(), 16)
            vec[h % self.dim] += 1.0
        return vec


class MiniLMEmbedder:
    """A real sentence embedder, lazily loaded. Degrades honestly."""

    MODEL = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self, model_name: str = MODEL):
        self.model_name = model_name
        self._model = None
        self._tokenizer = None
        self.error: Optional[str] = None

    def _load(self) -> bool:
        if self._model is not None:
            return True
        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except ModuleNotFoundError:
            self.error = "transformers_unavailable"
            return False
        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModel.from_pretrained(self.model_name).eval()
            self._torch = torch
            return True
        except Exception as exc:  # noqa: BLE001 - offline / no network etc.
            self.error = f"load_failed: {exc}"
            self._model = None
            return False

    @property
    def available(self) -> bool:
        return self._load()

    def embed(self, text: str) -> List[float]:
        if not self._load():
            raise RuntimeError(self.error)
        torch = self._torch
        enc = self._tokenizer(text, return_tensors="pt", truncation=True,
                              max_length=128)
        with torch.no_grad():
            out = self._model(**enc).last_hidden_state[0]
            vec = out.mean(dim=0)
        return [float(x) for x in vec]


class SemanticMemory:
    """A vector index over a MemoryStore's keys and values.

    Wraps, never replaces: the store stays the source of truth (digests,
    persistence, abstain), this adds a similarity-scored retrieval view.
    The index is in-memory and rebuilt from the store's live contents on
    every search - honest O(n) scanning, no silently stale index.
    """

    def __init__(self, store, embedder: Optional[Callable] = None):
        self.store = store
        self._embedder = embedder or HashingEmbedder()
        self.searches = 0
        # v0.10.0: key-vector cache for the trigger path - a per-prompt
        # trigger scan must not re-embed every key. Validated against the
        # live key set each call, so no silently stale index.
        self._key_cache: dict = {}

    def _embed(self, text: str) -> Tuple[Optional[List[float]], Optional[str]]:
        try:
            vec = self._embedder.embed(text)
        except Exception as exc:  # noqa: BLE001 - embedder failure is a report
            return None, str(exc)  # type: ignore[return-value]
        if not vec or all(x == 0.0 for x in vec):
            return None, "empty_embedding"
        return vec, None

    def search(self, query: str, threshold: float = 0.3,
               limit: int = 5, search_values: bool = True) -> dict:
        """Cosine-similarity retrieval over stored keys (and values).

        What it is: nearest-neighbour lookup by the embedder's notion of
        similarity, scores returned with every hit.

        What it is NOT: a verified fact. A high cosine score does not make
        the stored value correct for the query - the caller should confirm
        with venom.verify before acting on a fuzzy hit.
        """
        self.searches += 1
        if not query or not query.strip():
            return {"ok": False, "error": "empty_query", "results": []}
        if not 0.0 < threshold <= 1.0:
            return {"ok": False, "error": "bad_threshold", "results": []}
        q_vec, err = self._embed(query)
        if q_vec is None:
            return {"ok": False, "error": f"embedder_failed: {err}",
                    "results": []}
        scored = []
        for k, rec in self.store._data.items():
            bare = k.split(":", 1)[1] \
                if self.store.namespace and ":" in k else k
            best = _cosine(q_vec, self._embedder.embed(bare))
            if search_values:
                v_vec, verr = self._embed(rec["value"])
                if v_vec is not None:
                    best = max(best, _cosine(q_vec, v_vec))
            if best >= threshold:
                scored.append({"key": bare, "value": rec["value"],
                               "score": round(best, 4),
                               "tier": rec.get("tier", "hot")})
        scored.sort(key=lambda r: -r["score"])
        return {"ok": True, "query": query, "results": scored[:limit],
                "n_scanned": len(self.store._data), "threshold": threshold,
                "embedder": type(self._embedder).__name__,
                "note": ("similarity scores, not verified facts - confirm "
                         "with venom.verify before acting on a fuzzy hit")}

    def best_key(self, query: str, threshold: float = 0.55) -> dict:
        """The single best-matching KEY above a threshold - the trigger path.

        Keys only (values are excluded on purpose: a reflex must fire on
        what the question is ABOUT, not on a value that happens to share
        words with it). Cached key vectors, revalidated against the live
        key set every call.
        """
        if not query or not query.strip():
            return {"ok": False, "reason": "empty_query"}
        if not 0.0 < threshold <= 1.0:
            return {"ok": False, "reason": "bad_threshold"}
        q_vec, err = self._embed(query)
        if q_vec is None:
            return {"ok": False, "reason": f"embedder_failed: {err}"}
        live = set(self.store._data)
        for stale in [k for k in self._key_cache if k not in live]:
            del self._key_cache[stale]
        best_score, best_key = 0.0, None
        for k, rec in self.store._data.items():
            vec = self._key_cache.get(k)
            if vec is None:
                bare = k.split(":", 1)[1] \
                    if self.store.namespace and ":" in k else k
                vec, verr = self._embed(bare)
                if vec is None:
                    continue
                self._key_cache[k] = vec
            score = _cosine(q_vec, vec)
            if score > best_score:
                best_score, best_key = score, k
        if best_key is None or best_score < threshold:
            return {"ok": True, "found": False, "threshold": threshold}
        return {"ok": True, "found": True, "key": best_key,
                "score": round(best_score, 4),
                "threshold": threshold,
                "note": ("similarity, not verification - a dense memory of "
                         "similar keys can produce a wrong-key fire")}
