"""Test-time compute: best-of-N voting over the host's own samples (#2C-2).

Sample the same prompt N times, verify each candidate against VENOM
memory (`venom.verify` verdicts), and return the first verified one; if
nothing verifies, fall back to the majority answer under a conservative
normalization. Ties stay ties - when two answers are equally supported,
`best_of_n` says so instead of inventing a winner.

What it does NOT prove:
  * majority is not truth. A majority fallback is reported as
    `selection="majority"` so a caller can tell "memory confirmed this"
    from "the model just agreed with itself".
  * it does not sample. The caller supplies `generate_fn(prompt) -> str`;
    VENOM never owns generation.
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional

_TOKEN = re.compile(r"[\w']+")


def _normalize(text: str) -> str:
    return " ".join(_TOKEN.findall(text.lower()))


def best_of_n(generate_fn: Callable[[str], str],
              prompt: str,
              n: int = 3,
              verify_fn: Optional[Callable[[str], Dict]] = None,
              normalizer: Callable[[str], str] = _normalize) -> Dict:
    """Ask for N answers, verify each, pick the best-supported one.

    generate_fn: prompt -> one answer string (the host's own sampling).
    verify_fn:   candidate -> {"verdict": "verified"|"contradicted"|...}
                 typically `handlers._verify_one` / venom.verify.
    """
    if n < 2:
        return {"ok": False, "error": "bad_n",
                "detail": "best_of_n needs at least 2 candidates"}
    candidates: List[Dict] = []
    for i in range(n):
        try:
            answer = generate_fn(prompt)
        except Exception as exc:  # noqa: BLE001 - a failed sample is a vote lost
            candidates.append({"index": i, "answer": None, "error": str(exc)})
            continue
        entry: Dict = {"index": i, "answer": answer}
        if verify_fn is not None:
            try:
                v = verify_fn(answer)
                entry["verdict"] = v.get("verdict", "unverified")
            except Exception as exc:  # noqa: BLE001
                entry["verdict"] = "unverified"
                entry["verify_error"] = str(exc)
        else:
            entry["verdict"] = "unverified"
        candidates.append(entry)

    ok = [c for c in candidates if c.get("answer") is not None]
    if not ok:
        return {"ok": False, "error": "all_samples_failed",
                "candidates": candidates}

    verified = [c for c in ok if c.get("verdict") == "verified"]
    contradicted = [c for c in ok if c.get("verdict") == "contradicted"]

    selection = None
    if verified:
        pick = verified[0]
        selection = "verified"
    else:
        groups: Dict[str, List[Dict]] = {}
        for c in ok:
            groups.setdefault(normalizer(c["answer"]), []).append(c)
        sizes = sorted((len(g) for g in groups.values()), reverse=True)
        if not sizes:
            return {"ok": False, "error": "no_candidates", "candidates": candidates}
        if sizes.count(sizes[0]) > 1:
            return {"ok": True, "selection": "tied", "answer": None,
                    "candidates": candidates,
                    "note": "equal support for multiple answers - a tie is a "
                            "tie, memory did not break it"}
        best_group = next(g for g in groups.values() if len(g) == sizes[0])
        pick = best_group[0]
        selection = "majority"

    out: Dict = {
        "ok": True,
        "selection": selection,
        "answer": pick["answer"],
        "picked_index": pick["index"],
        "n": n,
        "n_verified": len(verified),
        "n_contradicted": len(contradicted),
        "candidates": [{"index": c["index"], "verdict": c.get("verdict"),
                        "answer": c.get("answer")} for c in candidates],
    }
    if selection == "majority":
        out["note"] = ("majority of samples, NOT memory-verified - majority "
                       "is agreement, not truth")
    else:
        out["note"] = "selected because memory verified this candidate"
    return out
