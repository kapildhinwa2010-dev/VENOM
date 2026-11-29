"""Report-only analysis of the host model. Never modifies weights.

The surgeon module is deliberately report-only in v0.1: any actual pruning or
merging would change the host, and the trust contract says the host must be
restorable bit-exactly.

v0.13.0 adds: `impact_heatmap_text` (#74), `compare_reports` (#65) and
`render_html` (#75) - presentation and comparison ONLY; every number still
comes from a measured report dict.
"""
from __future__ import annotations

import json
from typing import Dict, List


def impact_heatmap_text(values: Dict[str, float], width: int = 40) -> Dict:
    """Render per-item impact scores as an ASCII bar heatmap (#74).

    Values are normalised to the max ABSOLUTE score; an item with a score of
    0.0 or a negative sign still renders (sign shown separately). String
    output only - no image files, no colour codes that break logs.

    What it is: a quick visual ranking of measured scores.
    What it is NOT: a statistical test; bar length = score / max|score|.
    """
    if not values:
        return {"ok": False, "error": "values_required"}
    max_abs = max(abs(v) for v in values.values()) or 1.0
    rows = []
    for name in sorted(values, key=lambda k: -abs(values[k])):
        v = values[name]
        filled = int(round(abs(v) / max_abs * width))
        rows.append({"name": name, "score": round(v, 6),
                     "bar": ("-" if v < 0 else "#") * filled})
    return {"ok": True, "max_abs": round(max_abs, 6), "rows": rows,
            "what_it_is_not": "a significance test"}


def compare_reports(report_a: Dict, report_b: Dict) -> Dict:
    """Side-by-side comparison of two surgery reports (#65).

    Accepts any two report dicts (e.g. two `compressibility_report` or two
    `dead_neuron_report` outputs). Compares the NUMERIC fields they share,
    top-level only, plus nested dict values one level deep. Text and list
    fields are reported as changed/unchanged, not diffed in detail.

    What it is: a field-by-field delta table between two MEASURED reports.
    What it is NOT: a claim that the reports measured the same model or the
    same calibration set - the caller must ensure comparability.
    """
    if not isinstance(report_a, dict) or not isinstance(report_b, dict):
        return {"ok": False, "error": "two_report_dicts_required"}
    rows: List[dict] = []
    for key in sorted(set(report_a) | set(report_b)):
        a, b = report_a.get(key), report_b.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) \
                and not isinstance(a, bool) and not isinstance(b, bool):
            rows.append({"field": key, "a": a, "b": b,
                         "delta": round(b - a, 6), "kind": "numeric"})
        elif isinstance(a, dict) and isinstance(b, dict):
            sub = {k: b.get(k) - a.get(k) for k in set(a) & set(b)
                   if isinstance(a.get(k), (int, float))
                   and isinstance(b.get(k), (int, float))
                   and not isinstance(a.get(k), bool)
                   and not isinstance(b.get(k), bool)}
            rows.append({"field": key, "a": "<dict>", "b": "<dict>",
                         "delta": round(sum(v for v in sub.values()), 6),
                         "kind": "dict",
                         "numeric_delta": {k: round(v, 6) for k, v in sub.items()}})
        elif a == b:
            rows.append({"field": key, "a": a, "b": b,
                         "delta": 0, "kind": "same"})
        else:
            rows.append({"field": key, "kind": "differs"})
    return {"ok": True, "fields_compared": len(rows), "rows": rows,
            "what_it_is_not": "comparable_by_construction - the caller owns that"}


def render_html(report: Dict, title: str = "VENOM surgery report") -> Dict:
    """Render a report dict as a standalone HTML page (#75).

    The JSON of the report is embedded verbatim (html-escaped) and the
    top-level numeric fields are rendered as a summary table. String output
    only; writing it to a file is the caller's choice.

    What it is: a presentation of ONE report dict.
    What it is NOT: a new analysis - garbage in, garbage rendered.
    """
    import html as _html

    if not isinstance(report, dict):
        return {"ok": False, "error": "report_dict_required"}
    esc = _html.escape(json.dumps(report, indent=2, sort_keys=True, default=str))
    rows = []
    for key in sorted(report):
        v = report[key]
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            rows.append(f"<tr><td>{_html.escape(key)}</td>"
                        f"<td>{v}</td></tr>")
    table = ("<table border='1'><tr><th>field</th><th>value</th></tr>"
             + "".join(rows) + "</table>") if rows else "<p>(no numeric fields)</p>"
    page = ("<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>{_html.escape(title)}</title></head><body>"
            f"<h1>{_html.escape(title)}</h1>"
            f"{table}<h2>Full report (JSON)</h2><pre>{esc}</pre>"
            "</body></html>")
    return {"ok": True, "html": page, "bytes": len(page),
            "what_it_is_not": "an analysis; it renders whatever it was given"}


def dead_neuron_report(activation_counts: Dict[str, int], total_samples: int,
                       threshold: float = 0.001, low_threshold: float = 0.05) -> Dict:
    """v0.1.2: `low_threshold` is now a parameter. It used to be hardcoded at
    0.05, so raising `threshold` above it silently emptied the "low" bucket."""
    if total_samples <= 0:
        return {"error": "total_samples must be > 0"}
    dead, low, active = [], [], []
    for name, count in activation_counts.items():
        frac = count / total_samples
        if frac < threshold:
            dead.append({"name": name, "frac": round(frac, 6)})
        elif frac < low_threshold:
            low.append({"name": name, "frac": round(frac, 6)})
        else:
            active.append(name)
    total = len(activation_counts)
    return {
        "total": total,
        "dead": len(dead),
        "dead_pct": round(len(dead) / total * 100, 2) if total else 0.0,
        "low": len(low),
        "active": len(active),
        "threshold": threshold,
        "low_threshold": low_threshold,
        "samples": total_samples,
        "dead_entries": dead[:50],
        "warning": "NOT removed. Pruning needs an opt-in surgery mode plus a drift proof.",
    }


def redundancy_report(layer_sims: List[Dict]) -> Dict:
    above99 = [p for p in layer_sims if p.get("cosine_sim", 0) > 0.99]
    above95 = [p for p in layer_sims if 0.95 < p.get("cosine_sim", 0) <= 0.99]
    return {
        "near_dup_99": len(above99),
        "similar_95_99": len(above95),
        "candidates": above99[:20],
        "warning": "Report only. No layers merged.",
    }


def compressibility_report(svd_spectra: Dict[str, List[float]]) -> Dict:
    results: Dict[str, Dict] = {}
    for name, vals in svd_spectra.items():
        if not vals:
            continue
        total_e = sum(v * v for v in vals)
        if total_e == 0:
            # v0.1.2: keep the same schema as every other entry, otherwise a
            # consumer doing details[name]["eff_rank"] gets a KeyError.
            results[name] = {
                "eff_rank": 0, "full_rank": len(vals), "ratio": 0.0, "compressible": True,
            }
            continue
        cum = 0.0
        k99 = len(vals)
        for i, v in enumerate(sorted(vals, reverse=True)):
            cum += v * v
            if cum / total_e >= 0.99:
                k99 = i + 1
                break
        ratio = k99 / len(vals)
        results[name] = {
            "eff_rank": k99,
            "full_rank": len(vals),
            "ratio": round(ratio, 4),
            "compressible": ratio < 0.5,
        }
    compressible = sum(1 for r in results.values() if r.get("compressible"))
    return {
        "analyzed": len(results),
        "compressible": compressible,
        "details": results,
        "warning": "Analysis only. Nothing was compressed.",
    }
