"""Tool chaining: multi-step workflows in one call (#89 of the plan).

A chain is a list of steps; each step calls one VENOM tool with args that
may reference earlier results as `{step_name}` anywhere inside a string
argument. Every step goes through the SAME dispatch as a direct call, so
budget, tool caps, read-only mode and plugin tools all apply unchanged.

What it is: a templated sequencer over the existing tool surface.

What it is NOT: a workflow engine, and not a way around governance - a step
that would be refused standalone is refused inside a chain, and the chain
stops there (unless the step sets `"continue": true`).
"""
from __future__ import annotations

from typing import Any, Dict, List

MAX_STEPS = 16
MAX_DEPTH_NOTE = "chains do not nest - a chain step cannot call venom.chain"


def _substitute(args: Dict[str, Any], results: Dict[str, Any]) -> Dict[str, Any]:
    """Replace `{name}` placeholders inside STRING args (and inside nested
    dicts/lists of strings) with earlier results. A JSON-ish string result is
    substituted as its raw text - parsing it back is deliberately NOT done,
    so a caller can never mistake a blob for structured output."""
    out: Dict[str, Any] = {}
    for k, v in args.items():
        if isinstance(v, str):
            s = v
            for name, val in results.items():
                token = "{" + name + "}"
                if token in s:
                    s = s.replace(token, str(val))
            out[k] = s
        elif isinstance(v, dict):
            out[k] = _substitute(v, results)
        elif isinstance(v, list):
            out[k] = [_substitute({str(i): item}, results)[str(i)]
                      if isinstance(item, (str, dict)) else item
                      for i, item in enumerate(v)]
        else:
            out[k] = v
    return out


def run_chain(steps: List[dict], handlers) -> dict:
    """Execute a chain against a `ToolHandlers` instance.

    Each step: {"call": "venom.xxx", "args": {...}, "as": "name",
    "continue": false}. The step name (`as`) becomes a `{name}` placeholder
    for later steps; when a result is a dict, its STRING summary is what the
    placeholder carries, and the full dict stays in the trace.
    """
    if handlers is None or not hasattr(handlers, "call"):
        return {"ok": False, "error": "handlers_required"}
    if not isinstance(steps, list) or not steps:
        return {"ok": False, "error": "steps_required",
                "note": "a non-empty list of steps"}
    if len(steps) > MAX_STEPS:
        return {"ok": False, "error": "too_many_steps",
                "max": MAX_STEPS, "got": len(steps)}
    trace: List[dict] = []
    results: Dict[str, Any] = {}
    for i, step in enumerate(steps):
        if not isinstance(step, dict) or not step.get("call"):
            return {"ok": False, "error": "bad_step", "index": i,
                    "trace": trace}
        if step["call"] == "venom.chain":
            return {"ok": False, "error": "no_nesting", "index": i,
                    "note": MAX_DEPTH_NOTE, "trace": trace}
        name = str(step.get("as") or f"step{i}")
        if name in results:
            return {"ok": False, "error": "duplicate_step_name", "index": i,
                    "name": name, "trace": trace}
        args = _substitute(step.get("args") or {}, results)
        out = handlers.call(step["call"], args)
        trace.append({"index": i, "call": step["call"], "args": args,
                      "as": name, "ok": bool(out.get("ok", False)),
                      "result": out})
        results[name] = out
        if not out.get("ok", False) and not step.get("continue", False):
            return {
                "ok": False,
                "error": "chain_stopped",
                "stopped_at": i,
                "reason": "step_failed",
                "trace": trace,
                "note": "later steps were NOT run; set \"continue\": true "
                        "on a step to keep going after its failure",
            }
    return {
        "ok": True,
        "steps_run": len(trace),
        "trace": trace,
        "results": results,
        "what_it_is": "a sequenced run of existing tools with {name} substitution",
        "what_it_is_not": "a bypass of budget, caps or read-only mode",
    }
