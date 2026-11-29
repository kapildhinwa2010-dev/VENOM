"""Backend availability probe (#93 ONNX, #94 GGUF of the 100-feature plan).

The 100-feature plan asks for ONNX and GGUF/llama.cpp execution backends.
VENOM's attach surface is built on transformers hooks (forward pre-hooks,
taps, dials); wiring those onto ONNX Runtime sessions or llama.cpp graphs is
real engineering with real drift gates, and it is NOT done. This module does
the honest part only: it MEASURES which backends are importable in this
environment and reports exactly that.

What it is: an availability table, measured live, with versions.

What it is NOT: a backend. `available: true` means "the library imports";
it does NOT mean VENOM can attach to that runtime today - `wired` says
false for every non-transformers backend, and that is the truth.
"""
from __future__ import annotations

from typing import Any, Dict

#: backends the plan names, and whether VENOM can actually ATTACH to them.
#: `wired: false` entries are not stubs pretending otherwise - the probe
#: reports availability and stops.
TARGETS = (
    ("transformers", "venom attaches to transformers models today (hooks, taps, dials)", True),
    ("onnxruntime", "ONNX Runtime sessions (#93)", False),
    ("optimum", "ONNX export tooling (#93)", False),
    ("llama_cpp", "GGUF / llama.cpp (#94)", False),
    ("vllm", "vLLM serving backend", False),
)


def _probe(module: str) -> dict:
    try:
        mod = __import__(module)
    except Exception:
        return {"installed": False, "version": None}
    return {"installed": True,
            "version": str(getattr(mod, "__version__", "unknown"))}


def backend_report() -> Dict[str, Any]:
    rows = []
    wired_count = 0
    for module, purpose, is_wired in TARGETS:
        p = _probe(module)
        rows.append({
            "module": module,
            "purpose": purpose,
            "wired": is_wired,
            **p,
        })
        wired_count += 1 if is_wired and p["installed"] else 0
    return {
        "ok": True,
        "backends": rows,
        "wired_and_installed": wired_count,
        "what_it_is": "measured import availability of candidate backends",
        "what_it_is_not": "an execution backend; onnx/llama.cpp are probed, "
                          "not attached",
    }
