"""Tier-1 sibling integrations: fluidtech's exact register and TMU's clock.

Tier 1 means: the sibling's EXACT, verifiable core is wired as an optional
backend with VENOM's usual call shape, and everything else in the sibling
is deliberately left out:

  * fluidtech tier 1 = the ``FrozenRegister`` - an append-only, write-once,
    20-byte slot table whose recall verifies a 64-bit key AND a 4-byte
    embedding signature, and FAILS LOUD on a mismatch instead of returning
    another fact's value. Tier 2 - the sheaf-diffusion fluid state, the
    band filter bank, the grafts - is NOT wired here and nothing in VENOM
    depends on it.
  * TMU tier 1 = the ``AdvancedInternalClock`` - elapsed/step time, token
    count and budget pressure. Tier 2 - the zero-initialised
    ``TimeManagementUnit`` that conditions hidden states on a timestamp -
    is NOT wired: at initialisation it is the identity, so wiring it would
    add an effect VENOM cannot measure.

Both backends degrade honestly when the sibling is missing: the factories
return ``None`` and the plugin tools answer ``{"ok": False, ...}``. Nothing
here is required to run VENOM; ``venom.memory.store.MemoryStore`` remains
the default memory and Python's ``time`` the default clock.
"""
from __future__ import annotations

import threading
from typing import Any, Dict

#: What "tier 1" covers, for the status report.
TIER1_CONTRACT = {
    "fluidtech": "FrozenRegister only (exact, write-once, fail-loud); "
                 "the fluid/sheaf tier is NOT wired",
    "tmu": "AdvancedInternalClock only (elapsed time, budget pressure); "
           "the zero-init time-conditioning unit is NOT wired",
}


class SiblingMissing(RuntimeError):
    """The sibling repo is not importable (neither installed nor checked out)."""


def _loaded(name: str):
    from venom.integrations._loader import load
    module = load(name)
    if module is None:
        raise SiblingMissing(
            f"the {name} sibling is not importable - install it or set "
            f"VENOM_SIBLINGS_DIR to a directory holding its checkout")
    return module


# --------------------------------------------------------------------------- #
# fluidtech tier 1: the exact register
# --------------------------------------------------------------------------- #

class FluidTier1:
    """A text-facing wrapper around fluidtech's FrozenRegister.

    The register stores 32-bit integer ids, not text. This wrapper owns the
    mapping: the KEY's characters become the hashed context key plus an
    embedding signature (both inside the sibling), and the VALUE's text
    lives in a local id->text table - the register guarantees the *id* is
    exact and fail-loud; the text table is ordinary Python memory and is
    NOT covered by the register's guarantees. That limit is stated here
    rather than hidden.
    """

    TIER = 1
    SOURCE = "fluidtech"

    def __init__(self, capacity: int = 1024, doc_id: int = 0):
        module = _loaded("fluidlayer")
        self._module = module
        self._register = module.FrozenRegister(capacity=max(1, int(capacity)))
        self._doc_id = max(0, min(0x0FFF, int(doc_id)))
        self._values: Dict[int, str] = {}
        self._next_val = 0
        self._keys: Dict[str, int] = {}
        self._lock = threading.Lock()

    # -- encoding ---------------------------------------------------------
    def _encode(self, key_text: str):
        import numpy as np

        ids = [ord(c) for c in key_text]
        key = self._module.ctx_key(ids, doc_id=self._doc_id)
        vec = [ord(c) / 255.0 for c in key_text[:4]]
        # the sibling's signature reads exactly 4 coordinates; shorter keys
        # are zero-padded so the quantiser cannot run off the end
        vec = (vec + [0.0, 0.0, 0.0, 0.0])[:4]
        sig = self._module.embedding_signature(np.array(vec, dtype=float))
        return key, sig

    # -- write ------------------------------------------------------------
    def remember(self, key: str, value: str) -> Dict[str, Any]:
        """Append the fact. Append-only: re-remembering a key appends a new
        slot and the LATEST value wins on recall; nothing is overwritten."""
        key_text = str(key)
        if not key_text or not str(value):
            return {"ok": False, "error": "empty_key_or_value"}
        with self._lock:
            try:
                key_id, sig = self._encode(key_text)
                val_id = self._next_val
                self._next_val += 1
                if val_id > 0x7FFFFFFF:
                    return {"ok": False, "error": "value_id_space_exhausted"}
                slot = self._register.promote(val=val_id, key=key_id, sig=sig,
                                              doc_id=self._doc_id)
            except MemoryError:
                return {"ok": False, "error": "register_full",
                        "capacity": self._register.capacity}
            self._values[val_id] = str(value)
            self._keys[key_text] = key_id
            return {"ok": True, "slot": int(slot), "key": key_text,
                    "append_only": True}

    # -- read -------------------------------------------------------------
    def recall(self, key: str) -> Dict[str, Any]:
        """Exact recall. A wrong key AND a corrupted signature both come
        back as the same abstain - the register fails loud, it does not
        guess which one went wrong."""
        key_text = str(key)
        with self._lock:
            key_id, sig = self._encode(key_text)
            got = self._register.recall(key_id, sig)
            if got is None:
                return {"ok": False, "status": "abstain",
                        "reason": "not_found_or_signature_mismatch",
                        "key": key_text}
            slot, val_id = int(got[0]), int(got[1])
            if val_id not in self._values:
                return {"ok": False, "status": "abstain",
                        "reason": "value_table_missing",
                        "key": key_text, "slot": slot}
            return {"ok": True, "status": "hit", "key": key_text,
                    "value": self._values[val_id], "slot": slot,
                    "trust": int(self._register.trust_of(slot))}

    # -- accounting ---------------------------------------------------------
    def stats(self) -> Dict[str, Any]:
        stats = dict(self._register.stats())
        stats["tier"] = self.TIER
        stats["source"] = self.SOURCE
        stats["value_table_entries"] = len(self._values)
        return stats


# --------------------------------------------------------------------------- #
# TMU tier 1: the internal clock
# --------------------------------------------------------------------------- #

class TmuClockTier1:
    """A step clock around TMU's AdvancedInternalClock.

    Reports elapsed time, per-step delta, token count and budget pressure.
    It measures the CALLER's steps - it is not a clock for the host model's
    own latency, and it conditions nothing.
    """

    TIER = 1
    SOURCE = "TMU"

    def __init__(self, budget_s: float = None, max_steps: int = 64,
                 device: str = "cpu"):
        module = _loaded("tmu")
        try:
            clock_cls = module.AdvancedInternalClock
        except AttributeError:  # pragma: no cover - older layouts
            from tmu.clock import AdvancedInternalClock as clock_cls
        self._clock = clock_cls(device=device, max_steps=int(max_steps),
                                budget_s=budget_s)

    def tick(self, tokens: int = 1) -> Dict[str, Any]:
        snap = self._clock.tick(tokens=max(0, int(tokens)))
        return {
            "ok": True,
            "step": int(snap.step),
            "elapsed_s": round(float(snap.elapsed_s), 6),
            "delta_ms": round(float(snap.delta_ms), 6),
            "tokens": int(snap.tokens),
            "pressure": round(float(snap.pressure), 6),
            "confidence": round(float(snap.confidence), 6),
        }

    def set_budget(self, seconds: float) -> Dict[str, Any]:
        self._clock.budget_s = float(seconds)
        return {"ok": True, "budget_s": float(seconds)}

    def state(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "step": int(getattr(self._clock, "step", 0)),
            "tokens": int(getattr(self._clock, "tokens", 0)),
            "spent_s": round(float(getattr(self._clock, "spent_s", 0.0)), 6),
            "budget_s": getattr(self._clock, "budget_s", None),
        }


# --------------------------------------------------------------------------- #
# plugin tools
# --------------------------------------------------------------------------- #

def register_tier1_tools(plugins, capacity: int = 1024) -> Dict[str, Any]:
    """Register the tier-1 backends as plugin tools on a PluginRegistry.

    Tools appear ONLY when their sibling is importable; a missing sibling
    is reported, never faked. Tool names never shadow builtins (the
    registry refuses that) and never collide with each other.
    """
    registered, skipped = [], []

    try:
        fluid = FluidTier1(capacity=capacity)
    except SiblingMissing:
        fluid = None
        skipped.append("fluidtech")

    if fluid is not None:
        for name, desc, props, req, fn in (
            ("venom.fluid_remember", "append a fact to the fluidtech exact register (tier 1)",
             {"key": {"type": "string"}, "value": {"type": "string"}},
             ["key", "value"], lambda a: fluid.remember(a.get("key", ""), a.get("value", ""))),
            ("venom.fluid_recall", "exact recall from the fluidtech register (fail-loud)",
             {"key": {"type": "string"}}, ["key"],
             lambda a: fluid.recall(a.get("key", ""))),
            ("venom.fluid_stats", "slot-table accounting for the exact register",
             {}, [], lambda a: fluid.stats()),
        ):
            out = plugins.register_tool(name, desc, props, req, fn)
            if out.get("ok"):
                registered.append(name)

    try:
        clock = TmuClockTier1()
    except SiblingMissing:
        clock = None
        skipped.append("tmu")

    if clock is not None:
        for name, desc, props, req, fn in (
            ("venom.clock_tick", "advance the TMU internal clock one step",
             {"tokens": {"type": "integer"}}, [],
             lambda a: clock.tick(a.get("tokens", 1))),
            ("venom.clock_state", "the TMU clock's step/token/budget state",
             {}, [], lambda a: clock.state()),
        ):
            out = plugins.register_tool(name, desc, props, req, fn)
            if out.get("ok"):
                registered.append(name)

    return {"ok": True, "registered": registered, "skipped_missing": skipped,
            "contract": TIER1_CONTRACT}
