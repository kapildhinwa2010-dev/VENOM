"""Tool dispatch. VENOM has no knowledge of its own - it only serves.

v0.3.0: the full tool surface (P0 memory tools, P2 self-read tools,
P4 intervention tools, plus state control). Every self-read tool degrades
gracefully: if the host has no probe or no bus attached, it returns a clear
error instead of pretending to know something.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

from venom.memory.store import MemoryStore
from venom.reflex.budget import Budget
from venom.tools.plugins import PluginRegistry
from venom.tools.schema import ALL_TOOLS

MEMORY_TOOLS = (
    "venom.recall", "venom.remember", "venom.time_now",
    "venom.forget", "venom.verify",
)

# v0.8.0: tools that CHANGE state. A read-only handler refuses these before
# the budget is even touched, so a read-only host cannot be talked into a
# write by a well-meaning (or hostile) tool call.
WRITE_TOOLS = frozenset({
    "venom.remember", "venom.forget", "venom.import", "venom.negate",
    "venom.dial", "venom.prune", "venom.kill", "venom.write", "venom.restore",
})
STATE_TOOLS = ("venom.snapshot", "venom.restore", "venom.report")
SELF_READ_TOOLS = (
    "venom.uncertainty", "venom.check_myself", "venom.why", "venom.where",
)
INTERVENTION_TOOLS = ("venom.dial", "venom.audit", "venom.prune")
SURGERY_TOOLS = ("venom.census", "venom.kill", "venom.write")

KNOWN_TOOLS = tuple(t["name"] for t in ALL_TOOLS)


class ToolHandlers:
    """Executes tool calls.

    Optional collaborators let a host expose its internals:

        probe   venom.core.probe.LogitProbe  - live logits
        taps    dict                          - per-layer hidden states (Bus.taps)
        norm    torch.nn.Module               - final norm
        lm_head torch.nn.Module               - output projection
        dials   venom.core.dials.DialManager  - bounded self-edit
        rollback venom.verify.rollback.RollbackManager
    """

    def __init__(self, store: MemoryStore, budget: Budget | None = None,
                 probe=None, taps: Optional[Dict[str, Any]] = None,
                 norm=None, lm_head=None, tokenizer=None, dials=None,
                 rollback=None, report_fn=None, pruner=None, verifier=None,
                 model=None, write=None, injector=None,
                 plugins: PluginRegistry | None = None,
                 allow_write: bool = True, tool_caps: Optional[Dict[str, int]] = None,
                 stats_fn=None, config_fn=None):
        self.store = store
        self.budget = budget or Budget()
        # v0.7.1: the injector (for venom.explain) and the plugin registry
        # (for host-registered tools).
        self.injector = injector
        self.plugins = plugins
        # v0.8.0: tool governance. `allow_write=False` is a hard read-only
        # mode; `tool_caps` caps TOTAL calls per tool name for this handler's
        # lifetime. Both are enforcement, not advice.
        self.allow_write = bool(allow_write)
        self.tool_caps = {str(k): int(v) for k, v in (tool_caps or {}).items()
                          if int(v) > 0}
        self._tool_uses: Dict[str, int] = {}
        self.stats_fn = stats_fn
        self.config_fn = config_fn
        self.probe = probe
        self.taps = taps if taps is not None else {}
        self.norm = norm
        self.lm_head = lm_head
        self.tokenizer = tokenizer
        self.dials = dials
        self.rollback = rollback
        self.report_fn = report_fn
        self.pruner = pruner
        self.verifier = verifier
        self.model = model
        self.write = write
        self._semantic = None

    # -------------------------------------------------------------- dispatch
    def call(self, name: str, args: Dict[str, Any]) -> dict:
        args = args or {}

        # An unknown tool is a client mistake, not a budget event: it must not
        # consume the call budget, or a typo would silently mute the host.
        if name not in KNOWN_TOOLS:
            # v0.7.1: a plugin-registered tool is a valid name, not a typo -
            # but it still pays the budget, like every other tool call.
            if self.plugins is not None and self.plugins.has(name):
                if not self.budget.take():
                    return {"ok": False, "error": "budget_exhausted",
                            "budget": self.budget.state()}
                return self.plugins.call(name, args)
            available = list(KNOWN_TOOLS)
            if self.plugins is not None:
                available += sorted(self.plugins.stats()["registered"])
            return {"ok": False, "error": "unknown_tool", "tool": name,
                    "available": available}

        # v0.8.0: governance BEFORE budget - a refused call must not consume
        # the caller's budget, or read-only hosts would be muted by refusals.
        if name in WRITE_TOOLS and not self.allow_write:
            return {"ok": False, "error": "read_only", "tool": name,
                    "note": ("this handler was built read-only; no write tool "
                             "is available, whatever the caller asks for")}
        if self.tool_caps and name in self.tool_caps:
            used = self._tool_uses.get(name, 0)
            if used >= self.tool_caps[name]:
                return {"ok": False, "error": "tool_cap_reached", "tool": name,
                        "cap": self.tool_caps[name], "used": used}
            self._tool_uses[name] = used + 1

        # v0.13.0: venom.chain itself takes NO budget slot - every step it
        # runs re-enters this dispatch and pays individually, so a chain of
        # N tool calls costs exactly N units, same as N direct calls.
        if name != "venom.chain" and not self.budget.take():
            return {"ok": False, "error": "budget_exhausted",
                    "budget": self.budget.state()}

        handler = getattr(self, "_t_" + name.replace("venom.", ""), None)
        if handler is None:
            return {"ok": False, "error": "tool_not_implemented", "tool": name}
        try:
            return handler(args)
        except Exception as exc:  # noqa: BLE001 - a tool must never kill the server
            return {"ok": False, "error": "tool_exception", "tool": name,
                    "message": str(exc)}

    # ----------------------------------------------------------- memory tools
    def _t_recall(self, args):
        query = args.get("query", "")
        r = self.store.recall(query)
        if r.status == "hit":
            return {"ok": True, **r.as_dict()}
        # v0.11.0: the injection path falls back to a semantic key match on
        # a paraphrase miss ("main language spoken in brazil" -> "language
        # of brazil"); the recall tool now does the same, so both paths
        # agree. The fallback calls store.recall on the matched key, so the
        # digest, TTL and tier logic all still apply to the result.
        if not str(query).strip():
            return {"ok": False, **r.as_dict()}
        if self._semantic is None:
            from venom.memory.semantic import HashingEmbedder, SemanticMemory
            self._semantic = SemanticMemory(self.store,
                                            embedder=HashingEmbedder())
        best = self._semantic.best_key(query, threshold=0.55)
        if best.get("found"):
            fb = self.store.recall(best["key"])
            if fb.status == "hit":
                out = {"ok": True, **fb.as_dict()}
                out["reason"] = "semantic_fallback"
                out["matched_key"] = best["key"]
                out["score"] = best.get("score")
                return out
        return {"ok": False, **r.as_dict()}

    def _t_remember(self, args):
        out = self.store.remember(args.get("key", ""), args.get("value", ""))
        # `persistent: true` means "also write it to the on-disk store". If
        # this store has no persist_path, say so rather than pretending.
        if args.get("persistent") and out.get("ok"):
            if getattr(self.store, "persist_path", None):
                out["persistent"] = True
                out["path"] = self.store.persist_path
            else:
                out["persistent"] = False
                out["note"] = ("this session has no persistent store configured; "
                               "the fact lives in memory only")
        return out

    def _t_time_now(self, args):
        return {"ok": True, "utc": datetime.now(timezone.utc).isoformat(),
                "note": "host has no clock; VENOM supplies the time"}

    def _t_chain(self, args):
        """Multi-step workflow runner (#89). Each step re-enters `call`, so
        every governance rule applies per step, including to the chain's own
        budget consumption."""
        from venom.tools.chain import run_chain
        return run_chain(args.get("steps"), self)

    def _t_forget(self, args):
        """The memory is not append-only - facts can be retracted."""
        out = self.store.delete(args.get("key", ""))
        return out

    def _t_search(self, args):
        """Token-overlap search over the memory keys (NOT semantic search)."""
        return self.store.search(
            args.get("query", ""),
            threshold=float(args.get("threshold", 0.5)),
            limit=int(args.get("limit", 5)),
        )

    def _t_health(self, args):
        """Full diagnostics, read-only. Every check reports its own status;
        nothing here is a guarantee, only the current measured state."""
        import importlib.util
        import os

        def dep(name):
            try:
                return importlib.util.find_spec(name) is not None
            except Exception:  # noqa: BLE001 - a broken install must not kill health
                return False

        persist = getattr(self.store, "persist_path", None)
        health = {
            "ok": True,
            "memory": self.store.stats(),
            "budget": self.budget.state(),
            "host": {
                "model_attached": self.model is not None,
                "probe_live": self.probe is not None and
                              bool(getattr(self.probe, "attached", False)),
                "dials_wired": self.dials is not None,
                "rollback_wired": self.rollback is not None,
                "taps_layers": len(self.taps or {}),
            },
            "persistence": {
                "path": persist,
                "file_exists": bool(persist) and os.path.exists(persist),
            },
            "dependencies": {"torch": dep("torch"),
                             "transformers": dep("transformers"),
                             "numpy": dep("numpy")},
        }
        return health

    def _t_explain(self, args):
        """Why did the last prompt look the way it did? Read-only.

        Degrades honestly when there is no injector wired (a host that calls
        tools itself has none - nothing was ever rewritten).
        """
        if self.injector is None:
            return {"ok": False, "error": "no_injector",
                    "note": ("this host was attached without the memory "
                             "injector, so no prompt was ever rewritten")}
        return self.injector.explain()

    def _t_compare(self, args):
        """Two candidate answers, verified against memory, side by side.

        The verdicts come from the same verify logic as venom.verify. When
        both answers get the same verdict, memory cannot separate them - that
        is reported, not papered over with a coin-flip winner.
        """
        a, b = (args.get("answer_a") or "").strip(), (args.get("answer_b") or "").strip()
        if not a or not b:
            return {"ok": False, "error": "empty_answer",
                    "note": "both answer_a and answer_b are required"}
        va = self._verify_one(a)
        vb = self._verify_one(b)
        out = {"ok": True, "answer_a": va, "answer_b": vb}
        if va["verdict"] == vb["verdict"]:
            out["verdict"] = "tied"
            out["note"] = (f"memory gives the same verdict ({va['verdict']}) "
                           "for both answers; it cannot separate them")
        elif va["verdict"] == "verified" and vb["verdict"] != "verified":
            out["verdict"] = "answer_a"
        elif vb["verdict"] == "verified" and va["verdict"] != "verified":
            out["verdict"] = "answer_b"
        else:
            out["verdict"] = "tied"
            out["note"] = ("neither answer is verified by memory; no winner "
                           "is invented")
        return out

    def _verify_one(self, answer: str) -> dict:
        """Verify one answer against every stored fact.

        A stored VALUE stated verbatim in the answer verifies it; a stored KEY
        the answer mentions WITHOUT stating the value contradicts it; anything
        else is unknown. The key-mentioned case can only be found for keys
        that survive word normalisation as substrings - a limitation shared
        with venom.verify, not a new one.
        """
        from venom.memory.store import norm
        ans = norm(answer)
        # v0.9.0: a recorded mistake repeated verbatim is the strongest
        # signal - check the negations before the verified values.
        for k, negs in self.store._negations.items():
            for n in negs:
                if norm(n["wrong_value"]) and norm(n["wrong_value"]) in ans:
                    return {"verdict": "contradicted", "key": k,
                            "repeated_mistake": n["wrong_value"],
                            "note": ("the answer repeats a value that was "
                                     "recorded as wrong for this key")}
        for k, rec in self.store._data.items():
            val = norm(rec["value"])
            if val and val in ans:
                return {"verdict": "verified", "key": k, "value": rec["value"]}
        for k, rec in self.store._data.items():
            if k in ans:
                return {"verdict": "contradicted", "key": k,
                        "stored_value": rec["value"]}
        return {"verdict": "unknown",
                "reason": "no stored fact is mentioned in the answer"}

    def _t_negate(self, args):
        """Record a mistake against a stored key (see MemoryStore.negate)."""
        return self.store.negate(args.get("key", ""),
                                 args.get("wrong_value", ""),
                                 note=str(args.get("note", "")))

    def _t_export(self, args):
        """Full memory dump, digests included. Read-only."""
        return {"ok": True, **self.store.export()}

    def _t_import(self, args):
        """Bulk import, validated per record (see MemoryStore.import_entries)."""
        return self.store.import_entries(args.get("records") or [],
                                         on_conflict=str(args.get("on_conflict",
                                                                  "skip")))

    def _t_config(self, args):
        """The layer's configuration, read-only.

        Tuning is deliberately NOT a tool call: a host that could edit its own
        guard rails would be grading its own homework. This only reports.
        """
        if self.config_fn is None:
            return {"ok": False, "error": "no_config",
                    "note": "this handler was built without a config source"}
        return {"ok": True, "config": self.config_fn()}

    def _t_stats(self, args):
        """Measured usage counters, read-only. No inference, no predictions."""
        if self.stats_fn is None:
            return {"ok": False, "error": "no_stats_source",
                    "note": "this handler was built without a runtime behind it"}
        return {"ok": True, **self.stats_fn()}

    def _t_logs(self, args):
        """The injector's recent interventions, oldest first. Read-only."""
        if self.injector is None:
            return {"ok": False, "error": "no_injector",
                    "note": ("this host was attached without the memory "
                             "injector, so there is no intervention history")}
        return self.injector.logs(limit=int(args.get("limit", 20)))

    def _t_verify(self, args):
        """Check an answer against stored memory.

        The verdict is one of:
          verified   - the stored fact is stated in the answer
          contradicted - the answer states a different value for the same key
          unknown    - nothing stored for that key (abstain, never guess)
        """
        answer = (args.get("answer") or "").strip()
        key = args.get("key")
        if not answer:
            return {"ok": False, "error": "empty_answer"}

        from venom.memory.store import norm
        ans = norm(answer)
        # v0.9.0: a recorded mistake repeated verbatim is the strongest
        # signal - it outranks the stored value, whichever key path we take.
        negation_hit = None
        if key:
            for n in self.store.negatives_for(key):
                if norm(n["wrong_value"]) and norm(n["wrong_value"]) in ans:
                    negation_hit = (self.store._k(key), n["wrong_value"])
                    break
        else:
            for k, negs in self.store._negations.items():
                for n in negs:
                    if norm(n["wrong_value"]) and norm(n["wrong_value"]) in ans:
                        negation_hit = (k, n["wrong_value"])
                        break
                if negation_hit:
                    break
        if negation_hit:
            return {"ok": True, "verdict": "contradicted",
                    "key": negation_hit[0], "repeated_mistake": negation_hit[1],
                    "note": ("the answer repeats a value that was recorded "
                             "as wrong for this key")}

        if not key:
            # look for any stored key mentioned in the answer
            mentioned = [k for k in self.store._data if k in ans]
            if not mentioned:
                return {"ok": True, "verdict": "unknown",
                        "reason": "no stored fact is mentioned in the answer"}
            key = mentioned[0]

        rec = self.store.recall(key)
        if rec.status != "hit":
            return {"ok": True, "verdict": "unknown", "reason": rec.reason, "key": rec.key}

        if norm(rec.value) and norm(rec.value) in norm(answer):
            return {"ok": True, "verdict": "verified", "key": rec.key,
                    "value": rec.value}
        return {"ok": True, "verdict": "contradicted", "key": rec.key,
                "stored_value": rec.value,
                "note": "the answer does not state the stored value"}

    # ----------------------------------------------------------- state tools
    def _t_snapshot(self, args):
        if self.rollback is None:
            from venom.verify.rollback import RollbackManager
            self.rollback = RollbackManager()
        state = {"dials": self.dials.state() if self.dials is not None else None,
                 "memory": {k: v["digest"] for k, v in self.store._data.items()}}
        sid = self.rollback.snapshot(state, args.get("tag", ""))
        return {"ok": True, "snapshot_id": sid,
                "snapshots": self.rollback.list_snapshots()}

    def _t_restore(self, args):
        if self.rollback is None:
            from venom.verify.rollback import RollbackManager
            self.rollback = RollbackManager()
        state = self.rollback.restore(args.get("snapshot_id"))
        if state is None:
            return {"ok": False, "error": "snapshot_not_found"}
        if self.dials is not None and state.get("dials"):
            self.dials.restore_state(state["dials"])
        return {"ok": True, "restored": state.get("dials") is not None,
                "snapshot_id": self.rollback.latest_id()}

    def _t_report(self, args):
        if self.report_fn is not None:
            return {"ok": True, "report": self.report_fn()}
        from venom.report.compiler import compile_all
        return {"ok": True, "report": compile_all({
            "memory_stats": self.store.stats(),
            "budget": self.budget.state(),
        })}

    # --------------------------------------------------------- self-read tools
    def _t_uncertainty(self, args):
        if self.probe is None:
            return {"ok": False, "error": "no_probe",
                    "note": "the host has no logits probe attached"}
        u = self.probe.last_uncertainty(k=int(args.get("k", 5)))
        if u is None:
            return {"ok": False, "error": "no_logits_captured",
                    "note": "run the host once before asking about uncertainty"}
        return {"ok": True, **u}

    def _t_check_myself(self, args):
        from venom.sensors.consensus import consensus
        out = consensus(self.taps, self.norm, self.lm_head, self.tokenizer,
                        top_k=int(args.get("k", 5)))
        return {"ok": "error" not in out, **out}

    def _t_why(self, args):
        from venom.sensors.attribution import why
        out = why(args.get("token", ""), self.taps, self.norm, self.lm_head,
                  self.tokenizer)
        return {"ok": "error" not in out, **out}

    def _t_where(self, args):
        from venom.sensors.attribution import where
        out = where(args.get("concept", ""), self.taps, self.norm, self.lm_head,
                    self.tokenizer)
        return {"ok": "error" not in out, **out}

    # ---------------------------------------------------- intervention tools
    def _t_dial(self, args):
        """Turn a dial on, or off.

        `apply: false` REMOVES the dial on that layer (the natural reading of
        "don't apply it"), which restores the host exactly.
        """
        if self.dials is None:
            return {"ok": False, "error": "no_dial_manager",
                    "note": "self-edit is not enabled for this host"}
        layer = int(args.get("layer", -1))
        if not bool(args.get("apply", True)):
            return self.dials.revert(layer)
        return self.dials.apply(layer, float(args.get("delta", 0.0)), True)

    def _t_audit(self, args):
        from venom.sensors.audit import audit
        out = audit(self.taps, float(args.get("threshold", 0.001)))
        return {"ok": "error" not in out, **out}

    # --------------------------------------------------------- surgery tools
    def _t_census(self, args):
        """Per-neuron activation census. Read-only."""
        if self.model is None or self.tokenizer is None:
            return {"ok": False, "error": "no_host_model",
                    "note": "the census needs the host model attached"}
        from venom.surgeon.census import census, dead_units
        prompts = list(args.get("prompts") or [])
        if not prompts:
            return {"ok": False, "error": "no_prompts"}
        cen = census(self.model, self.tokenizer, prompts,
                     pattern=args.get("pattern"),
                     ffn_only=bool(args.get("ffn_only", True)))
        if not cen.get("ok"):
            return {"ok": False, **cen}
        threshold = float(args.get("threshold", 0.0))
        dead = dead_units(cen, threshold)
        return {"ok": True,
                "samples": cen["samples"],
                "summary": cen["summary"],
                "dead_modules": {k: len(v) for k, v in dead.items()},
                "dead_units": dead,
                "caveat": cen["caveat"]}

    def _t_kill(self, args):
        """Kill dead neurons, then verify on a disjoint held-out set."""
        if self.model is None or self.tokenizer is None:
            return {"ok": False, "error": "no_host_model",
                    "note": "the kill path needs the host model attached"}
        from venom.surgeon.kill import kill_dead_neurons
        plan = list(args.get("plan_prompts") or [])
        held = list(args.get("heldout_prompts") or [])
        return kill_dead_neurons(
            self.model, self.tokenizer, plan, held,
            mode=str(args.get("mode", "zero")),
            threshold=float(args.get("threshold", 0.0)),
            drift_threshold=float(args.get("drift_threshold", 0.0)),
            write=self.write)

    def _t_write(self, args):
        """The full write surface."""
        if self.write is None:
            return {"ok": False, "error": "no_write_surface",
                    "note": "this host was attached without write access"}
        action = str(args.get("action", ""))
        if action == "describe":
            return {"ok": True, **self.write.describe()}
        if action == "journal":
            return {"ok": True, "journal": self.write.journal()}
        if action == "restore":
            return self.write.restore()
        target = args.get("target")
        if not target:
            return {"ok": False, "error": "no_target", "action": action}
        units = [int(u) for u in (args.get("units") or [])]
        if action == "zero_units":
            return self.write.zero_units(target, units)
        if action == "remove_units":
            return self.write.remove_units(target, units)
        if action == "set_weight":
            return self.write.set_weight(target, units, args.get("value"))
        if action == "set_attr":
            return self.write.set_attr(target, str(args.get("name", "")),
                                       args.get("value"))
        return {"ok": False, "error": "unknown_action", "action": action}

    def _t_prune(self, args):
        """Gated self-surgery.

        Requires a PruneManager and a verifier. The prune is applied, then
        the drift is measured on a held-out set; anything above the
        threshold restores the weights automatically.
        """
        if self.pruner is None:
            return {"ok": False, "error": "no_prune_manager",
                    "note": "self-surgery is not enabled for this host"}
        verifier = self.verifier
        if verifier is None:
            return {"ok": False, "error": "no_verifier",
                    "note": ("a prune is never accepted without a verifier that "
                             "measures the drift on a held-out set")}
        from venom.surgeon.prune import PrunePlan

        units = [int(u) for u in (args.get("units") or [])]
        if not units:
            return {"ok": False, "error": "no_units"}
        plan = PrunePlan(
            target_path=args.get("target_path", ""),
            layer_name="",
            unit_indices=units,
            total_units=units and max(units) + 1 or 0,
            fraction=0.0,
            reason="requested via venom.prune",
        )
        return self.pruner.prune_with_gate(plan, verifier)
