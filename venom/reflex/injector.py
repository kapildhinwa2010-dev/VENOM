"""Memory-context injection for hosts that cannot call tools themselves.

GPT-2 and similar models have no function-calling ability, so the only way to
give them memory is to rewrite the prompt. This module does that, and only
when the reflex actually fires.

v0.8.0: the rewrite is configurable - position (prefix, the tested default,
or suffix) and an optional caller-supplied template with {context} and
{prompt} slots. Both are FORMAT choices: nothing here claims one position or
phrasing is better for accuracy - that would need a benchmark, and none is
run here. Every decision is recorded in `history` for venom.logs.
"""
from __future__ import annotations

import time
from collections import deque

from venom.memory.store import MemoryStore
from venom.reflex.context_budget import ContextBudget
from venom.reflex.triggers import Reflex


class Injector:
    """Memory -> prompt rewrite.

    Guard rail (v0.1.2): a stored key that is too short or too generic is not
    allowed to trigger an injection. Memory-Induced Tool-Drift (arXiv 2605.24941)
    shows that irrelevant memories shift tool-call parameters (degradation
    0.38-0.83 vs 0.05-0.12 for neutral memories), so "the key appears somewhere
    in the prompt" is not sufficient evidence of relevance.
    """

    def __init__(self, store: MemoryStore, reflex: Reflex | None = None, max_entries: int = 3,
                 min_key_words: int = 2, min_key_chars: int = 6,
                 max_injections_per_window: int = 0, injection_window: int = 10,
                 inject_only_uncertain: bool = False,
                 context_budget: ContextBudget | None = None,
                 position: str = "prefix", template: str | None = None):
        self.store = store
        self.reflex = reflex or Reflex(store)
        self.max_entries = max_entries
        self.min_key_words = min_key_words
        self.min_key_chars = min_key_chars
        # v0.7.0: rate limiting. 0 = unlimited (the old behaviour). A window
        # of the last `injection_window` prompts may contain at most
        # `max_injections_per_window` injections - a runaway reflex that
        # rewrites every prompt is exactly the failure mode the neutral-memory
        # control exists to catch, so it is now a config choice, not a fate.
        self.max_injections_per_window = max(int(max_injections_per_window), 0)
        self.injection_window = max(int(injection_window), 1)
        self._window: deque = deque(maxlen=self.injection_window)
        self.rate_limited = 0
        # v0.7.0: inject only when the host is uncertain. When True, a caller
        # that reports the host as confident (or that cannot report at all)
        # gets no injection - the memory is served as a tool instead.
        self.inject_only_uncertain = bool(inject_only_uncertain)
        # v0.7.1: context window budget (#24). Characters are an approximation
        # of tokens, not a tokenizer - see context_budget.py for the caveat.
        self.context_budget = context_budget
        # v0.8.0: where the context goes, and in what phrasing.
        if position not in ("prefix", "suffix"):
            raise ValueError("position must be 'prefix' or 'suffix'")
        self.position = position
        self.template = template
        if template is not None and ("{context}" not in template
                                     or "{prompt}" not in template):
            raise ValueError("template must contain {context} and {prompt}")
        # v0.8.0: intervention history for venom.logs (#84). The last 50
        # decisions, oldest first; the full trail is venom.explain's job.
        self.history: deque = deque(maxlen=50)
        # v0.7.1: the last action, for venom.explain (#77). Everything the
        # injector did is reported, including the decisions NOT to act.
        self.last_action: dict | None = None
        self.rejected_confident = 0
        self.injections = 0
        self.abstains = 0
        self.rejected_generic = 0

    def explain(self) -> dict:
        """Why did the last prompt look the way it did? (#77)

        Returns the injector's last decision verbatim - including a decision
        not to act - plus the running stats. Before the first prompt there is
        nothing to explain, and that is reported as such.
        """
        if self.last_action is None:
            return {"ok": False, "error": "nothing_yet",
                    "note": "no prompt has passed through the injector yet"}
        return {"ok": True, "last_action": dict(self.last_action),
                "stats": {"injections": self.injections,
                          "abstains": self.abstains,
                          "rejected_generic": self.rejected_generic,
                          "rejected_confident": self.rejected_confident,
                          "rate_limited": self.rate_limited}}

    def _is_specific_enough(self, key: str) -> bool:
        """Reject keys too generic to be evidence of relevance."""
        words = key.split()
        if len(words) >= self.min_key_words:
            return True
        return len(key) >= self.min_key_chars

    def _rate_limited(self) -> bool:
        """True when the injection count in the sliding window is at its cap."""
        if not self.max_injections_per_window:
            return False
        return sum(self._window) >= self.max_injections_per_window

    def maybe_inject(self, prompt: str, auto_recall: bool = True,
                     uncertain: bool | None = None) -> dict:
        result = self._maybe_inject(prompt, auto_recall, uncertain)
        self.last_action = dict(result)
        self.history.append({"ts": round(time.time(), 3),
                             "reason": result.get("reason", ""),
                             "changed": result.get("changed", False),
                             "n_recalls": len(result.get("recalls", [])),
                             "trigger": (result.get("triggers") or [{}])[0]
                                        .get("reason", "none")})
        return result

    def logs(self, limit: int = 20) -> dict:
        """The recent interventions, oldest first (#84).

        What it is: the injector's own record of what it did to recent
        prompts. What it is NOT: a system log - anything that happened
        before this process (or outside the injector) is not in here.
        """
        limit = max(int(limit), 0)
        return {"ok": True, "events": list(self.history)[-limit:],
                "total": len(self.history)}

    def _maybe_inject(self, prompt: str, auto_recall: bool,
                      uncertain: bool | None) -> dict:
        if self.inject_only_uncertain and uncertain is not True:
            if uncertain is False:
                self.rejected_confident += 1
            return {
                "original": prompt, "injected": prompt, "changed": False,
                "recalls": [],
                "reason": "host_confident" if uncertain is False
                          else "uncertainty_unavailable",
            }

        # v0.7.1: the full ranked trigger list (priority queue, #22). The
        # winner drives the reason string; memory hits ranked lower still
        # contribute their recalls below.
        ranked = self.reflex.triggers(prompt)
        trigger = ranked[0] if ranked else self.reflex.decide(prompt)
        if not trigger.fire:
            self._window.append(0)
            return {
                "original": prompt, "injected": prompt, "changed": False,
                "recalls": [], "reason": "no_trigger",
                "triggers": [t.__dict__ for t in ranked],
            }
        if self._rate_limited():
            self._window.append(0)
            self.rate_limited += 1
            return {
                "original": prompt, "injected": prompt, "changed": False,
                "recalls": [], "reason": "rate_limited",
                "triggers": [t.__dict__ for t in ranked],
            }

        recalls = []
        if auto_recall:
            # v0.1.2: collect EVERY matching key, not just the first one.
            # `decide()` stops at the first hit, so the multi-hit branch and
            # `max_entries` were unreachable dead code.
            for key in self.reflex.matching_keys(prompt):
                if not self._is_specific_enough(key):
                    self.rejected_generic += 1
                    continue
                recalls.append(self.store.recall(key))
            # v0.10.0: the semantic fallback fired with a specific key -
            # recall it like any other trigger key. The recall keeps its key
            # visible, so a wrong-key fire is inspectable, not silent.
            if not recalls and trigger.reason == "semantic_hit" and trigger.key:
                if not self._is_specific_enough(trigger.key):
                    self.rejected_generic += 1
                else:
                    recalls.append(self.store.recall(trigger.key))
        hits = [r for r in recalls if r.status == "hit"]
        self.abstains += sum(1 for r in recalls if r.status == "abstain")

        if not hits:
            reason = "no_trigger" if not trigger.fire else f"trigger_{trigger.reason}_no_hit"
            if trigger.fire and self.rejected_generic and not recalls:
                reason = "key_too_generic"
            return {
                "original": prompt, "injected": prompt, "changed": False,
                "recalls": [r.as_dict() for r in recalls],
                "reason": reason,
                "triggers": [t.__dict__ for t in ranked],
            }

        # v0.7.1: context window budget (#24). `matching_keys` yields longest
        # first, so the tail of `hits` is the lowest-priority evidence; drop
        # from the tail until the RENDERED prompt fits - the budget sees the
        # actual output of the configured position/template, not a guessed
        # prefix. If even one recall cannot fit, inject nothing - truncating
        # the QUESTION is worse than losing the memory.
        dropped = 0
        if self.context_budget is not None:
            usable = list(hits[: self.max_entries])
            while usable:
                rendered = self._render(
                    " ; ".join(h.value for h in usable), prompt)
                if self.context_budget.fits(rendered, ""):
                    break
                usable.pop()
                dropped += 1
            if not usable:
                self.context_budget.note_drop(dropped)
                return {
                    "original": prompt, "injected": prompt, "changed": False,
                    "recalls": [r.as_dict() for r in recalls],
                    "reason": "context_budget_exhausted",
                    "triggers": [t.__dict__ for t in ranked],
                }
            hits = usable
            self.context_budget.note_drop(dropped)

        # The single-line format is the contract shared with
        # `venom/bench/correction_bench.py` (and with `MockHost`): everything
        # between "CONTEXT:" and the first "|" is the context.
        # v0.9.0: a fact with recorded negations carries its mistakes with it
        # ("mistake-driven reflex") - the warning rides in the same context
        # line, because a fact that arrives without its known-wrong answers
        # invites the same mistake again.
        def _render_hit(h):
            negs = getattr(h, "negatives", None) or []
            if not negs:
                return h.value
            wrong = "; ".join(n["wrong_value"] for n in negs)
            return f"{h.value} [WRONG, do not say: {wrong}]"

        if len(hits) == 1:
            context = _render_hit(hits[0])
        else:
            context = " ; ".join(_render_hit(h)
                                 for h in hits[: self.max_entries])

        self.injections += 1
        self._window.append(1)
        result = {
            "original": prompt,
            "injected": self._render(context, prompt),
            "changed": True,
            "recalls": [r.as_dict() for r in recalls],
            "reason": f"injected_{len(hits)}_via_{trigger.reason}",
            "triggers": [t.__dict__ for t in ranked],
        }
        if dropped:
            result["dropped_for_budget"] = dropped
        return result

    def _render(self, context: str, prompt: str) -> str:
        """The configured rewrite. Default = the bench-format prefix."""
        if self.template is not None:
            return self.template.format(context=context, prompt=prompt)
        if self.position == "suffix":
            return f"{prompt} | CONTEXT: {context}"
        return f"CONTEXT: {context} | " + prompt

    def as_prompt_fn(self):
        """Adapter for `venom.bench.correction_bench.run_bench`.

        v0.1.2: `run_bench` expects `venom_fn(prompt) -> prompt`, but
        `maybe_inject` returns a dict. Without this adapter the end-to-end
        pipeline could not run at all - the bench test used a hand-written
        lambda instead of the real injection format.
        """
        def inject(prompt: str) -> str:
            return self.maybe_inject(prompt)["injected"]
        return inject

    def stats(self) -> dict:
        return {
            "injections": self.injections,
            "abstains": self.abstains,
            "rejected_generic": self.rejected_generic,
            "rejected_confident": self.rejected_confident,
            "rate_limited": self.rate_limited,
            "window": {"size": self.injection_window,
                       "max_injections": self.max_injections_per_window or None},
            "context_budget": self.context_budget.state()
                               if self.context_budget is not None else None,
            "store": self.store.stats(),
        }
