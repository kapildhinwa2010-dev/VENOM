"""Context window budget for prompt injection (#24 of the 100-feature plan).

The injector prepends memory context to the prompt. A host model has a finite
context window, and an unconstrained prefix can push the actual question out
of it - a memory layer that destroys the question is worse than no memory.

What it does: caps the COMBINED length of (prefix + prompt) in characters,
dropping the lowest-priority recalls first until it fits.

What it is NOT: a tokenizer. Characters are an approximation of tokens, and
the ratio differs per model and per script. The budget is a conservative
upper bound the caller picks; nothing here claims token-exact accounting.
"""
from __future__ import annotations


class ContextBudget:
    """A character-level cap on (injected prefix + prompt)."""

    def __init__(self, max_chars: int):
        if int(max_chars) < 1:
            raise ValueError("max_chars must be >= 1")
        self.max_chars = int(max_chars)
        self.dropped_total = 0

    def fits(self, prefix: str, prompt: str) -> bool:
        return len(prefix) + len(prompt) <= self.max_chars

    def note_drop(self, count: int = 1) -> None:
        self.dropped_total += count

    def state(self) -> dict:
        return {"max_chars": self.max_chars, "dropped_total": self.dropped_total,
                "unit": "characters_approx_tokens"}
