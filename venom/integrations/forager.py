"""Knowledge integration: RULE-FORAGER.

RULE-FORAGER redisovers rules from facts alone - no teacher, no labels.
Given atoms (subject, relation, object) it hunts for inverse-relation pairs
and shared-filler patterns, and keeps a rule only when stating it once costs
fewer bits than the atoms it covers (a toy MDL principle).

What it does NOT prove: that a mined rule is true, or that a rule VENOM has
not been told should ever be asserted as a fact. The output is a report over
the atoms supplied - candidate structure, not knowledge.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from venom.integrations._base import guard, ok, require

SOURCE_RULE_FORAGER = "RULE-FORAGER"


def forager_available() -> bool:
    """Is the RULE-FORAGER sibling importable?"""
    from venom.integrations._loader import load
    return load("rule_forager") is not None


def forager_run(atoms: Optional[Sequence[Sequence[Any]]] = None,
                min_support: int = 3) -> Dict[str, Any]:
    """Mine rules from ``atoms`` - a sequence of (subject, relation, object).

    What it does: calls RULE-FORAGER's own ``forage`` on the atoms given
    (a small demo knowledge base when none are supplied) and returns its
    report: the inverse rules and shared-filler rules whose MDL saving is
    positive at the requested support.

    What it does NOT prove: that the mined rules hold outside these atoms,
    or that they should be written into VENOM's memory. A rule is a
    compression observation over the supplied facts, nothing more.
    """
    def _run():
        module, failure = require("rule_forager", SOURCE_RULE_FORAGER)
        if failure is not None:
            return failure
        supplied = None
        if atoms is not None:
            supplied = [tuple(a) for a in atoms]
            if not all(len(a) == 3 for a in supplied):
                return fail_shape(supplied)
        report = module.forage(supplied if supplied is not None else module.demo_kb(),
                               min_support=min_support)
        return ok(
            SOURCE_RULE_FORAGER,
            n_atoms=report.get("n_atoms"),
            inverse_rules=report.get("inverse_rules", []),
            shared_filler_rules=report.get("shared_filler_rules", []),
            min_support=min_support,
            note=(
                "Mined rules are patterns in the atoms supplied. They are "
                "candidate structure, not verified facts, and are not "
                "written into VENOM's memory by this call."
            ),
        )
    return guard(SOURCE_RULE_FORAGER, _run)


def forager_from_keys(pairs: Iterable[Tuple[str, str]], min_support: int = 3,
                      relation: str = "means") -> Dict[str, Any]:
    """Mine rules over VENOM-style (key, value) memory entries.

    Each (key, value) pair becomes the atom (key, relation, value), so a
    memory store full of "capital of france -> Paris" style entries can be
    scanned for inverse and shared-filler structure.

    What it does NOT prove: that keys and values form real relations. The
    single fixed relation makes inverse mining vacuous by construction;
    only the shared-filler half is informative over such atoms.
    """
    def _run():
        module, failure = require("rule_forager", SOURCE_RULE_FORAGER)
        if failure is not None:
            return failure
        atom_list: List[Tuple[str, str, str]] = [
            (str(k), relation, str(v)) for k, v in pairs
        ]
        if not atom_list:
            return ok(SOURCE_RULE_FORAGER, n_atoms=0, inverse_rules=[],
                      shared_filler_rules=[], min_support=min_support,
                      note="no memory entries supplied")
        report = module.forage(atom_list, min_support=min_support)
        return ok(
            SOURCE_RULE_FORAGER,
            n_atoms=report.get("n_atoms"),
            inverse_rules=report.get("inverse_rules", []),
            shared_filler_rules=report.get("shared_filler_rules", []),
            min_support=min_support,
            relation=relation,
            note=(
                "All atoms share one fixed relation, so inverse mining "
                "cannot fire; only the shared-filler half is informative "
                "over (key, value) memory entries."
            ),
        )
    return guard(SOURCE_RULE_FORAGER, _run)


def fail_shape(atoms: List[Tuple[Any, ...]]) -> Dict[str, Any]:
    """A failure payload for atoms that are not (subject, relation, object)."""
    from venom.integrations._base import fail
    bad = [a for a in atoms if len(a) != 3][:3]
    return fail(SOURCE_RULE_FORAGER,
                "every atom must be (subject, relation, object); bad: {}".format(bad))
