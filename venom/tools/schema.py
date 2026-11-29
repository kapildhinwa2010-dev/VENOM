"""MCP tool schemas.

Tier 1 = works with open-weight hosts (everything).
Tier 2 = API-only hosts get memory + verify only.

v0.3.0 - the full P0-P5 tool set from the plan's TABLE 4, plus the state
control tools the plan assumed but never specified (forget / snapshot /
restore / report).

    Tier 1 tools  venom.recall, venom.remember, venom.time_now,
                  venom.uncertainty, venom.check_myself, venom.verify,
                  venom.why, venom.where, venom.dial, venom.audit,
                  venom.prune, venom.census, venom.kill, venom.write,
                  venom.forget, venom.snapshot, venom.restore, venom.report
    Tier 2 tools  venom.recall, venom.remember, venom.time_now,
                  venom.verify, venom.forget

v0.7.1 adds venom.explain (why the reflex rewrote the last prompt) and
venom.compare (verify two candidate answers against memory, side by side).

v0.13.0 adds venom.chain: a multi-step workflow runner over the existing
tools; each step still pays the budget and obeys every governance rule.
"""
from __future__ import annotations

def _tool(name: str, description: str, properties: dict, required=None) -> dict:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required or [],
        },
    }


P0_TOOLS = [
    _tool("venom.recall",
          "Exact lookup of a stored fact. Abstains instead of guessing.",
          {"query": {"type": "string"}}, ["query"]),
    _tool("venom.remember",
          "Store a key/value fact in the session memory.",
          {"key": {"type": "string"}, "value": {"type": "string"},
           "persistent": {"type": "boolean", "default": False}}, ["key", "value"]),
    _tool("venom.time_now",
          "Current UTC time (host models have no clock).", {}),
    _tool("venom.search",
          "Token-overlap search over the memory keys, for when the exact key "
          "is unknown. Word overlap, NOT embeddings - every result carries "
          "its score so the caller judges the cut.",
          {"query": {"type": "string"},
           "threshold": {"type": "number", "default": 0.5},
           "limit": {"type": "integer", "default": 5}},
          ["query"]),
    _tool("venom.explain",
          "Why did the last prompt look the way it did? Returns the injector's "
          "last decision - triggers that fired (ranked), recalls, whether and "
          "why the prompt was rewritten - plus running injection stats. "
          "Read-only.", {}),
    _tool("venom.negate",
          "Record that a value is WRONG for a stored key (mistake-driven "
          "reflex). The next recall of that key warns against repeating it, "
          "and venom.verify flags answers that repeat the mistake.",
          {"key": {"type": "string"}, "wrong_value": {"type": "string"},
           "note": {"type": "string"}}, ["key", "wrong_value"]),
    _tool("venom.export",
          "Dump the full memory (keys, values, digests, metadata, chains) as "
          "a JSON-ready dict. The digests travel with the facts, so a "
          "re-import restores tamper-detection too.", {}),
    _tool("venom.import",
          "Bulk-import memory records (as produced by venom.export). Each "
          "record is validated individually and failures are reported, not "
          "silently skipped.",
          {"records": {"type": "array", "items": {"type": "object"}},
           "on_conflict": {"type": "string", "enum": ["skip", "overwrite"],
                           "default": "skip"}},
          ["records"]),
    _tool("venom.config",
          "The layer's current configuration, read-only. Tuning is a config-" 
          "file or constructor concern, not a tool call a host can slip in.", {}),
    _tool("venom.stats",
          "Usage analytics: answers, injections, tool calls, budget events, "
          "uptime. Measured counters only - nothing inferred.", {}),
    _tool("venom.logs",
          "The injector's recent interventions (rewrites AND no-ops), oldest "
          "first. Session scope: what happened in other processes is not here.",
          {"limit": {"type": "integer", "default": 20}}),
    _tool("venom.compare",
          "Check two candidate answers against stored memory, side by side. "
          "Each answer is verified independently (verified / contradicted / "
          "unknown); no winner is invented when memory cannot separate them.",
          {"answer_a": {"type": "string"}, "answer_b": {"type": "string"}},
          ["answer_a", "answer_b"]),
    _tool("venom.health",
          "Full diagnostics: memory health, call budget, persistence status, "
          "which sensors are live, and which optional dependencies exist. "
          "Read-only.", {}),
]

# --- Tier 1: self-read tools (need access to the host's internals) --------
SELF_READ_TOOLS = [
    _tool("venom.uncertainty",
          "How uncertain is the host about its last token? Returns entropy, margin, "
          "confidence and an is_uncertain flag.",
          {"k": {"type": "integer", "default": 5}}),
    _tool("venom.check_myself",
          "Layer-wise consensus: how many layers' logit lens agree with the final "
          "top-1 token. High agreement = the decision was broadly supported.",
          {"k": {"type": "integer", "default": 5}}),
    _tool("venom.why",
          "Why did the host pick this token? Per-layer logit-lens trajectory of a "
          "target token, and the layer where it overtook the competitor.",
          {"token": {"type": "string"}}, ["token"]),
    _tool("venom.where",
          "Where does the host carry this information? Per-layer logit-lens ranking "
          "of a concept across the network.",
          {"concept": {"type": "string"}}, ["concept"]),
]

# --- Tier 1: intervention tools -------------------------------------------
INTERVENTION_TOOLS = [
    _tool("venom.dial",
          "Adjust a bounded self-edit dial (layer scaling). Every dial is "
          "snapshot-backed and auto-rolls-back if drift exceeds the threshold.",
          {"layer": {"type": "integer"},
           "delta": {"type": "number"},
           "apply": {"type": "boolean", "default": True}},
          ["layer", "delta"]),
    _tool("venom.audit",
          "Report-only health check of the host: dead neurons, redundant layers, "
          "compressible layers. Never modifies weights.",
          {"threshold": {"type": "number", "default": 0.001}}),
    _tool("venom.prune",
          "Gated self-surgery. Zeroes dead units, then verifies the drift on a "
          "held-out set; if the drift is not within the threshold the weights "
          "are restored automatically. Requires an explicit opt-in.",
          {"target_path": {"type": "string"},
           "units": {"type": "array", "items": {"type": "integer"}},
           "threshold": {"type": "number", "default": 0.001}},
          ["target_path", "units"]),
]

# --- Tier 1: surgery tools (the full write surface) ----------------------
SURGERY_TOOLS = [
    _tool("venom.census",
          "Per-neuron activation census of the host: for every FFN unit, how many "
          "prompts made it fire. Separates exactly-dead units from rarely-active "
          "ones. Read-only.",
          {"prompts": {"type": "array", "items": {"type": "string"}},
           "pattern": {"type": "string"},
           "ffn_only": {"type": "boolean", "default": True}},
          ["prompts"]),
    _tool("venom.kill",
          "Kill dead neurons in the host. Calibrates on one prompt set, removes the "
          "units, then measures the drift on a DISJOINT held-out set and rolls back "
          "if the drift is over the threshold. mode='zero' keeps the shape; "
          "mode='remove' shrinks the tensors (a real shape rewrite).",
          {"plan_prompts": {"type": "array", "items": {"type": "string"}},
           "heldout_prompts": {"type": "array", "items": {"type": "string"}},
           "mode": {"type": "string", "enum": ["zero", "remove"], "default": "zero"},
           "threshold": {"type": "number", "default": 0.0},
           "drift_threshold": {"type": "number", "default": 0.0}},
          ["plan_prompts", "heldout_prompts"]),
    _tool("venom.write",
          "The full write surface: change anything in the host model. Every "
          "mutation is journaled and snapshotted, and can be rolled back.",
          {"action": {"type": "string",
                      "enum": ["describe", "journal", "zero_units", "remove_units",
                               "set_weight", "set_attr", "restore"]},
           "target": {"type": "string"},
           "units": {"type": "array", "items": {"type": "integer"}},
           "value": {}},
          ["action"]),
]

# --- Tier 1 + Tier 2: verification and memory state -----------------------
STATE_TOOLS = [
    _tool("venom.verify",
          "Check an answer against stored memory. Returns verified / unverified / "
          "abstain and never guesses.",
          {"answer": {"type": "string"}, "key": {"type": "string"}}, ["answer"]),
    _tool("venom.forget",
          "Delete a stored fact (the memory is not append-only).",
          {"key": {"type": "string"}}, ["key"]),
    _tool("venom.snapshot",
          "Take a rollback snapshot of the host state. Returns a snapshot id.",
          {"tag": {"type": "string", "default": ""}}),
    _tool("venom.restore",
          "Restore a previous snapshot by id, or the latest one if no id is given.",
          {"snapshot_id": {"type": "string"}}),
    _tool("venom.report",
          "A one-line human-readable report of the layer's current state.",
          {}),
]

# --- v0.13.0: tool chaining (#89) -----------------------------------------
CHAIN_TOOLS = [
    _tool("venom.chain",
          "Run a multi-step tool workflow in one call. Each step calls one "
          "VENOM tool; string args may reference earlier results as "
          "'{step_name}'. Every step pays the budget and obeys caps and "
          "read-only mode exactly as a direct call would. Chains do not "
          "nest.",
          {"steps": {"type": "array", "items": {"type": "object",
           "properties": {"call": {"type": "string"},
                          "args": {"type": "object"},
                          "as": {"type": "string"},
                          "continue": {"type": "boolean",
                                       "default": False}},
           "required": ["call"]}}},
          ["steps"]),
]

# The full Tier-1 surface.
ALL_TOOLS = (P0_TOOLS + SELF_READ_TOOLS + INTERVENTION_TOOLS
             + SURGERY_TOOLS + STATE_TOOLS + CHAIN_TOOLS)

#: The names a plugin tool is forbidden to shadow (see tools/plugins.py).
KNOWN_BUILTINS = frozenset(t["name"] for t in ALL_TOOLS)

# Tier-2 surface (API-only hosts: no access to the host's internals).
TIER2_TOOLS = [
    t for t in ALL_TOOLS
    if t["name"] in ("venom.recall", "venom.remember", "venom.time_now",
                     "venom.verify", "venom.forget", "venom.snapshot",
                     "venom.restore", "venom.report", "venom.export",
                     "venom.import")
]

LATER_TOOLS = [
    "venom.uncertainty", "venom.check_myself", "venom.verify",
    "venom.why", "venom.where", "venom.dial", "venom.audit",
]


def tool_names(tools=None) -> list:
    return [t["name"] for t in (tools or P0_TOOLS)]
