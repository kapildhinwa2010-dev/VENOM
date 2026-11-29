"""Tests for the v0.8.0 Phase-C features.

One feature at a time, each with its honest limits:

  memory    bulk export/import (#9), exact-value dedup (#10), audit trail
            (#14), structural validation (#15), objective-only gc (#17)
  tools     venom.export / venom.import / venom.config / venom.stats /
            venom.logs, read-only permission mode (#87), per-tool caps (#88)
  reflex    injection position (#25), custom templates (#29),
            intervention history (#84)
  sensors   token confidence timeline (#40)
  surgeon   Conv1D -> Linear conversion (#72)
"""
import json
import time

import pytest

from venom.memory.store import MemoryStore


# ------------------------------------------------------------ export/import
def test_export_includes_everything_and_import_restores_it():
    s = MemoryStore(session_id="s1")
    s.remember("hubble", "telescope", confidence=0.7, source="user",
               tier="warm")
    s.remember("einstein", "physicist")
    s.link("hubble", "einstein")
    dump = s.export()
    assert dump["memory"][0]["key"] == "einstein" or \
        {m["key"] for m in dump["memory"]} == {"hubble", "einstein"}
    assert dump["chains"] == {"hubble": "einstein"}

    s2 = MemoryStore(session_id="s2")
    out = s2.import_entries(dump["memory"])
    assert out["ok"] is True and out["imported"] == 2
    rec = s2.recall("hubble")
    assert rec.status == "hit" and rec.confidence == 0.7
    assert rec.source == "user"          # not "import": restore keeps metadata
    s2.link("hubble", "einstein")
    assert s2.chain("hubble")["hops"][0]["value"] == "telescope"


def test_import_rejects_malformed_records_and_reports_them():
    s = MemoryStore()
    out = s.import_entries([
        {"key": "a", "value": "1"},
        {"key": "", "value": "2"},
        {"key": "no value"},
        "not even a dict",
        {"key": "b", "value": "2"},
    ])
    assert out["ok"] is True and out["imported"] == 2
    assert len(out["rejected"]) == 3
    assert all(r["reason"] == "malformed_record" for r in out["rejected"])
    assert s.has("a") and s.has("b")


def test_import_conflict_policy_is_explicit():
    s = MemoryStore()
    s.remember("k", "original")
    out = s.import_entries([{"key": "k", "value": "imported"}],
                           on_conflict="skip")
    assert out["skipped"] == 1 and s.recall("k").value == "original"
    out = s.import_entries([{"key": "k", "value": "imported"}],
                           on_conflict="overwrite")
    assert out["imported"] == 1 and s.recall("k").value == "imported"
    assert s.import_entries([], on_conflict="clobber")["error"] == \
        "bad_on_conflict"


def test_imported_digests_are_kept_so_tamper_detection_survives():
    s = MemoryStore()
    rec = s.export()["memory"]
    assert rec == []
    s.remember("k", "v")
    dump = s.export()["memory"]
    dump[0]["value"] = "TAMPERED"        # tamper the dump, keep the digest
    s2 = MemoryStore()
    s2.import_entries(dump, on_conflict="overwrite")
    assert s2.recall("k").reason == "digest_mismatch"


# ------------------------------------------------------------------- dedup
def test_deduplicate_merges_only_exactly_equal_values():
    s = MemoryStore()
    s.remember("k1", "Paris")
    s.remember("k2", "Paris")
    s.remember("k3", "paris")            # different digest: case matters
    out = s.deduplicate()
    assert out["n_merged"] == 1
    assert out["merged"] == [{"removed": "k2", "kept": "k1", "value": "Paris"}]
    assert s.has("k1") and not s.has("k2") and s.has("k3")


def test_dedup_reports_what_it_removed_but_claims_no_synonyms():
    s = MemoryStore()
    s.remember("france", "Paris")
    s.remember("capital", "Paris")
    s.link("france", "capital")
    out = s.deduplicate()
    assert out["merged"][0]["kept"] == "france"
    # the chain endpoint is gone now - validate() and gc() see it honestly
    problems = s.validate()["problems"]
    assert any(p["problem"] == "dangling_link" for p in problems)
    assert s.gc()["dangling_links_removed"] == 1


# ------------------------------------------------------------- audit trail
def test_audit_trail_records_every_write_and_says_its_scope():
    s = MemoryStore()
    s.remember("a", "1")
    s.remember("b", "2", tier="cold")
    s.delete("a")
    s.link("b", "b")
    out = s.audit_trail()
    assert [e["op"] for e in out["events"]] == \
        ["remember", "remember", "delete", "link"]
    assert out["events"][0]["session"] == "default"
    assert "not persisted" in out["scope"]
    assert s.audit_trail(limit=1)["events"] == [out["events"][-1]]


# ---------------------------------------------------------------- validate
def test_validate_reports_problems_individually():
    s = MemoryStore()
    s.remember("ok", "fine")
    s.remember("ghost", "gone", tier="cold")
    s.corrupt_for_test("ok", "TAMPERED")
    out = s.validate()
    assert out["ok"] is True and out["checked"] == 2
    assert {p["key"] for p in out["problems"]} == {"ok"}
    assert out["problems"][0]["problem"] == "digest_mismatch"


# ---------------------------------------------------------------------- gc
def test_gc_removes_only_objective_garbage():
    s = MemoryStore()
    s.remember("temp", "1", ttl_s=0.05)
    s.remember("keep", "2", tier="cold")     # cold but NOT garbage
    time.sleep(0.1)
    out = s.gc()
    assert out["expired_removed"] == 1
    assert not s.has("temp") and s.has("keep")


# ------------------------------------------------- tools + tool governance
def test_new_memory_and_info_tools_exist():
    from venom.tools.schema import ALL_TOOLS

    names = [t["name"] for t in ALL_TOOLS]
    for t in ("venom.export", "venom.import", "venom.config", "venom.stats",
              "venom.logs"):
        assert t in names


def test_export_import_tools_round_trip_through_the_handler():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers

    h = ToolHandlers(MemoryStore(), Budget())
    h.call("venom.remember", {"key": "k", "value": "v"})
    dump = h.call("venom.export", {})
    assert dump["ok"] is True and dump["memory"][0]["key"] == "k"

    h2 = ToolHandlers(MemoryStore(), Budget())
    out = h2.call("venom.import", {"records": dump["memory"]})
    assert out["imported"] == 1
    assert h2.call("venom.recall", {"query": "k"})["value"] == "v"


def test_config_and_stats_tools_degrade_then_work_when_wired():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers

    h = ToolHandlers(MemoryStore(), Budget())
    assert h.call("venom.config", {})["error"] == "no_config"
    assert h.call("venom.stats", {})["error"] == "no_stats_source"

    from venom.core.runtime import VenomConfig, VenomRuntime

    rt = VenomRuntime(VenomConfig())
    h2 = rt.handlers()
    out = h2.call("venom.config", {})
    assert out["ok"] is True and out["config"]["memory_capacity"] == 1024
    st = h2.call("venom.stats", {})
    assert st["ok"] is True and "answers" in st and "uptime_s" in st


def test_logs_tool_reports_the_injectors_history():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers

    rt_store = MemoryStore()
    rt_store.remember("capital of france", "Paris")
    from venom.reflex.injector import Injector

    inj = Injector(rt_store)
    inj.maybe_inject("capital of france?")
    inj.maybe_inject("weather?")
    h = ToolHandlers(rt_store, Budget(), injector=inj)
    out = h.call("venom.logs", {})
    assert out["ok"] is True and out["total"] == 2
    assert out["events"][0]["changed"] is True
    assert out["events"][1]["changed"] is False
    assert h.call("venom.logs", {"limit": 1})["events"] == [out["events"][1]]


def test_read_only_mode_blocks_every_write_tool():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers

    h = ToolHandlers(MemoryStore(), Budget(), allow_write=False)
    for tool, args in (("venom.remember", {"key": "k", "value": "v"}),
                       ("venom.forget", {"key": "k"}),
                       ("venom.import", {"records": []}),
                       ("venom.write", {"action": "describe"})):
        out = h.call(tool, args)
        assert out["ok"] is False and out["error"] == "read_only", tool
    # reads still work (this store is empty, so the recall abstains -
    # the point is that it is not refused as read_only)
    out = h.call("venom.recall", {"query": "k"})
    assert out.get("error") != "read_only" and out["status"] == "abstain"
    # a refused write must not consume the budget
    assert h.budget.used == 1   # only the recall consumed one


def test_per_tool_caps_are_enforced_and_reported():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers

    h = ToolHandlers(MemoryStore(), Budget(max_calls=99),
                     tool_caps={"venom.remember": 2})
    assert h.call("venom.remember", {"key": "a", "value": "1"})["ok"] is True
    assert h.call("venom.remember", {"key": "b", "value": "2"})["ok"] is True
    out = h.call("venom.remember", {"key": "c", "value": "3"})
    assert out["error"] == "tool_cap_reached" and out["used"] == 2
    # a cap on one tool does not touch the others
    assert h.call("venom.recall", {"query": "a"})["ok"] is True
    assert h.call("venom.remember", {"key": "c", "value": "3"})["error"] == \
        "tool_cap_reached"


def test_runtime_wires_read_only_and_caps_from_config():
    from venom.core.runtime import VenomConfig, VenomRuntime

    store = MemoryStore()
    store.remember("k", "v")
    rt = VenomRuntime(VenomConfig(read_only_tools=True,
                                  tool_caps={"venom.recall": 1}), store=store)
    h = rt.handlers()
    assert h.call("venom.remember", {"key": "k", "value": "v"})["error"] == \
        "read_only"
    assert h.call("venom.recall", {"query": "k"})["ok"] is True
    assert h.call("venom.recall", {"query": "k"})["error"] == "tool_cap_reached"


# ------------------------------------------------------- reflex position
def _injector_with(keys, **kw):
    from venom.reflex.injector import Injector
    from venom.reflex.triggers import Reflex

    s = MemoryStore()
    for k, v in keys:
        s.remember(k, v)
    return Injector(s, reflex=Reflex(s), **kw)


def test_injection_position_suffix_keeps_the_question_first():
    from venom.reflex.injector import Injector

    inj = _injector_with([("capital of france", "Paris")], position="suffix")
    out = inj.maybe_inject("capital of france?")
    assert out["changed"] is True
    assert out["injected"] == "capital of france? | CONTEXT: Paris"
    with pytest.raises(ValueError):
        Injector(MemoryStore(), position="inline")


def test_custom_template_renders_both_slots():
    from venom.reflex.injector import Injector

    inj = _injector_with([("capital of france", "Paris")],
                         template="Facts: {context}\nQ: {prompt}")
    out = inj.maybe_inject("capital of france?")
    assert out["injected"] == "Facts: Paris\nQ: capital of france?"
    with pytest.raises(ValueError):
        Injector(MemoryStore(), template="no slots here")


def test_budget_sees_the_rendered_output_not_a_guessed_prefix():
    from venom.reflex.context_budget import ContextBudget

    # suffix renders LONGER than prefix (prompt repeated); the budget must
    # account for the configured format, not assume the prefix layout
    inj = _injector_with([("capital of france", "Paris" * 20)],
                         position="suffix", context_budget=ContextBudget(60))
    out = inj.maybe_inject("capital of france?")
    assert out["reason"] == "context_budget_exhausted"

    inj2 = _injector_with([("capital of france", "Paris")],
                          position="suffix", context_budget=ContextBudget(60))
    out2 = inj2.maybe_inject("capital of france?")
    assert out2["changed"] is True and len(out2["injected"]) <= 60


# ------------------------------------------------------------------ sensors
def test_confidence_timeline_measures_every_position():
    torch = pytest.importorskip("torch")
    from transformers import GPT2Config, GPT2LMHeadModel

    from venom.sensors.timeline import confidence_timeline

    model = GPT2LMHeadModel(GPT2Config(
        n_layer=1, n_head=1, n_embd=16, vocab_size=64,
        n_positions=32, n_inner=32)).eval()

    class Tok:
        def __call__(self, text, return_tensors="pt"):
            ids = [(abs(hash(t)) % 30) + 1 for t in text.split()]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        def decode(self, ids):
            return f"<{list(ids)[0] if hasattr(ids, '__iter__') else ids}>"

    out = confidence_timeline(model, Tok(), "a b c d")
    assert out["ok"] is True and out["n_positions"] == 3
    for p in out["positions"]:
        assert 0.0 <= p["margin"] and 0.0 <= p["entropy"]
    assert "caveat" in out and "NOT word-importance" in out["caveat"]

    assert confidence_timeline(model, Tok(), "")["error"] == "empty_text"
    single = confidence_timeline(model, Tok(), "x")
    assert single["error"] == "need_at_least_2_tokens"


# ------------------------------------------------------------------ surgeon
def test_conv1d_to_linear_is_bit_identical():
    torch = pytest.importorskip("torch")
    from transformers import GPT2Config, GPT2LMHeadModel

    from venom.surgeon.convert import to_linear

    model = GPT2LMHeadModel(GPT2Config(
        n_layer=1, n_head=1, n_embd=16, vocab_size=64,
        n_positions=32, n_inner=32)).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        before = model(ids).logits.clone()

    out = to_linear(model)
    assert out["ok"] is True and out["n_converted"] == 4   # attn c_attn+c_proj, mlp c_fc+c_proj
    assert all("c_attn" in n or "c_proj" in n or "c_fc" in n
               for n in out["converted"])
    with torch.no_grad():
        after = model(ids).logits
    assert torch.equal(before, after)

    # a second pass finds nothing left to convert
    assert to_linear(model)["n_converted"] == 0


# --------------------------------------------------------------- json round
def test_export_is_json_clean():
    s = MemoryStore()
    s.remember("k", "v", ttl_s=10)
    json.dumps(s.export())            # must not raise on floats/None
