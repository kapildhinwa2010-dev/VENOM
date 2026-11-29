"""Tests for the v0.7.1 Phase-B features.

One feature at a time, each with its honest limits:

  memory    causal chains (caller-declared links), content-addressable
            recall (exact-value digest match), fact confidence + source,
            eviction policy plugins (tier/lru/fifo/lfu/ttl + registered),
            TTL expiry, checksum-verified persistence (detection only)
  reflex    trigger priority queue, context window budget (characters,
            not tokens), venom.explain's last-action record
  tools     venom.explain, venom.compare, plugin tool registration
  sensors   layer-wise entropy heatmap, hidden-state norm anomaly detection
  surgeon   attention-head layout + zero/restore (GPT2-style blocks)
  infra     loopback-only REST server
"""
import json
import time
import threading
import urllib.request

import pytest

from venom.memory.store import MemoryStore, register_eviction_policy


def _store_with(key, value, **kw):
    s = MemoryStore(**kw)
    s.remember(key, value)
    return s


# ------------------------------------------------------------------ chains
def test_link_and_chain_walk_multi_hop():
    s = MemoryStore()
    s.remember("cat", "animal")
    s.remember("animal", "living thing")
    s.remember("living thing", "made of cells")
    assert s.link("cat", "animal")["ok"] is True
    assert s.link("animal", "living thing")["ok"] is True
    out = s.chain("cat")
    assert out["ok"] is True
    assert [h["value"] for h in out["hops"]] == \
        ["animal", "living thing", "made of cells"]
    assert out["truncated"] is False


def test_link_refuses_facts_it_does_not_hold():
    s = _store_with("cat", "animal")
    out = s.link("cat", "dog")
    assert out["ok"] is False and out["error"] == "key_not_stored"
    assert s.chain("dog")["ok"] is False


def test_chain_cuts_a_cycle():
    s = MemoryStore()
    for k in ("a", "b"):
        s.remember(k, k)
    s.link("a", "b")
    s.link("b", "a")
    out = s.chain("a", max_hops=10)
    assert out["ok"] is True
    assert len(out["hops"]) == 2          # a -> b, then the cycle is cut


def test_chain_respects_max_hops_and_reports_truncation():
    s = MemoryStore()
    for k in ("a", "b", "c", "d"):
        s.remember(k, k)
    s.link("a", "b")
    s.link("b", "c")
    s.link("c", "d")
    out = s.chain("a", max_hops=2)
    assert len(out["hops"]) == 2 and out["truncated"] is True
    assert s.chain("a", max_hops=0)["error"] == "bad_max_hops"


# --------------------------------------------------------- content recall
def test_content_recall_finds_a_fact_by_its_value():
    s = MemoryStore()
    s.remember("capital of france", "Paris")
    rec = s.recall_content("Paris")
    assert rec.status == "hit" and rec.key == "capital of france"
    assert rec.reason == "content"


def test_content_recall_misses_a_paraphrase_and_says_nothing_else():
    s = _store_with("capital of france", "Paris")
    assert s.recall_content("paris").status == "abstain"   # case matters
    assert s.recall_content("City of Light").status == "abstain"
    assert s.recall_content("").reason == "empty_value"


# ------------------------------------------------- confidence and source
def test_remember_stores_confidence_and_source_and_recall_returns_them():
    s = MemoryStore()
    s.remember("hubble", "telescope", confidence=0.7, source="user")
    rec = s.recall("hubble")
    assert rec.status == "hit"
    assert rec.confidence == 0.7 and rec.source == "user"


def test_remember_rejects_confidence_outside_0_1():
    s = MemoryStore()
    assert s.remember("k", "v", confidence=1.5)["reason"] == "bad_confidence"
    assert s.remember("k", "v", confidence="high")["reason"] == "bad_confidence"
    assert s.remember("k", "v", confidence=0.0)["ok"] is True   # 0 is honest


# --------------------------------------------------------------- policies
def test_unknown_policy_fails_at_construction():
    with pytest.raises(ValueError):
        MemoryStore(policy="least_chaos")


def test_lru_evicts_the_least_recently_used():
    s = MemoryStore(capacity=2, policy="lru")
    s.remember("a", "1")
    s.remember("b", "2")
    s.recall("a")                     # touch a; b is now the LRU victim
    s.remember("c", "3")
    assert s.has("a") and s.has("c") and not s.has("b")


def test_fifo_evicts_the_first_written_even_after_a_recall():
    s = MemoryStore(capacity=2, policy="fifo")
    s.remember("a", "1")
    s.remember("b", "2")
    s.recall("a")                     # a recall must NOT save a from fifo
    s.remember("c", "3")
    assert not s.has("a") and s.has("b") and s.has("c")


def test_lfu_evicts_the_least_hit_entry():
    s = MemoryStore(capacity=2, policy="lfu")
    s.remember("a", "1")
    s.remember("b", "2")
    s.recall("a")
    s.recall("a")                     # a has 2 hits, b has 0
    s.remember("c", "3")
    assert s.has("a") and not s.has("b") and s.has("c")


def test_ttl_policy_evicts_expired_entries_first():
    s = MemoryStore(capacity=3, policy="ttl")
    s.remember("temp", "1", ttl_s=0.05)
    s.remember("keep1", "2")
    s.remember("keep2", "3")
    time.sleep(0.1)
    s.remember("four", "4")           # over capacity: the expired one dies
    assert not s.has("temp")
    assert s.has("keep1") and s.has("keep2") and s.has("four")
    assert s.evictions == 1


def test_recall_of_an_expired_entry_abstains_and_removes_it():
    s = MemoryStore()
    s.remember("temp", "1", ttl_s=0.05)
    time.sleep(0.1)
    rec = s.recall("temp")
    assert rec.status == "abstain" and rec.reason == "expired"
    assert not s.has("temp")
    assert s.expired == 1


def test_registered_custom_policy_is_used_and_can_fail_safely():
    def coldest(data):
        cold = [k for k, v in data.items() if v.get("tier") == "cold"]
        return cold[0] if cold else None

    def broken(data):
        raise RuntimeError("no policy survives contact with production")

    assert register_eviction_policy("coldest", coldest)["ok"] is True
    assert register_eviction_policy("tier", coldest)["error"] == "reserved_name"
    assert register_eviction_policy("", coldest)["ok"] is False
    s = MemoryStore(capacity=2, policy="coldest")
    s.remember("hot", "1", tier="hot")
    s.remember("cold", "2", tier="cold")
    s.remember("more", "3")
    assert not s.has("cold") and s.has("hot") and s.has("more")

    register_eviction_policy("broken", broken)
    s2 = MemoryStore(capacity=1, policy="broken")
    s2.remember("a", "1")
    s2.remember("b", "2")             # broken policy -> LRU fallback, no raise
    assert not s2.has("a") and s2.has("b")


# ------------------------------------------------------------- persistence
def test_persistence_round_trips_the_new_fields_and_chains():
    import tempfile
    import os

    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        s = MemoryStore(persist_path=path)
        s.remember("hubble", "telescope", confidence=0.7, source="user",
                   tier="warm")
        s.remember("einstein", "physicist")
        s.link("hubble", "einstein")
        s2 = MemoryStore(persist_path=path)
        # the persisted tier is intact BEFORE any hit promotes it
        assert s2._data["hubble"]["tier"] == "warm"
        rec = s2.recall("hubble")
        assert rec.status == "hit"
        assert rec.confidence == 0.7 and rec.source == "user"
        assert rec.tier == "hot"          # warm + one hit -> promoted
        # the chain walk starts with the anchor fact itself
        hops = s2.chain("hubble")["hops"]
        assert [h["value"] for h in hops] == ["telescope", "physicist"]
        assert s2.stats()["chains"] == 1
    finally:
        os.unlink(path)


def test_a_tampered_persistence_file_is_quarantined_not_partially_loaded():
    import tempfile
    import os

    fd, path = tempfile.mkstemp(suffix=".json")
    os.close(fd)
    try:
        s = MemoryStore(persist_path=path)
        s.remember("a", "1")
        s.remember("b", "2")
        blob = json.load(open(path))
        blob["memory"][0]["value"] = "TAMPERED"
        json.dump(blob, open(path, "w"))
        s2 = MemoryStore(persist_path=path)
        assert s2.quarantined is True
        assert s2.stats()["slots"] == 0       # nothing was loaded
        assert s2.recall("a").status == "abstain"
    finally:
        os.unlink(path)


# ------------------------------------------------------------------ reflex
def _injector_with(keys, **kw):
    from venom.reflex.injector import Injector
    from venom.reflex.triggers import Reflex

    s = MemoryStore(**kw.pop("store_kw", {}))
    for k, v in keys:
        s.remember(k, v)
    return Injector(s, reflex=Reflex(s), **kw)


def test_trigger_priority_puts_memory_hit_above_low_margin():
    from venom.reflex.triggers import Reflex

    r = Reflex(_store_with("capital of france", "Paris"))
    ranked = r.triggers("capital of france", top1=0.01, top2=0.9)
    assert [t.reason for t in ranked] == ["memory_hit", "low_margin"]
    assert ranked[0].priority > ranked[1].priority
    assert r.decide("capital of france", 0.01, 0.9).reason == "memory_hit"


def test_custom_priorities_can_flip_the_ranking():
    from venom.reflex.triggers import Reflex

    r = Reflex(_store_with("capital of france", "Paris"),
               priorities={"low_margin": 9})
    ranked = r.triggers("capital of france", top1=0.01, top2=0.9)
    assert ranked[0].reason == "low_margin"


def test_context_budget_drops_the_lowest_priority_recall_first():
    # matching_keys yields longest-first, so the tail of `hits` is the
    # lowest-priority recall; the budget drops from the tail.
    inj = _injector_with([("capital of france", "Paris"),
                          ("capital of italy", "Rome" * 30)])
    from venom.reflex.context_budget import ContextBudget
    inj.context_budget = ContextBudget(max_chars=80)
    out = inj.maybe_inject("capital of france and capital of italy?")
    assert out["changed"] is True
    assert out["dropped_for_budget"] == 1
    assert "Paris" in out["injected"] and "Rome" not in out["injected"]
    assert inj.context_budget.dropped_total == 1


def test_context_budget_never_truncates_the_question():
    inj = _injector_with([("capital of france", "Paris" * 200)])
    from venom.reflex.context_budget import ContextBudget
    inj.context_budget = ContextBudget(max_chars=50)
    out = inj.maybe_inject("capital of france?")
    assert out["changed"] is False
    assert out["reason"] == "context_budget_exhausted"
    assert out["injected"] == "capital of france?"


def test_explain_records_the_last_action_including_no_ops():
    inj = _injector_with([("capital of france", "Paris")])
    assert inj.explain()["error"] == "nothing_yet"
    inj.maybe_inject("capital of france?")
    out = inj.explain()
    assert out["ok"] is True
    assert out["last_action"]["changed"] is True
    assert out["last_action"]["triggers"][0]["reason"] == "memory_hit"
    inj.maybe_inject("what is the weather")
    assert inj.explain()["last_action"]["reason"] == "no_trigger"


def test_trigger_list_survives_the_rate_limiter():
    inj = _injector_with([("capital of france", "Paris")],
                         max_injections_per_window=1, injection_window=5)
    first = inj.maybe_inject("capital of france?")
    assert first["changed"] is True
    second = inj.maybe_inject("capital of france?")
    assert second["reason"] == "rate_limited"
    assert second["triggers"][0]["reason"] == "memory_hit"


# ------------------------------------------------------------------- tools
def test_explain_and_compare_are_in_the_tool_surface():
    from venom.tools.schema import ALL_TOOLS

    names = [t["name"] for t in ALL_TOOLS]
    assert "venom.explain" in names and "venom.compare" in names


def test_compare_side_by_side_verdicts():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers

    h = ToolHandlers(_store_with("capital of france", "Paris"), Budget())
    out = h.call("venom.compare", {"answer_a": "Paris is the capital",
                                   "answer_b": "Lyon is the capital of france"})
    assert out["ok"] is True and out["verdict"] == "answer_a"
    assert out["answer_a"]["verdict"] == "verified"
    assert out["answer_b"]["verdict"] == "contradicted"

    tied = h.call("venom.compare", {"answer_a": "Paris", "answer_b": "Paris!"})
    assert tied["verdict"] == "tied"
    both_unknown = h.call("venom.compare", {"answer_a": "xyz",
                                            "answer_b": "abc"})
    assert both_unknown["verdict"] == "tied"
    assert "cannot separate" in both_unknown["note"] or \
        "no winner" in both_unknown["note"]
    assert h.call("venom.compare", {"answer_a": "", "answer_b": "b"})["ok"] \
        is False


def test_explain_tool_degrades_without_an_injector():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers

    h = ToolHandlers(MemoryStore(), Budget())
    out = h.call("venom.explain", {})
    assert out["ok"] is False and out["error"] == "no_injector"


def test_explain_tool_reports_the_injectors_last_decision():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers

    inj = _injector_with([("capital of france", "Paris")])
    inj.maybe_inject("capital of france?")
    h = ToolHandlers(_store_with("capital of france", "Paris"), Budget(),
                     injector=inj)
    out = h.call("venom.explain", {})
    assert out["ok"] is True and out["last_action"]["changed"] is True


# ----------------------------------------------------------------- plugins
def test_plugin_tools_register_call_and_cannot_shadow_builtins():
    from venom.tools.plugins import PluginRegistry

    reg = PluginRegistry()
    out = reg.register_tool(
        "acme.echo", "Echo back", {"text": {"type": "string"}}, ["text"],
        fn=lambda args: {"ok": True, "echo": args.get("text")})
    assert out["ok"] is True
    assert reg.call("acme.echo", {"text": "hi"})["echo"] == "hi"
    assert reg.call("acme.nothing", {}) is None
    assert reg.register_tool("venom.recall", "shadow",
                             fn=lambda a: {})["error"] == "shadows_builtin"
    assert reg.register_tool("acme.dup", "dup",
                             fn=lambda a: {})["ok"] is True
    assert reg.register_tool("acme.dup", "again",
                             fn=lambda a: {})["error"] == "already_registered"
    assert reg.register_tool("acme.nofn", "no fn")["error"] == \
        "handler_required"
    bad = reg.register_tool("acme.bad", "bad", fn=lambda a: 1 / 0)
    assert reg.call("acme.bad", {})["error"] == "plugin_exception"
    assert bad["ok"] is True
    reg.register_tool("acme.wrong_type", "w", fn=lambda a: "not a dict")
    assert reg.call("acme.wrong_type", {})["error"] == "plugin_bad_return"
    assert reg.unregister_tool("acme.echo")["ok"] is True
    assert reg.unregister_tool("acme.echo")["ok"] is False


def test_plugin_tools_pay_the_budget_and_show_in_unknown_tool():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers
    from venom.tools.plugins import PluginRegistry

    reg = PluginRegistry()
    reg.register_tool("acme.ping", "ping", fn=lambda a: {"ok": True})
    h = ToolHandlers(MemoryStore(), Budget(max_calls=1), plugins=reg)
    assert h.call("acme.ping", {})["ok"] is True
    assert h.call("acme.ping", {})["error"] == "budget_exhausted"

    h2 = ToolHandlers(MemoryStore(), Budget(), plugins=reg)
    out = h2.call("no.such.tool", {})
    assert "acme.ping" in out["available"]


def test_runtime_wires_plugins_and_the_context_budget():
    from venom.core.runtime import VenomConfig, VenomRuntime
    from venom.tools.plugins import PluginRegistry

    rt = VenomRuntime(VenomConfig(context_budget_chars=500))
    assert rt.injector.context_budget is not None
    assert rt.injector.context_budget.max_chars == 500

    reg = PluginRegistry()
    reg.register_tool("acme.ping", "ping", fn=lambda a: {"ok": True})
    rt.bind_host(plugins=reg)
    assert rt.call_tool("acme.ping", {})["ok"] is True


# ----------------------------------------------------------------- sensors
def _taps(n_layer=2, n_head=2, n_embd=16):
    torch = pytest.importorskip("torch")
    from transformers import GPT2Config, GPT2LMHeadModel

    model = GPT2LMHeadModel(GPT2Config(
        n_layer=n_layer, n_head=n_head, n_embd=n_embd, vocab_size=64,
        n_positions=32, n_inner=32)).eval()
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        out = model(ids, output_hidden_states=True)
    taps = {f"layer_{i}": hs for i, hs in enumerate(out.hidden_states[1:])}
    return model, taps


class _Tok:
    pad_token = "<pad>"
    eos_token = "<eos>"

    def __call__(self, text, return_tensors="pt"):
        torch = pytest.importorskip("torch")
        ids = [(abs(hash(t)) % 30) + 1 for t in text.split()][:6] or [1]
        return {"input_ids": torch.tensor([ids], dtype=torch.long)}


def test_entropy_heatmap_measures_every_captured_layer():
    model, taps = _taps()
    from venom.sensors.heatmap import entropy_heatmap

    out = entropy_heatmap(taps, model.transformer.ln_f, model.lm_head,
                          _Tok())
    assert out["ok"] is True
    assert len(out["layers"]) == 2
    assert all(0.0 <= r["entropy"] for r in out["layers"])
    assert len(out["heatmap"].strip().splitlines()) == 2
    assert out["entropy"]["max"] >= out["entropy"]["min"]


def test_entropy_heatmap_degrades_without_taps():
    from venom.sensors.heatmap import entropy_heatmap

    out = entropy_heatmap({}, None, None, _Tok())
    assert "error" in out and "caveat" in out


def test_anomaly_detector_flags_a_statistical_outlier_layer():
    # with n layers, |z| is bounded by (n-1)/sqrt(n), so a 3-layer toy model
    # can only exceed a threshold of 1.0 - and only when one layer really is
    # an outlier. That bound is the detector being honest, not weak.
    model, taps = _taps(n_layer=3)
    from venom.sensors.anomaly import detect_layer_anomalies

    out = detect_layer_anomalies(taps, threshold=1.0)
    assert out["ok"] is True and len(out["layers"]) == 3
    taps["layer_2"] = taps["layer_2"] * 50.0
    out = detect_layer_anomalies(taps, threshold=1.0)
    assert any(a["layer"] == 2 and a["direction"] == "high"
               for a in out["anomalies"])


def test_anomaly_detector_degrades_and_handles_a_constant_signal():
    from venom.sensors.anomaly import detect_layer_anomalies

    assert "error" in detect_layer_anomalies({}, threshold=2.5)
    torch = pytest.importorskip("torch")
    taps = {f"layer_{i}": torch.ones(4) for i in range(4)}
    out = detect_layer_anomalies(taps, threshold=2.5)
    assert out["ok"] is True and out["anomalies"] == []
    assert "no z-score" in out["note"]


# ----------------------------------------------------------------- surgeon
def test_head_layout_reports_every_head():
    model, _ = _taps()
    from venom.surgeon.heads import head_layout

    out = head_layout(model, layer=0)
    assert out["ok"] is True
    assert out["n_head"] == 2 and out["head_dim"] == 8
    assert [h["head"] for h in out["heads"]] == [0, 1]
    assert out["note"].startswith("weight norms are STRUCTURAL")


def test_zero_heads_changes_logits_and_restore_heads_returns_them():
    torch = pytest.importorskip("torch")
    model, _ = _taps()
    from venom.surgeon.heads import restore_heads, zero_heads

    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        before = model(ids).logits.clone()

    out = zero_heads(model, 0, [0])
    assert out["ok"] is True and out["zeroed"] == [0]
    with torch.no_grad():
        after = model(ids).logits
    assert not torch.allclose(before, after)

    back = restore_heads(model, 0, out["backup"])
    assert back["ok"] is True
    with torch.no_grad():
        again = model(ids).logits
    assert torch.allclose(before, again, atol=1e-5)


def test_head_surgery_validates_its_arguments():
    model, _ = _taps()
    from venom.surgeon.heads import head_layout, zero_heads

    assert head_layout(model, layer=99)["error"] == "layer_out_of_range"
    assert zero_heads(model, 0, [7])["error"] == "head_out_of_range"
    assert zero_heads(model, 0, [])["ok"] is True   # nothing selected, no-op


# -------------------------------------------------------------------- rest
def test_rest_server_serves_tools_on_loopback_only():
    pytest.importorskip("torch")  # venom.shell.rest pulls in shell/__init__ -> discovery
    from venom.shell.rest import serve

    with pytest.raises(ValueError):
        serve(host="0.0.0.0", port=0)

    s = _store_with("capital of france", "Paris")
    server = serve(store=s, host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        base = f"http://127.0.0.1:{port}"
        with urllib.request.urlopen(f"{base}/health") as r:
            health = json.load(r)
        assert health["ok"] is True and health["memory"]["slots"] == 1

        with urllib.request.urlopen(f"{base}/tools") as r:
            tools = json.load(r)
        assert "venom.recall" in tools["tools"]

        req = urllib.request.Request(
            f"{base}/tool",
            data=json.dumps({"name": "venom.recall",
                             "args": {"query": "capital of france"}}).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req) as r:
            out = json.load(r)
        assert out["ok"] is True and out["value"] == "Paris"

        try:
            urllib.request.urlopen(f"{base}/nope")
            raised = False
        except urllib.error.HTTPError as e:
            raised = e.code == 404
        assert raised

        bad = urllib.request.Request(
            f"{base}/tool", data=b"not json",
            headers={"Content-Type": "application/json"})
        try:
            urllib.request.urlopen(bad)
            raised = False
        except urllib.error.HTTPError as e:
            raised = e.code == 400
        assert raised
    finally:
        server.shutdown()
        server.server_close()
