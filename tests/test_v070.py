"""Tests for the v0.7.0 Phase-A features.

Phase A, as built (one feature at a time, each with its honest limits):

  memory    tiers (eviction priority + promotion on hit), timestamps,
            namespace isolation, token-overlap search with a threshold
  reflex    adaptive margin threshold (measured, percentile-based),
            injection rate limiting, uncertainty-gated injection
  tools     venom.search, venom.health
  config    VenomConfig.from_toml (tomllib / tomli)
  surgery   held-out auto-split, pre-flight safety check
  sibling   DenseTap adapter (real repo, real invariant)

The plan's HierarchicalMemory / TemporalMemory / ECC-Memory repos are
template stubs (identical dummy MLPs) - their features are implemented
natively here instead of imported, and the tests document that choice.
"""
import sys

import pytest

from venom.memory.store import MemoryStore


# ------------------------------------------------------------------ tiers
def test_tier_rejects_an_unknown_tier():
    s = MemoryStore()
    out = s.remember("k", "v", tier="volcanic")
    assert out["ok"] is False and out["reason"] == "bad_tier"


def test_cold_entries_are_evicted_before_hot():
    s = MemoryStore(capacity=3)
    s.remember("hot one", "1", tier="hot")
    s.remember("hot two", "2", tier="hot")
    s.remember("cold one", "3", tier="cold")
    s.remember("hot three", "4", tier="hot")   # over capacity: cold goes first
    assert s.has("hot one") and s.has("hot two") and s.has("hot three")
    assert not s.has("cold one")
    assert s.evictions == 1


def test_recall_promotes_one_tier_per_hit():
    s = MemoryStore()
    s.remember("k", "v", tier="cold")
    assert s.recall("k").tier == "warm"
    assert s.recall("k").tier == "hot"
    assert s.recall("k").tier == "hot"          # hot is the ceiling


# --------------------------------------------------------------- temporal
def test_recall_reports_age():
    s = MemoryStore()
    s.remember("k", "v")
    rec = s.recall("k")
    assert rec.status == "hit"
    assert rec.age_s is not None and rec.age_s < 5.0


def test_stats_report_tiers_and_oldest_age():
    s = MemoryStore()
    s.remember("a", "1", tier="warm")
    s.remember("b", "2", tier="cold")
    st = s.stats()
    assert st["tiers"] == {"hot": 0, "warm": 1, "cold": 1}
    assert st["oldest_age_s"] is not None and st["oldest_age_s"] >= 0


def test_persisted_entries_keep_their_timestamp(tmp_path):
    path = str(tmp_path / "mem.json")
    s = MemoryStore(persist_path=path)
    s.remember("k", "v")
    s2 = MemoryStore(persist_path=path)
    assert s2.recall("k").status == "hit"
    assert s2.stats()["oldest_age_s"] is not None


# -------------------------------------------------------------- namespace
def test_namespaces_are_isolated():
    a = MemoryStore(namespace="user1")
    b = MemoryStore(namespace="user2")
    a.remember("capital of france", "Paris")
    assert a.has("capital of france")
    assert not b.has("capital of france")
    assert b.recall("capital of france").reason == "not_found"


def test_no_namespace_is_the_old_behaviour():
    s = MemoryStore()
    s.remember("k", "v")
    assert s.recall("k").status == "hit"
    assert s.stats()["namespace"] is None


def test_namespaced_persistence_does_not_leak(tmp_path):
    path = str(tmp_path / "mem.json")
    MemoryStore(persist_path=path, namespace="user1").remember("k", "secret")
    other = MemoryStore(persist_path=path, namespace="user2")
    assert other.recall("k").status == "abstain"
    same = MemoryStore(persist_path=path, namespace="user1")
    assert same.recall("k").status == "hit"


# ----------------------------------------------------------------- search
def test_search_finds_token_overlap_with_scores():
    s = MemoryStore()
    s.remember("capital of france", "Paris")
    s.remember("capital of italy", "Rome")
    s.remember("author of hamlet", "Shakespeare")
    out = s.search("what is the capital of france")
    assert out["ok"] is True
    assert out["results"], "an exact key must surface"
    assert out["results"][0]["key"] == "capital of france"
    assert out["results"][0]["score"] == 1.0
    assert all("score" in r and "tier" in r for r in out["results"])


def test_search_threshold_gates_weak_matches():
    s = MemoryStore()
    s.remember("capital of france", "Paris")
    out = s.search("photosynthesis", threshold=0.5)
    assert out["ok"] is True and out["results"] == []


def test_search_rejects_bad_input():
    s = MemoryStore()
    assert s.search("")["ok"] is False
    assert s.search("x", threshold=0.0)["ok"] is False
    assert s.search("x", threshold=1.5)["ok"] is False


# ------------------------------------------------------- injection limits
def _store_with(key, value="V"):
    s = MemoryStore()
    s.remember(key, value)
    return s


def test_injection_rate_limit_blocks_after_the_cap():
    from venom.reflex.injector import Injector

    inj = Injector(_store_with("capital of france", "Paris"),
                   max_injections_per_window=1, injection_window=3)
    r1 = inj.maybe_inject("what is the capital of france?")
    assert r1["changed"] is True
    # the injection occupies its window slot: the next two prompts stay clean
    r2 = inj.maybe_inject("what is the capital of france?")
    assert r2["changed"] is False and r2["reason"] == "rate_limited"
    assert inj.stats()["rate_limited"] == 1
    r3 = inj.maybe_inject("no memory here at all")
    assert r3["changed"] is False
    r4 = inj.maybe_inject("what is the capital of france?")
    assert r4["changed"] is False and r4["reason"] == "rate_limited"
    r5 = inj.maybe_inject("what is the capital of france?")  # r1 slid out
    assert r5["changed"] is True


def test_unlimited_is_the_default():
    from venom.reflex.injector import Injector

    inj = Injector(_store_with("capital of france", "Paris"))
    for _ in range(5):
        assert inj.maybe_inject("what is the capital of france?")["changed"]


def test_injection_gated_on_measured_uncertainty():
    from venom.reflex.injector import Injector

    inj = Injector(_store_with("capital of france", "Paris"),
                   inject_only_uncertain=True)
    conf = inj.maybe_inject("what is the capital of france?", uncertain=False)
    assert conf["changed"] is False and conf["reason"] == "host_confident"
    uncer = inj.maybe_inject("what is the capital of france?", uncertain=True)
    assert uncer["changed"] is True
    unk = inj.maybe_inject("what is the capital of france?", uncertain=None)
    assert unk["changed"] is False and unk["reason"] == "uncertainty_unavailable"


# ------------------------------------------------------- adaptive margin
def test_calibrated_threshold_needs_enough_margins():
    from venom.reflex.triggers import Reflex

    out = Reflex.calibrated_threshold([0.1, 0.2, 0.3])
    assert out["ok"] is False and out["error"] == "need_at_least_8_margins"


def test_calibrated_threshold_percentile_is_honest():
    from venom.reflex.triggers import Reflex

    margins = [float(i) for i in range(100)]          # 0.0 .. 99.0
    out = Reflex.calibrated_threshold(margins, percentile=25)
    assert out["ok"] is True
    assert out["suggested_threshold"] == pytest.approx(24.75, abs=0.3)
    assert out["min"] == 0.0 and out["max"] == 99.0


def test_reflex_threshold_can_be_replaced_by_a_measured_one():
    from venom.reflex.triggers import Reflex

    r = Reflex(_store_with("capital of france", "Paris"))
    out = r.set_margin_threshold(0.42)
    assert out["ok"] is True and r.margin_threshold == 0.42
    assert r.set_margin_threshold(5.0)["ok"] is False


def test_calibrate_measures_a_real_tiny_model():
    torch = pytest.importorskip("torch")
    from transformers import GPT2Config, GPT2LMHeadModel

    from venom.reflex.calibrate import calibrate

    model = GPT2LMHeadModel(GPT2Config(
        n_layer=1, n_head=1, n_embd=16, vocab_size=64,
        n_positions=32, n_inner=32)).eval()

    class Tok:
        pad_token = "<pad>"
        eos_token = "<eos>"

        def __call__(self, text, return_tensors="pt"):
            ids = [(abs(hash(t)) % 30) + 1 for t in text.split()][:6] or [1]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    out = calibrate(model, Tok(), ["a b c", "d e f", "g h"] * 4)
    assert out["ok"] is True
    assert out["measurement"]["n_ok"] == 12
    assert out["verdict"]["ok"] is True


# --------------------------------------------------------- config from toml
def _toml_module():
    if sys.version_info >= (3, 11):
        return pytest.importorskip("tomllib")
    return pytest.importorskip("tomli")


def test_config_from_toml_roundtrip(tmp_path):
    _toml_module()
    from venom.core.runtime import VenomConfig

    path = tmp_path / "venom.toml"
    path.write_text(
        "[venom]\nmemory_capacity = 64\nmax_calls = 7\n"
        'namespace = "tenant-a"\nmax_injections_per_window = 2\n'
        "inject_only_uncertain = true\n")
    cfg = VenomConfig.from_toml(str(path))
    assert cfg.memory_capacity == 64
    assert cfg.max_calls == 7
    assert cfg.namespace == "tenant-a"
    assert cfg.max_injections_per_window == 2
    assert cfg.inject_only_uncertain is True


def test_config_from_toml_rejects_unknown_keys(tmp_path):
    _toml_module()
    from venom.core.runtime import VenomConfig

    path = tmp_path / "venom.toml"
    path.write_text("[venom]\nmemory_capacitty = 64\n")
    with pytest.raises(ValueError, match="unknown config keys"):
        VenomConfig.from_toml(str(path))


def test_namespaced_config_flows_into_the_store():
    from venom.core.runtime import VenomConfig, VenomRuntime

    rt = VenomRuntime(VenomConfig(namespace="tenant-a"))
    rt.remember("k", "v")
    assert rt.store.recall("k").status == "hit"
    assert list(rt.store._data) == ["tenant-a:k"]


# ----------------------------------------------------------------- tools
def test_search_and_health_are_in_the_tool_surface():
    from venom.tools.schema import ALL_TOOLS

    names = [t["name"] for t in ALL_TOOLS]
    assert "venom.search" in names and "venom.health" in names


def test_search_tool_returns_scored_results():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers

    h = ToolHandlers(_store_with("capital of france", "Paris"), Budget())
    out = h.call("venom.search", {"query": "the capital of france",
                                  "threshold": 0.5})
    assert out["ok"] is True and out["results"][0]["key"] == "capital of france"


def test_health_reports_measured_state_only():
    from venom.reflex.budget import Budget
    from venom.tools.handlers import ToolHandlers

    h = ToolHandlers(_store_with("capital of france", "Paris"), Budget())
    out = h.call("venom.health", {})
    assert out["ok"] is True
    assert out["memory"]["slots"] == 1
    assert out["host"]["model_attached"] is False
    assert set(out["dependencies"]) == {"torch", "transformers", "numpy"}


# --------------------------------------------------------- surgery helpers
def test_auto_split_returns_the_tail_as_heldout():
    pytest.importorskip("torch")  # surgeon.pipeline imports torch at module level
    from venom.surgeon.pipeline import auto_split_heldout

    out = auto_split_heldout(["p1", "p2", "p3", "p4", "p5", "p6", "p7"], [])
    assert out["ok"] is True and out["split"] is True
    assert set(out["plan"]) & set(out["heldout"]) == set()
    assert out["n_heldout"] == 2


def test_auto_split_keeps_a_caller_supplied_heldout():
    pytest.importorskip("torch")  # surgeon.pipeline imports torch at module level
    from venom.surgeon.pipeline import auto_split_heldout

    out = auto_split_heldout(["p1", "p2"], ["h1"])
    assert out["split"] is False and out["heldout"] == ["h1"]


def test_auto_split_refuses_too_few_prompts():
    pytest.importorskip("torch")  # surgeon.pipeline imports torch at module level
    from venom.surgeon.pipeline import auto_split_heldout

    out = auto_split_heldout(["p1", "p2"], [])
    assert out["ok"] is False


def test_preflight_flags_an_overlapping_heldout():
    torch = pytest.importorskip("torch")
    from transformers import GPT2Config, GPT2LMHeadModel

    from venom.surgeon.pipeline import preflight

    model = GPT2LMHeadModel(GPT2Config(
        n_layer=1, n_head=1, n_embd=16, vocab_size=64,
        n_positions=32, n_inner=32)).eval()

    class Tok:
        pad_token = "<pad>"
        eos_token = "<eos>"

        def __call__(self, text, return_tensors="pt"):
            ids = [(abs(hash(t)) % 30) + 1 for t in text.split()][:6] or [1]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    prompts = ["p1", "p2", "p3", "p4", "p5"]
    out = preflight(model, Tok(), prompts, prompts)   # heldout == plan
    assert out["ok"] is True
    assert out["safe_to_proceed"] is False
    assert out["safety_score"] == 1.0                 # nothing to touch
    failed = {c["check"] for c in out["checks"] if not c["ok"]}
    assert "heldout_disjoint_from_plan" in failed


def test_auto_surgery_dry_run_includes_preflight():
    torch = pytest.importorskip("torch")
    from transformers import GPT2Config, GPT2LMHeadModel

    from venom.surgeon.pipeline import auto_surgery

    model = GPT2LMHeadModel(GPT2Config(
        n_layer=2, n_head=2, n_embd=16, vocab_size=64,
        n_positions=32, n_inner=64)).eval()

    class Tok:
        pad_token = "<pad>"
        eos_token = "<eos>"

        def __call__(self, text, return_tensors="pt"):
            ids = [(abs(hash(t)) % 30) + 1 for t in text.split()][:6] or [1]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

    prompts = ["a b c", "d e f", "g h i", "j k l", "m n o", "p q r"]
    out = auto_surgery(model, Tok(), plan_prompts=prompts,
                       heldout_prompts=[], apply=False)
    assert out["ok"] is True
    assert out["heldout_split"]["split"] is True
    assert "preflight" in out
    assert out["preflight"]["safety_score"] >= 0.0
    assert out["applied"]["note"].startswith("dry run")


# --------------------------------------------------------- DenseTap sibling
def test_densetap_adapter_never_raises_and_reports_the_invariant():
    from venom.integrations import densetap

    out = densetap.densetap_run()
    assert isinstance(out, dict) and "ok" in out
    if out["ok"]:
        assert out["overhead_matches_expectation"] is True
        assert out["reduction_invariant"] is True


def test_densetap_registers_in_the_sibling_map():
    from venom.integrations import _loader

    assert "dense_tap" in _loader.SIBLINGS
