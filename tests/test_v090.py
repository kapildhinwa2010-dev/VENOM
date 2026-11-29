"""Tests for the v0.9.0 Phase-2C features.

One feature at a time, each with its honest limits:

  memory    mistake-driven negations (#2C-7) + persistence
  memory    semantic/vector search with a local embedder (bonus)
  reasoning uncertainty-triggered thinking (#2C-1), best-of-N voting
            (#2C-2), TMU-inspired layer loops (#2C-3)
  core      activation steering (#2C-4)
  learning  Hebbian fast weights (#2C-6), sleep-time LoRA consolidation
            with the held-out drift gate (#2C-5)
"""
import pytest

from venom.memory.store import MemoryStore


# ------------------------------------------------------------- negations
def test_negate_requires_stored_key_and_round_trips():
    s = MemoryStore()
    assert s.negate("ghost", "ghost is 9 metres")["ok"] is False
    s.remember("ghost", "the ghost is 9 metres tall")
    out = s.negate("ghost", "9 metres", note="user correction")
    assert out["ok"] is True and out["n_negations"] == 1
    rec = s.recall("ghost")
    assert rec.status == "hit"
    assert rec.negatives[0]["wrong_value"] == "9 metres"
    assert rec.negatives[0]["note"] == "user correction"
    assert s.negate("ghost", "")["ok"] is False


def test_negations_dedupe_and_persist():
    import tempfile, os
    s = MemoryStore()
    s.remember("tower", "the tower is tall")
    s.negate("tower", "short")
    s.negate("tower", "short")
    assert len(s.negatives_for("tower")) == 1
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "mem.json")
        s2 = MemoryStore(persist_path=path)
        s2.remember("tower", "the tower is tall")
        s2.negate("tower", "short")
        s3 = MemoryStore(persist_path=path)
        assert s3.negatives_for("tower")[0]["wrong_value"] == "short"


def test_injector_renders_negative_constraints():
    from venom.reflex.injector import Injector
    from venom.reflex.triggers import Reflex
    s = MemoryStore()
    s.remember("ghost height", "the ghost is 9 metres")
    s.negate("ghost height", "9 metres")
    inj = Injector(s, reflex=Reflex(s, margin_threshold=0.15))
    out = inj.maybe_inject("what is the ghost height", uncertain=True)
    assert out["changed"] is True
    assert "WRONG, do not say: 9 metres" in out["injected"]


def test_verify_flags_repeated_mistake():
    from venom.tools.handlers import ToolHandlers
    s = MemoryStore()
    s.remember("eiffel", "330 metres")
    s.negate("eiffel", "324 metres")
    h = ToolHandlers(s)
    out = h.call("venom.verify", {"answer": "the eiffel is 324 metres tall"})
    assert out["verdict"] == "contradicted"
    assert out["repeated_mistake"] == "324 metres"


def test_venom_negate_tool_and_read_only_refusal():
    from venom.tools.handlers import ToolHandlers
    s = MemoryStore()
    s.remember("einstein", "physicist")
    h = ToolHandlers(s)
    out = h.call("venom.negate", {"key": "einstein", "wrong_value": "chemist"})
    assert out["ok"] is True
    assert len(ToolHandlers(s).call(
        "venom.recall", {"query": "einstein"}).get("negatives") or []) == 1
    ro = ToolHandlers(s, allow_write=False)
    refused = ro.call("venom.negate", {"key": "einstein", "wrong_value": "x"})
    assert refused["ok"] is False and "read_only" in str(refused.get("error", ""))


# -------------------------------------------------------- semantic search
def test_semantic_search_finds_morphological_variants():
    from venom.memory.semantic import SemanticMemory, HashingEmbedder
    s = MemoryStore()
    s.remember("hubble", "the hubble telescope orbits earth")
    s.remember("pasta", "the chef boiled pasta")
    sem = SemanticMemory(s, embedder=HashingEmbedder(dim=256))
    out = sem.search("hubble telescope orbiting", threshold=0.2)
    assert out["ok"] is True and out["results"]
    assert out["results"][0]["key"] == "hubble"
    miss = sem.search("quantum flux capacitor", threshold=0.6)
    assert miss["ok"] is True and miss["results"] == []
    bad = sem.search("", threshold=0.3)
    assert bad["ok"] is False
    bad2 = sem.search("hubble", threshold=1.5)
    assert bad2["ok"] is False


def test_semantic_search_degrades_on_embedder_failure():
    from venom.memory.semantic import SemanticMemory

    class Broken:
        def embed(self, text):
            raise RuntimeError("no model file")

    s = MemoryStore()
    s.remember("k", "v")
    out = SemanticMemory(s, embedder=Broken()).search("k")
    assert out["ok"] is False and "embedder_failed" in out["error"]


def test_minilm_embedder_loads_when_available():
    import os
    if not os.environ.get("VENOM_TEST_MINILM"):
        pytest.skip("MiniLM download disabled (set VENOM_TEST_MINILM=1)")
    from venom.memory.semantic import MiniLMEmbedder, SemanticMemory
    emb = MiniLMEmbedder()
    if not emb.available:
        pytest.skip("MiniLM weights unavailable offline")
    s = MemoryStore()
    s.remember("car", "the car has four wheels")
    out = SemanticMemory(s, embedder=emb).search("automobile wheels", threshold=0.3)
    assert out["ok"] is True


# ---------------------------------------------------------------- thinking
def test_should_think_gate_semantics():
    from venom.reasoning.think import should_think, wrap_scratchpad
    assert should_think({"margin": 0.02}, 0.1)["think"] is True
    assert should_think({"margin": 0.9}, 0.1)["think"] is False
    assert should_think(0.05, 0.1)["think"] is True
    none_out = should_think(None, 0.1)
    assert none_out["think"] is False and none_out["reason"] == "no_measurement"
    assert should_think(0.5, 1.5)["reason"] == "bad_threshold"
    with pytest.raises(ValueError):
        wrap_scratchpad("q", style="bogus")
    with pytest.raises(ValueError):
        wrap_scratchpad("   ")
    wrapped = wrap_scratchpad("what is 2+2?", style="cot")
    assert wrapped.startswith("what is 2+2?")
    assert "step by step" in wrapped


def test_runtime_auto_think_wraps_after_uncertain_turn():
    from venom.core.runtime import VenomConfig, VenomRuntime

    class FakeProbe:
        def __init__(self, u):
            self._u = u

        def last_uncertainty(self, k=5):
            return self._u

    rt = VenomRuntime(VenomConfig(auto_think=True, think_threshold=0.1,
                                  inject_memory=False))
    rt.bind_host(probe=FakeProbe({"margin": 0.01, "is_uncertain": True}))
    out = rt.prompt_for("what is the capital of France?")
    assert "step by step" in out.lower()
    assert rt.telemetry["think_rewrites"] == 1
    rt.probe = FakeProbe({"margin": 0.9, "is_uncertain": False})
    assert rt.prompt_for("plain question") == "plain question"
    assert rt.telemetry["think_rewrites"] == 1

    off = VenomRuntime(VenomConfig(inject_memory=False))
    off.bind_host(probe=FakeProbe({"margin": 0.01, "is_uncertain": True}))
    assert off.prompt_for("q") == "q"
    assert off.telemetry["think_rewrites"] == 0


# ------------------------------------------------------------------ voting
def test_best_of_n_prefers_verified_candidate():
    from venom.reasoning.vote import best_of_n
    answers = iter(["london", "paris", "paris"])
    out = best_of_n(lambda p: next(answers), "capital of france?", 3,
                    verify_fn=lambda a: {"verdict": "verified" if a == "paris"
                                         else "unverified"})
    assert out["ok"] is True and out["selection"] == "verified"
    assert out["answer"] == "paris" and out["n_verified"] == 2
    assert "memory verified" in out["note"]


def test_best_of_n_majority_fallback_and_ties():
    from venom.reasoning.vote import best_of_n
    answers = iter(["a", "a", "b"])
    out = best_of_n(lambda p: next(answers), "q", 3,
                    verify_fn=lambda a: {"verdict": "unverified"})
    assert out["selection"] == "majority"
    assert "memory-verified" in out["note"]
    answers = iter(["a", "b", "c"])
    out = best_of_n(lambda p: next(answers), "q", 3,
                    verify_fn=lambda a: {"verdict": "unverified"})
    assert out["selection"] == "tied" and out["answer"] is None
    assert best_of_n(lambda p: "x", "q", 1)["ok"] is False
    out = best_of_n(lambda p: (_ for _ in ()).throw(RuntimeError("down")),
                    "q", 2)
    assert out["ok"] is False and out["error"] == "all_samples_failed"


# ------------------------------------------------------------- layer loops
def test_layer_loop_refiner_zero_gate_is_bit_exact_no_op():
    pytest.importorskip("torch")
    import torch  # noqa: E402
    from transformers import GPT2Config, GPT2LMHeadModel  # noqa: E402
    from venom.reasoning.refine import LayerLoopRefiner  # noqa: E402

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(
        n_layer=2, n_head=2, n_embd=16, vocab_size=64,
        n_positions=32, n_inner=32))
    model.eval()
    block = model.transformer.h[0]
    ref = LayerLoopRefiner(16, max_loops=3, gate_init=0.0)
    x = torch.randn(1, 4, 16)
    with torch.no_grad():
        direct = block(x)
        base = direct[0] if isinstance(direct, tuple) else direct
        refined = ref(block, x, loops=3)
    assert torch.equal(base, refined)
    with torch.no_grad():
        ref.gate.fill_(0.3)
        changed = ref(block, x, loops=2)
    assert not torch.equal(base, changed)


def test_loops_for_is_monotone_and_clamped():
    from venom.reasoning.loops import loops_for
    scores = [0.0, 0.25, 0.5, 1.0, 2.0]
    counts = [loops_for(s, max_loops=4, min_loops=0) for s in scores]
    assert counts == sorted(counts)
    assert counts[0] == 0 and counts[-1] <= 4
    assert loops_for(10.0, max_loops=3) == 3
    with pytest.raises(ValueError):
        loops_for(0.5, max_loops=1, min_loops=2)


def test_complexity_score_ranks_uniform_vs_peaked():
    from venom.reasoning.loops import complexity_score
    peaked = [1.0] + [0.0] * 15
    uniform = [0.5] * 16
    assert complexity_score(peaked) < complexity_score(uniform)
    assert complexity_score([]) == 0.0


# ---------------------------------------------------------------- steering
def test_steering_alpha_zero_noop_and_detach_bit_exact():
    pytest.importorskip("torch")
    import torch  # noqa: E402
    from transformers import GPT2Config, GPT2LMHeadModel  # noqa: E402
    from venom.core.steering import SteeringVector, Steerer  # noqa: E402

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(
        n_layer=2, n_head=2, n_embd=16, vocab_size=64,
        n_positions=32, n_inner=32))
    model.eval()

    class Tok:
        def encode(self, text):
            return [(abs(hash(t)) % 60) + 1 for t in text.split()]

    tok = Tok()
    vec = SteeringVector.build(model, tok, ["the sky is blue"],
                               ["purple elephant runs"], layer=1)
    assert vec.vector.shape[0] == 16
    ids = torch.tensor([tok.encode("the sky is blue")])
    with torch.no_grad():
        base = model(ids).logits.clone()

    steerer = Steerer(max_norm=0.05)
    steerer.attach(model, {1: (vec.vector, 0.0)})
    with torch.no_grad():
        noop = model(ids).logits
    assert torch.equal(base, noop)
    steerer.detach()

    steerer.attach(model, {1: (vec.vector, 2.0)})
    with torch.no_grad():
        steered = model(ids).logits
    assert not torch.equal(base, steered)
    assert float((steered - base).abs().max()) > 0.0
    steerer.detach()
    with torch.no_grad():
        restored = model(ids).logits
    assert torch.equal(base, restored)
    with pytest.raises(ValueError):
        SteeringVector.build(model, tok, ["a"], ["b"], layer=9)


# ------------------------------------------------------------ fast weights
def test_fast_weight_memory_hebbian_update_and_reset():
    pytest.importorskip("torch")
    import torch  # noqa: E402
    from venom.learning.fastweights import FastWeightMemory  # noqa: E402

    fw = FastWeightMemory(8, lr=0.1, decay=0.5, cap=1.0)
    assert fw.state()["is_zero"] is True
    x = torch.randn(8)
    assert torch.equal(fw.apply(x), x)  # zero matrix applies exactly nothing
    fw.update(x, x)
    assert fw.state()["is_zero"] is False
    assert not torch.equal(fw.apply(x), x)
    before = fw.W.clone()
    fw.update(x, x)
    assert torch.allclose(fw.W, 0.5 * before + 0.1 * torch.outer(x, x))
    fw.reset()
    assert fw.state()["is_zero"] is True and fw.updates == 0
    with pytest.raises(ValueError):
        FastWeightMemory(8, decay=1.5)
    with pytest.raises(ValueError):
        fw.apply(torch.randn(9))


# --------------------------------------------------------------- lora sleep
def test_lora_consolidation_trains_and_gate_rolls_back():
    pytest.importorskip("torch")
    import torch  # noqa: E402
    from transformers import GPT2Config, GPT2LMHeadModel  # noqa: E402
    from venom.learning.lora import LoRAAdapter, consolidate  # noqa: E402

    torch.manual_seed(0)
    model = GPT2LMHeadModel(GPT2Config(
        n_layer=1, n_head=2, n_embd=16, vocab_size=64,
        n_positions=32, n_inner=32))
    model.eval()

    class Tok:
        def encode(self, text):
            return [(abs(hash(t)) % 60) + 1 for t in text.split()]

    tok = Tok()
    ids = torch.tensor([tok.encode("the sky is blue")])
    with torch.no_grad():
        base = model(ids).logits.clone()

    assert LoRAAdapter(16, 48, rank=2).delta().abs().max().item() == 0.0

    gate = consolidate(model, tok, ["the capital of france is paris"],
                       target_patterns=("c_attn",), rank=2, steps=3,
                       lr=0.5, heldout_prompts=["the sky is blue"],
                       drift_threshold=1e-8)
    assert gate["merged"] is False and gate["reason"] == "drift_gate"
    with torch.no_grad():
        after = model(ids).logits
    assert torch.equal(base, after)  # rollback is bit-exact

    keep = consolidate(model, tok, ["the sky is blue today"],
                       target_patterns=("c_attn",), rank=2, steps=3,
                       lr=0.5, heldout_prompts=["the sky is blue"],
                       drift_threshold=1e6)
    assert keep["ok"] is True and keep["merged"] is True
    assert keep["losses"][1] < keep["losses"][0]
    assert keep["wrapped_modules"]
    with torch.no_grad():
        changed = model(ids).logits
    assert not torch.equal(base, changed)  # merged adapters stay attached

    assert consolidate(model, tok, [], rank=2)["reason"] == "no_examples"
    assert consolidate(model, tok, ["x"], rank=32)["reason"] == "rank_too_large"
    assert consolidate(model, tok, ["x"], target_patterns=("nope",))[
        "reason"] == "no_target_modules"
