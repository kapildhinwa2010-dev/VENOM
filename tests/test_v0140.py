"""Tests for the v0.14.0 Phase-H features (the plan's final pass).

  surgeon   quantization-aware reports (#60), vocab pruning plan + zero
            execution (#58), block-merge plan (#59), post-prune LoRA
            recovery hook (#63)
  sensors   MoE expert detection + read-only counters (#91), VLM
            structural map (#92)
"""
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn  # noqa: E402


# ------------------------------------------------------------- quantize #60
def test_quantize_report_measures_reduction_and_error():
    from venom.surgeon.quantize import quantize_report

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.linspace(-1, 1, 64))
            self.b = nn.Parameter(torch.zeros(8))

    out = quantize_report(Tiny())
    assert out["ok"] is True and out["tensors"] == 2
    assert out["float32_bytes"] == 64 * 4 + 8 * 4
    assert out["int_bytes"] == 64 + 8
    assert out["reduction_x"] == 4.0
    assert out["worst_relative_error"] is not None
    assert quantize_report(None)["ok"] is False
    assert quantize_report(Tiny(), bits=1)["ok"] is False


# ---------------------------------------------------------------- vocab #58
def _tok_stub(vocab_hits):
    class Tok:
        def __call__(self, text, return_tensors=None):
            return {"input_ids": [list(vocab_hits)]}

        def encode(self, text):
            return list(vocab_hits)
    return Tok()


def _vocab_model(tied=False):
    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(20, 8)
            self.head = nn.Linear(8, 20, bias=False)

        def get_input_embeddings(self):
            return self.emb

        def get_output_embeddings(self):
            return None if tied else self.head

    return Tiny()


def test_vocab_usage_report_and_zero_execution():
    from venom.surgeon.vocab import vocab_usage_report, zero_unused_rows

    m = _vocab_model()
    rep = vocab_usage_report(m, _tok_stub([1, 2, 3, 4, 5]), "calibration")
    assert rep["ok"] is True and rep["vocab"] == 20
    assert rep["used"] == 5 and rep["unused"] == 15

    before = m.emb.weight.detach().clone()
    dry = zero_unused_rows(m, _tok_stub([1, 2, 3, 4, 5]), "c", execute=False)
    assert dry["execute"] is False and dry["would_zero_rows"] == 15
    assert torch.equal(m.emb.weight, before)

    out = zero_unused_rows(m, _tok_stub([1, 2, 3, 4, 5]), "c", execute=True)
    assert out["execute"] is True and out["zeroed_rows"] == 15
    # ids 0 and 6..19 are unused -> exactly zero; ids 1..5 untouched
    assert torch.count_nonzero(m.emb.weight[6:]) == 0
    assert torch.count_nonzero(m.emb.weight[0]) == 0
    assert torch.count_nonzero(m.head.weight[6:]) == 0
    assert torch.count_nonzero(m.head.weight[0]) == 0
    assert torch.count_nonzero(m.emb.weight[1:6]) > 0
    assert "input_embeddings.weight" in out["touched_tensors"]
    assert "output_head.weight" in out["touched_tensors"]
    assert vocab_usage_report(None, _tok_stub([]), "x")["ok"] is False


def test_vocab_zero_tied_head_single_write():
    from venom.surgeon.vocab import zero_unused_rows
    m = _vocab_model(tied=True)
    out = zero_unused_rows(m, _tok_stub([0]), "c", execute=True)
    assert out["ok"] is True
    assert out["touched_tensors"] == ["input_embeddings.weight"]


# ------------------------------------------------------------ merge plan #59
class _Blk(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.attn = nn.Linear(4, 4, bias=False)
        self.mlp = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.attn.weight.copy_(torch.eye(4) * w)
            self.mlp.weight.copy_(torch.eye(4) * w)


def test_block_merge_plan_ranks_identical_pairs_first():
    from venom.surgeon.merge import block_merge_plan

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            # blocks 0 and 1 are identical twin towers; block 2 differs in
            # DIRECTION (anti-diagonal mlp), not just scale
            self.transformer.h = nn.ModuleList(
                [_Blk(1.0), _Blk(1.0), _Blk(0.3)])
            with torch.no_grad():
                self.transformer.h[2].mlp.weight.copy_(
                    torch.flip(torch.eye(4), [0]))

    out = block_merge_plan(Tiny())
    assert out["ok"] is True and out["pairs_checked"] == 2
    assert out["ranked"][0]["pair"] == "block_0+block_1"
    assert out["ranked"][0]["weight_cosine"] == 1.0
    assert out["candidates_over_0.99"] == 1
    assert "No layers merged" in out["warning"]
    assert block_merge_plan(None)["ok"] is False


# ------------------------------------------------------------ lora hook #63
def test_prune_recovery_hook_gates_on_drift():
    from venom.surgeon.lora_hook import prune_recovery_hook

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.c_attn = nn.Linear(4, 12, bias=False)
            self.head = nn.Linear(12, 6, bias=False)
            with torch.no_grad():
                self.c_attn.weight.copy_(torch.eye(12, 4))
                self.head.weight.copy_(torch.eye(6, 12)[:, :12] * 0.1)

        def forward(self, input_ids=None, **k):
            b, s = input_ids.shape
            h = self.c_attn(torch.ones(b, s, 4))
            return type("Out", (), {"logits": self.head(h)})()

    class Tok:
        def encode(self, text):
            return [1, 2, 3, 4]

    out = prune_recovery_hook(Tiny(), Tok(), ["example one", "example two"],
                              heldout_prompts=["held out prompt"], steps=1)
    assert out["ok"] is True and "merged" in out
    assert out["context"] == "post-prune-recovery"
    assert prune_recovery_hook(None, Tok(), ["x"])["ok"] is False
    empty = prune_recovery_hook(Tiny(), Tok(), [])
    assert empty["ok"] is False and empty["reason"] == "no_examples"


# ------------------------------------------------------------------ MoE #91
def test_moe_detection_counters_and_balance():
    from venom.sensors.moe import (moe_map, attach_expert_counters,
                                   expert_report)

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 4, bias=False)

        def forward(self, x):
            return self.fc(x)

    class MoE(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = nn.ModuleList([Expert() for _ in range(3)])
            self.router = nn.Linear(4, 3, bias=False)

    m = MoE()
    found = moe_map(m)
    assert found["found"] is True and found["banks"][0]["experts"] == 3
    assert found["banks"][0]["path"] == "experts"

    att = attach_expert_counters(m)
    assert att["found"] is True and len(att["counters"]) == 1
    for idx in (0, 0, 1, 2):
        m.experts[idx](torch.ones(1, 4))
    rep = expert_report(att["counters"])
    counts = rep["banks"][0]["counts"]
    assert counts == [2, 1, 1] and rep["banks"][0]["total"] == 4
    assert rep["banks"][0]["load_balance"] is not None
    assert rep["banks"][0]["load_balance"] < 1.0

    plain = moe_map(nn.Linear(4, 4))
    assert plain["found"] is False
    assert moe_map(None)["ok"] is False


# ------------------------------------------------------------------ VLM #92
def test_vlm_map_locates_backbone_and_tower():
    from venom.sensors.multimodal import vlm_map

    class TextBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.h = nn.ModuleList([_Blk(1.0), _Blk(1.0)])

    class VLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.language_model = TextBackbone()
            self.vision_tower = nn.Linear(16, 8)
            self.multi_modal_projector = nn.Linear(8, 4)

    out = vlm_map(VLM())
    assert out["ok"] is True
    assert out["looks_multimodal"] is True
    assert out["text_backbone"] == "language_model"
    assert out["vision_tower"] == "vision_tower"
    assert out["projector"] == "multi_modal_projector"
    assert out["text_backbone_attachable"] is True
    assert vlm_map(None)["ok"] is False

    class Blind(nn.Module):
        def __init__(self):
            super().__init__()
            self.vision_tower = nn.Linear(4, 4)

    blind = vlm_map(Blind())
    assert blind["looks_multimodal"] is True
    assert blind.get("note") == "found_but_not_attachable"
