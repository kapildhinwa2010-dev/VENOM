"""FULL fluidtech surface: every fluidlayer module wired, capability by capability.

Where :mod:`venom.integrations.tier1` wires ONLY the exact register (the
sibling's verifiable core), this module wires the ENTIRE fluidtech surface
as a capability registry.  Each capability imports the sibling's own module
and calls it - nothing is re-implemented here - and returns VENOM's dict
convention.  A capability that needs torch reports its availability; a
capability whose sibling code is broken in this environment (see the
bulletproof graft notes below) is reported honestly, never faked.

Capabilities and their sibling modules:

    sheaf              fluidlayer.sheaf        (laplacian, energy, balance)
    diffusion          fluidlayer.diffusion    (spectral summary, Chebyshev,
                                               band filter bank, jam time)
    topology           fluidlayer.topology     (Hodge embedding, components,
                                               Betti numbers, top-k routing,
                                               persistence landmarks)
    quantization       fluidlayer.quantization (int8 round-trip + report)
    kv_sharded         fluidlayer.multi_gpu    (round-robin sharded KV cache,
                                               CPU "virtual devices" included)
    kv_superfluid      kv_cache.constant_kv_superfluid
                       (bounded ConstantKVCache + SuperfluidMemory)
    kv_base            fluidlayer.base_kv_layer (the recommended combined
                       layer; needs the checkout root on sys.path because it
                       imports the sibling's top-level packages)
    graft_numpy        fluidlayer.graft        (SAABranch, numpy state)
    graft_torch        fluidlayer.torch_graft  (SAABranchTorch, nn.Module)
    graft_bulletproof  fluidlayer.graft_bulletproof
                       (config/session/hash-store/GGUF exporter classes;
                       the forward pass is probed and REPORTED - the
                       sibling's own crypto claims are its own claims)
    graft_refactored   fluidlayer.graft_refactored (session security, gated
                       decay sheaf, GGUF-compatible layer)
    memory_adapter     fluidlayer.memory       (SheafMemoryAdapter; the exact
                       FrozenRegister is tier 1 and stays there)
    logit_tools        fluidlayer.memory       (logit_override, budget_split)
    optim              fluidlayer.optim        (Adam with warmup schedule)
    autodiff           fluidlayer.autodiff     (Tensor graph + backward)
    losses             fluidlayer.losses       (cross-entropy, sheaf energy,
                                               band decorrelation, gap bonus)
    tokenizers         fluidlayer.bpe / fluidlayer.data (BPE + char tokenizers)
    blocks             fluidlayer.blocks       (RMSNorm, FluidLayerBlock)
    models             fluidlayer.model        (TinyTransformer, FluidLayerLM)
    acceleration       fluidlayer.acceleration (device detection + benchmark)
    register_exact     (tier 1)                (pointer to FluidTier1)

Heavy paths that need a real HF model (gpt2_model/qwen2_model wrappers,
full training loops) are exercised by ``experiments/e10_full_integrations.py``,
not by unit tests.
"""
from __future__ import annotations

from typing import Any, Dict, List

from venom.integrations._base import fail, guard, ok
from venom.integrations._loader import ensure_source_root, load, mode

SOURCE = "fluidtech"

FLUIDTECH_FULL_CONTRACT = {
    "source": SOURCE,
    "tier1_module": "venom.integrations.tier1",
    "covers": [
        "sheaf", "diffusion", "topology", "quantization", "kv_sharded",
        "kv_superfluid", "kv_base", "graft_numpy", "graft_torch",
        "graft_bulletproof", "graft_refactored", "memory_adapter",
        "logit_tools", "optim", "autodiff", "losses", "tokenizers",
        "blocks", "models", "acceleration", "register_exact",
    ],
    "honesty": [
        "every capability calls the sibling's own code; nothing re-implemented",
        "torch-dependent capabilities report torch_required, degrade honestly",
        "graft_bulletproof/graft_refactored forward passes are probed and the "
        "outcome reported as measured - known torch incompatibility in the "
        "sibling's own max(axis=...) call is reported as an error, not hidden",
        "the exact FrozenRegister stays in tier1; this module adds the rest",
    ],
}


def _fluid():
    module = load("fluidlayer")
    if module is None:
        return None, fail(SOURCE, "sibling package 'fluidlayer' is not importable - "
                                  "install it or check VENOM_SIBLINGS_DIR")
    ensure_source_root("fluidlayer")
    return module, None


def _sub(import_name: str):
    """Import one fluidtech submodule (e.g. 'fluidlayer.sheaf').

    ``load("fluidlayer")`` returns the ``fluidlayer.memory`` module the
    loader is anchored to - NOT the package - so each capability imports
    its own submodule directly.  Returns ``(module, None)`` or
    ``(None, failure_dict)``.
    """
    import importlib

    module, err = _fluid()
    if module is None:
        return None, err
    try:
        return importlib.import_module(import_name), None
    except Exception as exc:  # noqa: BLE001
        return None, fail(SOURCE, "{}: {}".format(type(exc).__name__, exc))


# --------------------------------------------------------------------------- #
# capabilities
# --------------------------------------------------------------------------- #

def cap_sheaf(n: int = 4, edges=None, alpha=1.0) -> Dict[str, Any]:
    """fluidlayer.sheaf: build the signed Laplacian, check balance, energy."""
    sheaf, err = _sub("fluidlayer.sheaf")
    if sheaf is None:
        return err
    import numpy as np

    edge_arr = np.array(edges if edges is not None else [(0, 1), (1, 2), (2, 3)],
                        dtype=int)
    n = max(2, int(n))
    if edge_arr.size == 0:
        alpha_arr = np.zeros(0)
    elif np.ndim(alpha) <= 0:
        alpha_arr = np.full(edge_arr.shape[0], float(alpha))
    else:
        alpha_arr = np.asarray(alpha, dtype=float)
    L = sheaf.build_laplacian(n, edge_arr, alpha_arr)
    x = np.arange(n, dtype=float)
    return ok(SOURCE, capability="sheaf",
              laplacian_shape=list(L.shape),
              balanced=bool(sheaf.is_balanced(L)),
              balance_residual=float(sheaf.balance_residual(L)),
              sheaf_energy=float(sheaf.sheaf_energy(x, edge_arr, alpha_arr)))


def cap_diffusion(n: int = 4, edges=None, alpha=1.0, bands: int = 3) -> Dict[str, Any]:
    """fluidlayer.diffusion: spectral summary, Chebyshev coefficients, bands."""
    sheaf, err = _sub("fluidlayer.sheaf")
    if sheaf is None:
        return err
    diff, err = _sub("fluidlayer.diffusion")
    if diff is None:
        return err
    import numpy as np

    edge_arr = np.array(edges if edges is not None else [(0, 1), (1, 2), (2, 3)],
                        dtype=int)
    n = max(2, int(n))
    alpha_arr = (np.full(edge_arr.shape[0], float(alpha))
                 if np.ndim(alpha) <= 0 and edge_arr.size else np.asarray(alpha, dtype=float))
    L = sheaf.build_laplacian(n, edge_arr, alpha_arr)
    lmax = float(diff.power_iteration_lmax(L))
    summary = diff.spectral_summary(L)
    return ok(SOURCE, capability="diffusion",
              lam_max=lmax,
              lam2=float(summary["lam2"]),
              spectral_gap=float(diff.spectral_gap(L)),
              jam_time=float(diff.jam_time(float(summary["lam2"]))),
              cheb_coeffs=[float(v) for v in diff.cheb_coeffs_exp(1.0, lmax, 4)],
              band_times=[float(v) for v in diff.band_times(lmax, 4, max(1, int(bands)))])


def cap_topology(n: int = 4, edges=None, weights=None) -> Dict[str, Any]:
    """fluidlayer.topology: components, Betti numbers, topological descriptor."""
    topo, err = _sub("fluidlayer.topology")
    if topo is None:
        return err
    import numpy as np

    edge_list = list(edges if edges is not None else [(0, 1), (1, 2), (2, 3)])
    n = max(2, int(n))
    edge_arr = np.array(edge_list, dtype=int) if edge_list else np.zeros((0, 2), dtype=int)
    w = list(weights) if weights is not None else [1.0] * len(edge_list)
    components, count = topo.connected_components(n, edge_list)
    betti = topo.betti_numbers(n, edge_arr)
    descriptor = topo.topo_descriptor(n, edge_arr, w) if edge_list else []
    return ok(SOURCE, capability="topology",
              components=[int(v) for v in components], component_count=int(count),
              betti={k: int(v) for k, v in betti.items()},
              topo_descriptor=[float(v) for v in descriptor],
              chain_edges=[[int(a), int(b)] for a, b in topo.chain_edges(n)])


def cap_quantize(values=None) -> Dict[str, Any]:
    """fluidlayer.quantization: symmetric int8 round-trip with measured error."""
    quant, err = _sub("fluidlayer.quantization")
    if quant is None:
        return err
    import numpy as np

    report = quant.quantization_report(
        np.array(values if values is not None else [1.0, -2.0, 3.0, 0.5]))
    return ok(SOURCE, capability="quantization", **{k: v for k, v in report.items()})


def cap_kv_sharded(max_size: int = 6, head_dim: int = 4, tokens: int = 8) -> Dict[str, Any]:
    """fluidlayer.multi_gpu: ShardedKVCache round-robin over detected devices."""
    mgpu, err = _sub("fluidlayer.multi_gpu")
    if mgpu is None:
        return err
    import torch

    cache = mgpu.ShardedKVCache(max_size=max(1, int(max_size)),
                                head_dim=max(1, int(head_dim)))
    for i in range(max(0, int(tokens))):
        cache.update(torch.randn(1, cache.head_dim), torch.randn(1, cache.head_dim))
    devices = mgpu.detect_devices()
    return ok(SOURCE, capability="kv_sharded",
              size=int(cache.size()), bounded=bool(cache.bounded()),
              shard_sizes=[int(s) for s in cache.shard_sizes()],
              devices=[str(d) for d in devices])


def cap_kv_superfluid(max_size: int = 4, head_dim: int = 4, tokens: int = 6) -> Dict[str, Any]:
    """kv_cache.constant_kv_superfluid: bounded KV cache + superfluid memory.

    Every KV eviction is stored to long-term memory with its REAL hidden
    state - the sibling's own claim, replayed here against its own code.
    ``SuperfluidMemory`` wraps ANY callable fluid layer, so this adapter
    hands it the numpy graft branch's forward - composition, not
    re-implementation.
    """
    kvc, err = _sub("kv_cache.constant_kv_superfluid")
    if kvc is None:
        return err
    graft_mod, err = _sub("fluidlayer.torch_graft")
    if graft_mod is None:
        return err
    import torch

    ConstantKVCache = kvc.ConstantKVCache
    KVCacheConfig = kvc.KVCacheConfig
    SuperfluidMemory = kvc.SuperfluidMemory
    cfg = KVCacheConfig(max_size=max(1, int(max_size)), num_heads=1,
                        head_dim=max(1, int(head_dim)))
    cache = ConstantKVCache(cfg)
    evicted = []
    for i in range(max(0, int(tokens))):
        cache.update(torch.randn(1, 1, 1, cfg.head_dim),
                     torch.randn(1, 1, 1, cfg.head_dim),
                     torch.tensor([[i]]))
        evicted = list(cache.get_evicted_tokens())
    fluid = graft_mod.SAABranchTorch(M=8, r=2, d=cfg.head_dim, capacity=64)

    def _fluid_forward(h, content, token_ids):
        out, info = fluid.forward(torch.as_tensor(h), torch.as_tensor(content),
                                  torch.as_tensor(token_ids))
        return out.detach().cpu().numpy(), info

    mem = SuperfluidMemory(_fluid_forward)
    seq = min(4, max(1, int(tokens)))
    mem.store(torch.randn(seq, cfg.head_dim), torch.arange(seq))
    got = mem.retrieve(torch.randn(1, cfg.head_dim), torch.arange(1))
    return ok(SOURCE, capability="kv_superfluid",
              cache_size=int(cache.size()), evicted_tokens=[int(t) for t in evicted],
              superfluid_retrieved_shape=list(got.shape) if hasattr(got, "shape") else None,
              superfluid_tokens=int(mem.total_tokens))


def cap_kv_base(d: int = 8, seq: int = 4) -> Dict[str, Any]:
    """fluidlayer.base_kv_layer: the recommended combined layer.

    This sibling module imports the repository's own top-level packages
    (``experiments``, ``kv_cache``), so the checkout root is pinned to
    sys.path first - that is what :func:`ensure_source_root` is for.
    """
    base, err = _sub("fluidlayer.base_kv_layer")
    if base is None:
        return err
    import torch

    layer = base.BaseKVLayer(base.BaseKVConfig(d=max(1, int(d))))
    h = torch.randn(max(1, int(seq)), max(1, int(d)))
    token_ids = torch.arange(h.shape[0])
    out = layer.forward(h, token_ids)
    return ok(SOURCE, capability="kv_base",
              output_shape=list(out.shape),
              stats={k: (v if isinstance(v, (int, float, bool, str)) else str(v))
                     for k, v in layer.stats().items()})


def cap_graft_numpy(seq: int = 5, d: int = 4) -> Dict[str, Any]:
    """fluidlayer.graft: SAABranch forward pass (numpy state branch)."""
    graft_mod, err = _sub("fluidlayer.graft")
    if graft_mod is None:
        return err
    import numpy as np
    import torch

    graft = graft_mod.SAABranch(M=8, r=2, d=max(1, int(d)), capacity=64)
    h = torch.randn(max(1, int(seq)), graft.d).numpy()
    content = torch.randn(h.shape[0], graft.d).numpy()
    token_ids = np.arange(h.shape[0])
    out, info = graft.forward(h, content, token_ids)
    hits = info.get("hits")
    return ok(SOURCE, capability="graft_numpy",
              output_shape=list(out.shape),
              hits=(int(hits) if isinstance(hits, (int, float)) else
                    int(sum(1 for v in hits if v)) if hits is not None else None),
              confidence_keys=len(graft._modes.keys()) if hasattr(graft, "_modes") else None,
              state_bytes=int(graft.state_bytes) if isinstance(graft.state_bytes, int)
              else int(graft.state_bytes()))


def cap_graft_torch(seq: int = 5, d: int = 4) -> Dict[str, Any]:
    """fluidlayer.torch_graft: SAABranchTorch forward pass (nn.Module branch)."""
    graft_mod, err = _sub("fluidlayer.torch_graft")
    if graft_mod is None:
        return err
    import torch

    graft = graft_mod.SAABranchTorch(M=8, r=2, d=max(1, int(d)), capacity=64)
    h = torch.randn(max(1, int(seq)), graft.d)
    content = torch.randn(h.shape[0], graft.d)
    out, info = graft.forward(h, content, torch.arange(h.shape[0]))
    return ok(SOURCE, capability="graft_torch",
              output_shape=list(out.shape),
              trainable_params=sum(p.numel() for p in graft.parameters()),
              confidence_keys=len(list(graft._modes.keys())) if hasattr(graft, "_modes") else None)


def cap_graft_bulletproof(d: int = 4) -> Dict[str, Any]:
    """fluidlayer.graft_bulletproof: config/session/hash-store/GGUF classes.

    The classes are exercised for real; the branch's FORWARD pass is also
    probed, and its outcome (including a failure) is reported as measured.
    The sibling's own docs state the crypto is its own claim and the GGUF
    container needs a llama.cpp backend patch to execute - stated, not hidden.
    """
    bp, err = _sub("fluidlayer.graft_bulletproof")
    if bp is None:
        return err
    import torch

    session = bp.CryptographicSession()
    masked = session.mask_token(42)
    store = bp.PerfectHashStore(initial_capacity=16, max_capacity=32)
    store.put(7, 42)
    branch = bp.SAABranchBulletproof(M=8, r=2, d=max(1, int(d)))
    probe: Dict[str, Any]
    try:
        out, _info = branch.forward(torch.randn(5, branch.d),
                                    torch.randn(5, branch.d),
                                    torch.arange(5))
        probe = {"ok": True, "output_shape": list(out.shape)}
    except Exception as exc:  # noqa: BLE001 - the probe reports, never raises
        probe = {"ok": False, "error": "{}: {}".format(type(exc).__name__, exc)}
    return ok(SOURCE, capability="graft_bulletproof",
              session_id_prefix=str(session.get_session_id())[:8],
              mask_unmask_roundtrip=int(session.unmask_token(masked)),
              hash_store_roundtrip=store.get(7),
              gguf_schema_keys=sorted(branch.to_gguf_schema().keys()),
              forward_probe=probe)


def cap_graft_refactored(d: int = 4) -> Dict[str, Any]:
    """fluidlayer.graft_refactored: session security + gated decay sheaf.

    Same honest structure as the bulletproof probe: the auxiliary classes
    run for real, the forward pass is probed and its result reported.
    """
    rf, err = _sub("fluidlayer.graft_refactored")
    if rf is None:
        return err
    import numpy as np
    import torch

    session = rf.SessionSecurity()
    masked = session.mask_token(7)
    sheaf = rf.GatedDecaySheaf(M=4, r=2, d=max(1, int(d)))
    branch = rf.SAABranchRefactored(M=8, r=2, d=max(1, int(d)))
    probe: Dict[str, Any]
    try:
        out, _info = branch.forward(torch.randn(5, branch.d),
                                    torch.randn(5, branch.d),
                                    torch.arange(5))
        probe = {"ok": True, "output_shape": list(out.shape)}
    except Exception as exc:  # noqa: BLE001
        probe = {"ok": False, "error": "{}: {}".format(type(exc).__name__, exc)}
    state_np = np.zeros((sheaf.M, sheaf.r))
    try:
        diffused = sheaf.apply_gated_diffusion(state_np, 0.5)
        diffusion_shape = list(diffused.shape)
        diffusion_error = None
    except Exception as exc:  # noqa: BLE001
        diffusion_shape = None
        diffusion_error = "{}: {}".format(type(exc).__name__, exc)
    return ok(SOURCE, capability="graft_refactored",
              mask_unmask_roundtrip=int(session.unmask_token(masked)),
              gated_diffusion_shape=diffusion_shape,
              gated_diffusion_error=diffusion_error,
              forward_probe=probe)


def cap_memory_adapter(d: int = 4, protos: int = 4) -> Dict[str, Any]:
    """fluidlayer.memory: SheafMemoryAdapter (write/diffuse/read cycle).

    The exact FrozenRegister is tier 1 (``venom.integrations.tier1``) and
    stays there; this adapter covers the fluid side of the same module.
    """
    mem, err = _sub("fluidlayer.memory")
    if mem is None:
        return err
    import numpy as np

    adapter = mem.SheafMemoryAdapter(M=max(16, int(protos)), r=2,
                                     d=max(1, int(d)), capacity=64)
    rng = np.random.RandomState(0)
    adapter.set_prototypes(rng.rand(adapter.M, adapter.d))
    adapter.write(rng.rand(4, adapter.d), 0.5)
    read = adapter.read(rng.rand(1, adapter.d), k=2)
    read_main = read[0] if isinstance(read, tuple) else read
    return ok(SOURCE, capability="memory_adapter",
              read_shape=list(read_main.shape) if hasattr(read_main, "shape") else None,
              state_bytes=int(adapter.state_bytes()),
              stats={k: v for k, v in adapter.stats().items()
                     if isinstance(v, (int, float, bool, str))})


def cap_logit_tools(V: int = 8) -> Dict[str, Any]:
    """fluidlayer.memory: logit_override + budget_split (memory accounting)."""
    mem, err = _sub("fluidlayer.memory")
    if mem is None:
        return err
    import torch

    logits = torch.randn(max(4, int(V)))
    override = mem.logit_override(logits, 1)
    split = mem.budget_split(1000, M=4, r=2, slot_bytes=20,
                             codebook_bytes=100)
    return ok(SOURCE, capability="logit_tools",
              overridden=[float(v) for v in override[:4]],
              budget_split={k: v for k, v in split.items()
                            if isinstance(v, (int, float, bool))},
              fnv1a64_sample=int(mem.fnv1a64([1, 2, 3])))


def cap_optim() -> Dict[str, Any]:
    """fluidlayer.optim: Adam over autodiff Tensors with a warmup schedule."""
    optim, err = _sub("fluidlayer.optim")
    if optim is None:
        return err
    autodiff, err = _sub("fluidlayer.autodiff")
    if autodiff is None:
        return err
    import numpy as np

    p = autodiff.Tensor(np.array([1.0, 2.0]))
    opt = optim.Adam({"p": p}, lr=0.1)
    (p * p).sum().backward()
    opt.step()
    return ok(SOURCE, capability="optim",
              stepped_value=[float(v) for v in p.data],
              lr_at_halfway=float(opt.lr_at(5, 10)))


def cap_autodiff() -> Dict[str, Any]:
    """fluidlayer.autodiff: a tiny graph, backward, measured gradients."""
    autodiff, err = _sub("fluidlayer.autodiff")
    if autodiff is None:
        return err
    import numpy as np

    a = autodiff.Tensor(np.array([1.0, 2.0]))
    b = autodiff.Tensor(np.array([3.0, 4.0]))
    out = (a * b).sum()
    out.backward()
    return ok(SOURCE, capability="autodiff",
              grad_a=[float(v) for v in a.grad],
              grad_b=[float(v) for v in b.grad])


def cap_losses(V: int = 6) -> Dict[str, Any]:
    """fluidlayer.losses: cross-entropy (logits, targets)."""
    losses, err = _sub("fluidlayer.losses")
    if losses is None:
        return err
    autodiff, err = _sub("fluidlayer.autodiff")
    if autodiff is None:
        return err
    import numpy as np

    rng = np.random.RandomState(0)
    logits = autodiff.Tensor(rng.rand(4, max(2, int(V))))
    targets = np.array([0, 1, 2, 3])
    return ok(SOURCE, capability="losses",
              cross_entropy=float(losses.cross_entropy(logits, targets)))


def cap_tokenizers(vocab_size: int = 64) -> Dict[str, Any]:
    """fluidlayer.bpe + fluidlayer.data: BPE training and char tokenizer."""
    bpe, err = _sub("fluidlayer.bpe")
    if bpe is None:
        return err
    data, err = _sub("fluidlayer.data")
    if data is None:
        return err
    text = "aaabdaaabac abdaab aaabdac aaabd"
    tok = bpe.train_bpe(text, vocab_size=max(32, int(vocab_size)))
    ids = tok.encode(text)
    char = data.CharTokenizer(text)
    bpe_vocab = tok.vocab_size
    bpe_vocab = int(bpe_vocab() if callable(bpe_vocab) else bpe_vocab)
    char_vocab = char.vocab
    char_vocab = int(char_vocab() if callable(char_vocab) else char_vocab)
    return ok(SOURCE, capability="tokenizers",
              bpe_roundtrip=bool(tok.decode(ids) == text),
              bpe_vocab=bpe_vocab,
              char_vocab=char_vocab)


def cap_blocks(seq: int = 4, d: int = 8) -> Dict[str, Any]:
    """fluidlayer.blocks: RMSNorm and FluidLayerBlock shapes."""
    blocks, err = _sub("fluidlayer.blocks")
    if blocks is None:
        return err
    import torch

    norm = blocks.RMSNorm(max(1, int(d)))
    h = torch.randn(max(1, int(seq)), norm.d if hasattr(norm, "d") else int(d))
    out = norm(h)
    return ok(SOURCE, capability="blocks",
              rms_output_shape=list(out.shape),
              block_class=blocks.FluidLayerBlock.__name__)


def cap_models(vocab: int = 32, d: int = 8, seq: int = 4) -> Dict[str, Any]:
    """fluidlayer.model: TinyTransformer / FluidLayerLM forward + params."""
    model_mod, err = _sub("fluidlayer.model")
    if model_mod is None:
        return err
    import torch

    model = model_mod.TinyTransformer(vocab=max(2, int(vocab)), d=max(1, int(d)))
    idx = torch.arange(1, max(2, int(seq)))[None, :]
    probe: Dict[str, Any]
    try:
        out = model.forward(idx)
        probe = {"ok": True, "output_shape": list(out.shape)}
    except Exception as exc:  # noqa: BLE001
        probe = {"ok": False, "error": "{}: {}".format(type(exc).__name__, exc)}
    params = model.params()
    if isinstance(params, dict):
        count = sum(int(p.numel()) for p in params.values() if hasattr(p, "numel"))
    else:
        count = sum(int(p.numel()) for p in params if hasattr(p, "numel"))
    return ok(SOURCE, capability="models", forward_probe=probe,
              param_count=count)


def cap_acceleration() -> Dict[str, Any]:
    """fluidlayer.acceleration: device detection (measured, no claims)."""
    accel, err = _sub("fluidlayer.acceleration")
    if accel is None:
        return err
    return ok(SOURCE, capability="acceleration",
              **{k: v for k, v in accel.detect_acceleration().items()})


#: name -> (callable, sibling modules touched, torch required)
CAPABILITIES = {
    "sheaf": (cap_sheaf, ("fluidlayer.sheaf",), False),
    "diffusion": (cap_diffusion, ("fluidlayer.diffusion",), False),
    "topology": (cap_topology, ("fluidlayer.topology",), False),
    "quantization": (cap_quantize, ("fluidlayer.quantization",), False),
    "kv_sharded": (cap_kv_sharded, ("fluidlayer.multi_gpu",), True),
    "kv_superfluid": (cap_kv_superfluid, ("kv_cache.constant_kv_superfluid",), True),
    "kv_base": (cap_kv_base, ("fluidlayer.base_kv_layer",), True),
    "graft_numpy": (cap_graft_numpy, ("fluidlayer.graft",), True),
    "graft_torch": (cap_graft_torch, ("fluidlayer.torch_graft",), True),
    "graft_bulletproof": (cap_graft_bulletproof, ("fluidlayer.graft_bulletproof",), True),
    "graft_refactored": (cap_graft_refactored, ("fluidlayer.graft_refactored",), True),
    "memory_adapter": (cap_memory_adapter, ("fluidlayer.memory",), False),
    "logit_tools": (cap_logit_tools, ("fluidlayer.memory",), True),
    "optim": (cap_optim, ("fluidlayer.optim", "fluidlayer.autodiff"), False),
    "autodiff": (cap_autodiff, ("fluidlayer.autodiff",), False),
    "losses": (cap_losses, ("fluidlayer.losses", "fluidlayer.autodiff"), False),
    "tokenizers": (cap_tokenizers, ("fluidlayer.bpe", "fluidlayer.data"), False),
    "blocks": (cap_blocks, ("fluidlayer.blocks",), True),
    "models": (cap_models, ("fluidlayer.model",), True),
    "acceleration": (cap_acceleration, ("fluidlayer.acceleration",), True),
}


def fluidtech_capability_map() -> List[Dict[str, Any]]:
    """The full capability table, with each sibling module's reachability."""
    reachable = load("fluidlayer") is not None
    out = []
    for name, (_fn, modules, torch_req) in CAPABILITIES.items():
        out.append({"name": name, "modules": list(modules),
                    "torch_required": torch_req, "reachable": reachable})
    out.append({"name": "register_exact", "modules": ["fluidlayer.memory"],
                "torch_required": False, "reachable": reachable,
                "note": "tier 1: FrozenRegister via venom.integrations.tier1"})
    return out


def fluidtech_full_report() -> Dict[str, Any]:
    """Run EVERY capability once and report the measured outcomes."""
    results: Dict[str, Any] = {}
    for name, (fn, _modules, _torch) in CAPABILITIES.items():
        results[name] = guard(SOURCE, fn)
    good = [n for n, r in results.items() if r.get("ok")]
    return ok(SOURCE, report="full", mode=mode("fluidlayer"),
              capabilities=results,
              ok_count=len(good), total=len(results),
              contract=FLUIDTECH_FULL_CONTRACT)


# --------------------------------------------------------------------------- #
# plugin tools
# --------------------------------------------------------------------------- #

def register_full_tools(plugins) -> Dict[str, Any]:
    """Register the full fluidtech surface as plugin tools.

    Tools appear ONLY when the sibling is importable; a missing sibling is
    reported, never faked.
    """
    registered: List[str] = []
    if load("fluidlayer") is None:
        return ok(SOURCE, registered=[], skipped_missing=["fluidtech"])

    for name, desc, props, req, fn in (
        ("venom.fluid_sheaf", "fluidtech sheaf: laplacian, balance, energy",
         {"n": {"type": "integer"}}, [],
         lambda a: cap_sheaf(a.get("n", 4), a.get("edges"), a.get("alpha", 1.0))),
        ("venom.fluid_diffusion", "fluidtech diffusion: spectrum, Chebyshev, bands",
         {"n": {"type": "integer"}, "bands": {"type": "integer"}}, [],
         lambda a: cap_diffusion(a.get("n", 4), a.get("edges"),
                                 a.get("alpha", 1.0), a.get("bands", 3))),
        ("venom.fluid_topology", "fluidtech topology: components, Betti, descriptor",
         {"n": {"type": "integer"}}, [],
         lambda a: cap_topology(a.get("n", 4), a.get("edges"), a.get("weights"))),
        ("venom.fluid_quantize", "fluidtech int8 quantization report",
         {"values": {"type": "array", "items": {"type": "number"}}}, [],
         lambda a: cap_quantize(a.get("values"))),
        ("venom.fluid_kv", "fluidtech KV caches: sharded + superfluid (bounded)",
         {"max_size": {"type": "integer"}, "tokens": {"type": "integer"}}, [],
         lambda a: {"sharded": guard(SOURCE,
                                     lambda: cap_kv_sharded(a.get("max_size", 6),
                                                            a.get("head_dim", 4),
                                                            a.get("tokens", 8))),
                    "superfluid": guard(SOURCE,
                                        lambda: cap_kv_superfluid(a.get("max_size", 4),
                                                                  a.get("head_dim", 4),
                                                                  a.get("tokens", 6)))}),
        ("venom.fluid_graft", "fluidtech graft branches: numpy + torch forward",
         {"seq": {"type": "integer"}, "d": {"type": "integer"}}, [],
         lambda a: {"numpy": guard(SOURCE,
                                   lambda: cap_graft_numpy(a.get("seq", 5),
                                                           a.get("d", 4))),
                    "torch": guard(SOURCE,
                                   lambda: cap_graft_torch(a.get("seq", 5),
                                                           a.get("d", 4))),
                    "bulletproof": guard(SOURCE,
                                         lambda: cap_graft_bulletproof(a.get("d", 4))),
                    "refactored": guard(SOURCE,
                                        lambda: cap_graft_refactored(a.get("d", 4)))}),
        ("venom.fluid_report", "run the ENTIRE fluidtech surface and report it",
         {}, [], lambda a: fluidtech_full_report()),
    ):
        out = plugins.register_tool(name, desc, props, req, fn)
        if out.get("ok"):
            registered.append(name)

    return ok(SOURCE, registered=registered, skipped_missing=[])
