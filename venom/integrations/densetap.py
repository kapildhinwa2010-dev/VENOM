"""Architecture integration: DenseTap.

DenseTap turns a transformer's sequential chain into a weighted DAG:
``h_l = Block(sum_j alpha_lj * h_j)`` where ``alpha_l`` is a softmax over
``l+1`` learned scalars. The whole-model overhead is ``L(L+1)/2 - 1``
scalars - 20 numbers at L=6. Its own measured claim: +2.72 points over
sequential wiring at 20K parameters on a synthetic toroidal task, 3/3 seeds
positive, and NOT validated on language data.

What this adapter does: builds DenseTap's own reference model in both modes
at the same seed, measures the parameter overhead, and runs the repo's own
reduction invariant - dense wiring with one-hot-last taps must reduce
exactly to the sequential model. It is a feasibility probe for a future
"dense-tap mode" in VENOM's bus; nothing here wires a real host.

What it does NOT prove: that dense wiring helps a real VENOM host, or that
the +2.72-point result transfers to language. That needs training the taps
on a real model, which this adapter does not do.
"""
from __future__ import annotations

from typing import Any, Dict

from venom.integrations._base import fail, guard, ok, require

SOURCE_DENSE_TAP = "DenseTap"


def densetap_available() -> bool:
    """Is the DenseTap sibling importable?"""
    from venom.integrations._loader import load
    return load("dense_tap") is not None


def densetap_run(layers: int = 4, d: int = 24, nh: int = 4, din: int = 20,
                 T: int = 3, extra: int = 128, seed: int = 0) -> Dict[str, Any]:
    """Build DenseTap's model in both modes and measure overhead + invariant.

    What it does: instantiates ``DenseCrossLayerTF`` at the sizes given, once
    as ``seq`` and once as ``dense`` with the same seed (so every shared
    weight is identical - the tap scalars are drawn separately), reports the
    parameter counts, and checks the reduction invariant by pinning the taps
    one-hot onto the previous layer and comparing logits.

    What it does NOT prove: any accuracy claim. No training happens here; at
    init the taps are uniform mixtures, and the invariant run is the only
    forward pass performed.
    """
    def _run():
        import numpy as np

        module, failure = require("dense_tap", SOURCE_DENSE_TAP)
        if failure is not None:
            return failure
        model_cls = getattr(module, "DenseCrossLayerTF", None)
        if model_cls is None:
            return fail(SOURCE_DENSE_TAP,
                        "sibling has no DenseCrossLayerTF export")
        seq = model_cls(d=d, nh=nh, L=layers, din=din, T=T, extra=extra,
                        seed=seed, mode="seq")
        dense = model_cls(d=d, nh=nh, L=layers, din=din, T=T, extra=extra,
                          seed=seed, mode="dense")
        n_seq, n_dense = int(seq.npar()), int(dense.npar())
        overhead = n_dense - n_seq
        expected = layers * (layers + 1) // 2 - 1

        rng = np.random.default_rng(seed)
        f = rng.normal(0, 1, (1, T, din)).astype(np.float32)
        cf = rng.normal(0, 1, (1, 8, din)).astype(np.float32)
        lg_seq, _ = seq.fwd(f, cf)
        for l in range(1, layers):
            one_hot = np.zeros(l + 1, dtype=np.float32)
            one_hot[-1] = 100.0
            setattr(dense, f"AL{l}", one_hot)
        lg_dense, _ = dense.fwd(f, cf)
        invariant = bool(lg_seq.shape == lg_dense.shape
                         and np.allclose(lg_seq, lg_dense, atol=1e-4))
        return ok(
            SOURCE_DENSE_TAP,
            layers=layers,
            params_seq=n_seq,
            params_dense=n_dense,
            overhead_scalars=overhead,
            expected_tap_scalars=expected,
            overhead_matches_expectation=overhead == expected,
            tap_count=int(dense.tap_count()),
            reduction_invariant=invariant,
            note=(
                "Overhead and the reduction invariant are measured here; "
                "nothing else is claimed. The +2.72-point result is "
                "DenseTap's own, on a synthetic task, not validated on "
                "language, and NOT reproduced by this call."
            ),
        )
    return guard(SOURCE_DENSE_TAP, _run)
