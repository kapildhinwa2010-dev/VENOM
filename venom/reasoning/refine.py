"""TMU-inspired layer loop refiner (#2C-3) - the torch side of `loops`.

Re-run one transformer block a few times, folding each extra pass back
into the residual stream through a per-channel gate:

    h <- h + tanh(gate) * delta

With `gate_init=0.0` the gate is zero, tanh(0)=0, and the refinement is
a BIT-EXACT no-op - an untrained LoopRefiner cannot change a single
logit. That matches VENOM's honesty contract: an intervention that has
not earned its effect yet has no effect.

Design source: TMU (github: kapildhinwa2010-dev/TMU) `src/tmu/looping.py`
(DLR-IA), read and re-implemented natively - not imported. How many loops
to run is decided by `venom.reasoning.loops.loops_for` from
ComplexityRouter's complexity score.

What it does NOT claim: that looping improves anything. With a zero gate
it provably changes nothing; with a trained gate its quality effect is
an open measurement, not a claim.
"""
from typing import Optional

import torch
from torch import nn


class LayerLoopRefiner(nn.Module):
    """Re-execute one block `loops` times with a zero-init residual gate.

    forward(block, hidden, loops):
        h = block(h)
        for _ in range(loops):
            delta = block(h) - h
            h = h + tanh(gate) * delta
    """

    def __init__(self, d_model: int, max_loops: int = 3, gate_init: float = 0.0):
        if nn is None:
            raise ImportError("LayerLoopRefiner needs torch - pip install torch")
        super().__init__()
        if d_model <= 0:
            raise ValueError("d_model must be positive")
        if max_loops < 0:
            raise ValueError("max_loops must be >= 0")
        self.d_model = int(d_model)
        self.max_loops = int(max_loops)
        self.gate = nn.Parameter(torch.full((self.d_model,), float(gate_init)))
        self.loops_run = 0

    def forward(self, block: nn.Module, hidden: torch.Tensor,
                loops: Optional[int] = None) -> torch.Tensor:
        n = self.max_loops if loops is None else int(loops)
        n = max(0, min(n, self.max_loops))
        out = block(hidden)
        h = out[0] if isinstance(out, tuple) else out
        if n == 0:
            return h
        for _ in range(n):
            nxt = block(h)
            nxt = nxt[0] if isinstance(nxt, tuple) else nxt
            delta = nxt - h
            h = h + torch.tanh(self.gate) * delta
        self.loops_run += n
        return h
