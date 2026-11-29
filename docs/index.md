# VENOM

**A plug-in layer for any AI.** Training-free middleware that gives a model
persistent memory, a reflex that injects the right fact at the right
moment, sensors that read the model's own internals, and bounded,
verified surgery - without changing a single weight.

```bash
pip install -e .
pytest -q                        # 392 tests; most need no torch and no network
venom serve                      # MCP stdio server
venom attach --model gpt2        # attach, generate, detach, verify bit-exactness
```

## What it is

| Layer | What it does | Module |
|---|---|---|
| Memory | Bounded, digest-guarded exact store; tiers, namespaces, chains, negations | `venom.memory` |
| Reflex | Auto-triggers recall + injects context when the host is uncertain | `venom.reflex` |
| Sensors | Live logits, per-layer entropy, anomaly detection, confidence timeline | `venom.sensors` |
| Surgeon | Neuron census, pruning, head surgery - all drift-gated and revertible | `venom.surgeon` |
| Reasoning | Uncertainty-triggered thinking, best-of-N voting, layer loops, steering | `venom.reasoning` |
| Learning | Hebbian fast weights, sleep-time LoRA consolidation behind a drift gate | `venom.learning` |

## The honesty contract

Every number in this repo is measured. Every intervention is a bit-exact
no-op until it has earned an effect. Missing integrations return
`{"ok": false, "reason": ...}` - they never pretend. See
[Limitations](limitations.md).

Run `venom serve` to expose the 28-tool MCP surface, or read
[the tool reference](tools.md).
