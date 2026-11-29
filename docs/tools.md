# The tool surface

Twenty-nine MCP tools across two tiers. Tier 1 works with any open-weight
host; Tier 2 is what an API-only host gets. Print them:

```bash
venom tools --names
```

| Tool | Tier | What it does |
|---|---|---|
| `venom.recall(query)` | 1+2 | Exact lookup. Abstains when unknown or corrupted. |
| `venom.remember(key, value)` | 1+2 | Store a fact. Bounded LRU, digest-guarded. |
| `venom.time_now()` | 1+2 | UTC timestamp (hosts have no clock). |
| `venom.uncertainty()` | 1 | Entropy / margin / confidence of the last token. |
| `venom.check_myself()` | 1 | Per-layer self-read of the host's internals. |
| `venom.why()` | 1 | Which layers moved on the last pass. |
| `venom.where(concept)` | 1 | Where a concept lives in the residual stream. |
| `venom.verify(answer)` | 1+2 | verified / contradicted / unknown; repeated mistakes are always contradicted. |
| `venom.negate(key, wrong_value)` | 1+2 | Record a mistake (reflex warning on next recall). |
| `venom.forget(key)` | 1+2 | Retract a fact. |
| `venom.snapshot()` / `venom.restore()` | 1 | State control. |
| `venom.report()` | 1 | Human-readable summary. |
| `venom.search(query)` | 1+2 | Memory search with token overlap scoring. |
| `venom.health()` | 1 | Full diagnostics. |
| `venom.explain()` | 1 | Why the reflex rewrote the last prompt. |
| `venom.compare(a, b)` | 1+2 | Side-by-side verification; ties stay ties. |
| `venom.export()` / `venom.import` | 1+2 | Bulk dump / validated restore (digests travel). |
| `venom.config()` | 1 | Configuration, read-only. |
| `venom.stats()` / `venom.logs()` | 1 | Usage counters / intervention history. |
| `venom.chain(steps)` | 1 | Multi-step workflow runner; `{step}` substitution; every step pays its own budget and obeys caps/read-only. |

The full annotated table with every v0.7+ addition lives in the
[README](https://github.com/kapildhinwa2010-dev/VENOM#the-tool-surface-v030).
