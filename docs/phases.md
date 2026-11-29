# Phase history

| Phase | Version | Theme | Highlights |
|---|---|---|---|
| v0.6.2 | - | siblings + CLI | rule_forager + llm_equation adapters, `venom batch` |
| A | 0.7.0 | memory + reflex | tiers, temporal, namespaces, adaptive margin, gated injection, TOML config, surgery pre-flight, DenseTap |
| B | 0.7.1 | advanced memory | causal chains, content recall, eviction policies, TTL, checksum quarantine, trigger priority, context budget, entropy heatmap, head surgery, REST server |
| C | 0.8.0 | governance | bulk export/import, dedup, audit, validate, gc, read-only mode, tool caps, injection templates, confidence timeline, Conv1D→Linear |
| 2C | 0.9.0 | reasoning + learning | uncertainty-triggered thinking, best-of-N voting, layer loops (TMU DLR-IA), steering, fast weights, sleep-time LoRA, mistake reflex, semantic search |
| D | 0.10.0 | durability + docs | encrypted vaults, migration tool, cross-session peers, delta sync, CLI autocomplete, docs site |
| E | 0.11.0 | semantic reflex + gate artifact | semantic trigger fallback (recall 57.9%→86.8%), semantic fallback in `venom.recall`/`venom batch`, neutral-control fix, 32-token bench budget, tool-call precision gate (95.7%), `e8_gates.json` artifact |
| F | 0.12.0 | full sibling surfaces | fluidtech + TMU wired COMPLETELY: 20/20 fluidtech capabilities + 17/17 TMU capabilities as measured capability registries (`fluidtech_full`, `tmu_full`), 14 plugin tools, `tests/test_full_integrations.py`, `e10_full_integrations.json` artifact |
| G | 0.13.0 | remaining P3s | memory compaction + one-way replication (#6/#19), gradient-free probes (magnitude/pos-embed/ablation/drift/boundary/fatigue #42-#54), prune schedule (#62), weight diff export/import (#67), report compare/heatmap/HTML (#65/#74/#75), `venom.chain` tool (#89, 29 tools), minimal RFC6455 WebSocket server (#85), backend availability probe (#93/#94), Dockerfile (#99); MoE/VLM/distributed deliberately NOT stubbed |
| H | 0.14.0 | the plan's final pass | quantization-aware reports (#60), vocab usage census + zero-execution with shapes kept (#58), block-merge plan (#59), post-prune LoRA recovery hook over the existing gated consolidate (#63), MoE expert census + read-only counters (#91), VLM structural map (#92); ONNX/GGUF backends and distributed VENOM stay honestly unimplemented |

Design sources for 2C: the **TMU** repo (DLR-IA looping) and
**ComplexityRouter** (complexity scoring), read and re-implemented
natively - no code imported.
