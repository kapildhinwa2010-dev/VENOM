# 🐍 THE VENOM-PARASITE — v0.14.0

**A plug-in layer for any AI.** Training-free middleware that gives a model
memory, a clock, and read-access to its own forward pass — without changing
the model, and without training anything.

The host model stays the agent. VENOM serves tools. Every intervention is
measured, bounded, and reversible.

> **Research prototype.** The core logic is verified by unit tests. The central
> trust contract — *attach → detach → bit-exact original logits* — is
> **measured on real models across three architectures**. The remaining
> model-level claims (fix rate, harm rate, tool-call recall) are **not yet
> measured**. See [`LIMITATIONS.md`](LIMITATIONS.md) for exactly what is and is
> not proven, and [`RESEARCH.md`](RESEARCH.md) for the prior art that bounds
> the novelty claim.

---

## The tool surface (v0.3.0)

Twenty-eight tools: the fourteen the plan's TABLE 4 asked for, the state
controls, (v0.7.0) `venom.search` + `venom.health`, (v0.7.1)
`venom.explain` + `venom.compare`, (v0.8.0) `venom.export`,
`venom.import`, `venom.config`, `venom.stats` + `venom.logs`, and
(v0.9.0) `venom.negate`:

| Tool | Tier | What it does |
|---|---|---|
| `venom.recall(query)` | 1+2 | Exact lookup. Abstains when unknown or corrupted. |
| `venom.remember(key, value)` | 1+2 | Store a fact. Bounded LRU, digest-guarded. |
| `venom.time_now()` | 1+2 | UTC timestamp (hosts have no clock). |
| `venom.uncertainty()` | 1 | Entropy / margin / confidence of the last token. |
| `venom.check_myself()` | 1 | Layer-wise consensus: how many layers' logit lens agree with the final top-1. |
| `venom.why(token)` | 1 | Per-layer logit-lens trajectory of a token, and the layer where it overtook the competitor. |
| `venom.where(concept)` | 1 | Which layer carries the information about a concept. |
| `venom.dial(layer, delta)` | 1 | Bounded self-edit. Auto-rolls-back if the drift is too large. |
| `venom.audit()` | 1 | Dead neurons, redundancy, compressibility. **Report only.** |
| `venom.verify(answer)` | 1+2 | verified / contradicted / unknown against memory. A recorded mistake repeated verbatim is always `contradicted`. |
| `venom.negate(key, wrong_value)` | 1+2 | Record a mistake against a stored key (mistake-driven reflex). Recall reports it, verify flags repeats. |
| `venom.forget(key)` | 1+2 | Retract a fact — the memory is not append-only. |
| `venom.snapshot(tag)` | 1+2 | Take a rollback snapshot. |
| `venom.restore(id)` | 1+2 | Restore a snapshot. |
| `venom.report()` | 1+2 | A one-line human-readable state report. |
| `venom.search(query, threshold)` | 1+2 | Token-overlap search over the memory keys, for when the exact key is unknown. Word overlap, NOT embeddings; every result carries its score. |
| `venom.health()` | 1+2 | Full diagnostics: memory, budget, persistence, which sensors are live, which deps exist. Read-only. |
| `venom.explain()` | 1+2 | Why did the last prompt look the way it did? The injector's last decision verbatim - triggers ranked, recalls, rewrite reason - plus stats. Read-only. |
| `venom.compare(a, b)` | 1+2 | Two candidate answers verified against memory side by side. Ties are reported as ties; no winner is invented. |
| `venom.export()` | 1+2 | Full memory dump — keys, values, digests, metadata, chains. Digests travel, so a re-import restores tamper-detection too. |
| `venom.import(records)` | 1+2 | Bulk import, validated per record; failures reported, never silently skipped. Explicit skip/overwrite conflict policy. |
| `venom.config()` | 1+2 | The layer's configuration, READ-ONLY. Tuning is not a tool call — a host must not grade its own homework. |
| `venom.stats()` | 1+2 | Measured usage counters: answers, injections, tool calls, budget events, uptime. |
| `venom.logs(limit)` | 1+2 | The injector's recent interventions (rewrites and no-ops), oldest first. Session scope. |

**Tier 1** = open-weight hosts (everything) · **Tier 2** = API-only hosts
(memory + verify + state). The proxy serves Tier 2 by default, because an API
host has no access to its own internals — offering it `venom.uncertainty`
would be a lie.

### The self-read tools, measured on a real GPT-2

`python experiments/e3_selfread.py --model gpt2`:

| Tool | Result |
|---|---|
| `venom.uncertainty` | entropy **5.9984**, margin **0.0366**, confidence **0.0846**, `is_uncertain: true` — GPT-2 really is unsure after "The capital of France is" |
| `venom.check_myself` | **1 of 12 layers** agree with the final top-1 → verdict "LATE: the final token was decided by the last layers only" |
| `venom.where(" France")` | best represented at **layer 9** (rank 0) |
| `venom.why(" Paris")` | target logit **−8.84** at layer 0 and never overtakes → `decision_layer: null` — GPT-2 did not predict "Paris" at all |
| `venom.audit` | **8 of 11** layer pairs are near-duplicates (cosine > 0.99); 5 of 6 sampled layers are compressible |
| `venom.verify` | `verified` |

Every one of these carries its own caveat in the payload. `check_myself` in
particular states that layer agreement is **not** introspection — a supervised
probe beats a model's own self-report 98.3% to 11.1% (arXiv 2611.15267) and
activation-level detection is content-agnostic (arXiv 2603.05414).

### The P0 gate, measured on a real host

`python experiments/e5_fix_harm.py --model gpt2`:

| | fix rate | harm rate | baseline acc | venom acc |
|---|---|---|---|---|
| VENOM arm | **0.417** | **0.375** | 0.40 | 0.45 |
| neutral-memory control | 0.0 | 0.0 | 0.40 | 0.40 |

The gate is *"fix rate > harm rate"* — it passes. The **neutral-memory
control is clean**: the same bank of facts, stored under keys that match
nothing, changed **zero** answers. Without that control, the fix rate could
just be "any extra text helps".

**What this does not show:** that the layer improves a real workload. A small
model on mundane world-knowledge facts, where the fix rate is largely the
model *copying the injected context*. That is a property of the benchmark.

### Gated self-surgery

`python experiments/e4_gated_prune.py --model gpt2` — **no unit was prunable.**
Every unit of every projection fired at least once over the 10 plan prompts,
so the gate refused to prune. That is the correct outcome: the plan's P5 gate
assumes 10k prompts, and 10 prompts cannot establish that a unit is dead.

### Bounded self-edit, measured on a real GPT-2

`python experiments/e3_selfread.py` → `venom dial --model gpt2 --layer 3`:

| delta | measured drift | outcome |
|---|---|---|
| 0.01 | 0.00646 | applied, verified |
| 0.02 | 0.01240 | applied, verified |
| 0.03 | 0.01794 | applied, verified |
| 0.05 | 0.02809 | **auto-rolled back** (threshold 0.02), host restored bit-exactly |

A dial that moves the host too far is undone automatically. A verifier that
cannot measure is treated as a failure, not as "no drift".

---

## Plug it into anything

**Open-weight models (local):**

```python
from venom.shell import attach

with attach(model, tokenizer) as host:
    host.remember("capital of france", "Paris")
    print(host.chat("what is the capital of france?"))
# model is bit-exact identical to before the `with` block
```

**Any API model (closed — GPT, Claude, Gemini, Llama-API, vLLM, Ollama):**

```bash
venom proxy --upstream https://api.openai.com/v1 --upstream-model gpt-4o-mini
# point your client at http://127.0.0.1:8765/v1
```

**No install at all — one file:**

```python
import venom                      # a single copied file, no dependencies
host = venom.wrap(model, tokenizer)
```

**As MCP tools for any MCP client:**

```bash
venom serve              # all 14 tools over MCP stdio
```

**Drive it from the terminal:**

```bash
venom probe --model gpt2        # one pass, then report what the self-read tools see
venom chat --model gpt2         # interactive chat with VENOM attached
venom batch --model gpt2        # interactive batch: one attach, many queries
venom dial --model gpt2 --layer 3 --delta 0.05   # bounded self-edit + drift
```

### Interactive batches (v0.6.2, extended in v0.11.0)

One attach, many queries, one JSON line per query - the model is loaded once
and every line runs through the reflex, the budget and the memory:

```bash
cat queries.txt | venom batch --model gpt2 --jsonl results.jsonl > results.stream
# or interactively:  venom batch --model gpt2   (then type lines)
```

Flags: `--queries-file FILE` (stdin when omitted), `--remember key=value`
(repeatable, seeds facts before the run), `--jsonl FILE` (also write results
to a file), `--session NAME`, `--dtype`, `--max-new-tokens` (default 32).

Each input line is one of:

| Line | What happens |
|---|---|
| `remember: key=value` | the fact is stored before the next query |
| `forget: key` | the fact is retracted |
| `report:` | one state report (memory health, budget) |
| anything else | a query: `venom.recall` first, generation only on a miss |

Results go to **stdout as JSONL** (each with a per-query recall payload and a
`recalled` flag); progress and errors go to **stderr**, so piping stays clean.
One malformed line comes back as a failure record - it never kills the batch.

**v0.11.0:** a query that misses the exact key now falls back to the same
semantic key match the injection path uses ("the main language spoken in
brazil" recalls `language of brazil`, labelled `reason: semantic_fallback`
with the match `score`), and the `recalled` flag now tells the truth - it was
hardwired against a status value the recall tool never returns, so batch
queries always generated even after a successful recall.

A real run (`gpt2`, 16 tokens):

```json
{"n": 1, "action": "remember", "ok": true, "key": "language of brazil"}
{"n": 2, "action": "query", "ok": true, "query": "the main language spoken in brazil",
 "recalled": true,
 "recall": {"status": "hit", "reason": "semantic_fallback",
            "matched_key": "language of brazil", "score": 0.6251,
            "value": "portuguese"},
 "generated": null}
{"n": 3, "action": "query", "ok": true, "query": "what is the capital of france",
 "recalled": false, "generated": "?\"\n\n\"I don't know,\" said the man"}
```

A recalled query returns the stored fact and skips generation entirely; a
miss falls through to the host model, which then answers (or does not) with
its own weights.

**From the command line:**

```bash
venom fingerprint --model gpt2      # describe a host without attaching
venom attach --model gpt2           # attach, generate, detach, prove bit-exact
venom proxy --upstream URL          # wrap any OpenAI-compatible host
venom tools                         # print the MCP schemas
```

---

## What is verified

| | |
|---|---|
| Test suite | ✅ **416 pass + 1 skip** (core + universal + tools + dials + prune + integrations + tier-1 + full-surface + batch + Phases A, B, C, 2C, D, E, G and H) |
| **Architecture sweep** | ✅ **22 of 30** models discovered across **18 distinct families** — every failure was an access problem (gated/renamed repo), **zero discovery failures** |
| **Sibling-repo integration** | ✅ **23 sibling repos** wired as optional adapters; VENOM still runs with none installed. **Tier-1 backends** (fluidtech exact register, TMU clock) + **FULL surfaces** (fluidtech 20/20 capabilities, TMU 17/17) wired + tested in `tests/test_tier1_integrations.py` and `tests/test_full_integrations.py` |
| **Bit-exact attach → detach on real models** | ✅ **GPT-2 124M, Qwen2.5-0.5B-Instruct, SmolLM2-135M-Instruct** — `bit_exact_during=true`, `bit_exact_after_detach=true`, identical logits hash |
| Architecture discovery | ✅ **no hardcoded paths** — blocks/head/norm found by walking the module graph; `confidence` reported |
| MCP stdio server | ✅ JSON-RPC 2.0 conformance tested (notification vs request, id preservation, error codes) |
| API proxy | ✅ end-to-end tested against a fake upstream (injects AND forwards) |
| Single-file standalone | ✅ bit-exact on all three models, zero install |
| Bus latency overhead (GPT-2, CPU) | ≈ **+2%** (randomised A/B, null-hook control — noise-dominated, see caveat) |
| Fix rate / harm rate on a real host | ✅ **measured, artifact committed** (`e8_gates.json`, runner `experiments/e8_all_gates.py`): GPT-2, 400 facts, fix **0.3125** > harm **0.2812** → P0 gate **PASS**, baseline 0.240 → venom 0.430, neutral-memory control clean (0 injections, 0 changes). Earlier runs at a 12-token budget measured fix 0.263 / harm 0.446 (FAIL) — an unfinished answer counts as harm, so the budget was raised to 32 and **both** runs are kept in the artifact |
| Tool-call recall / precision | ✅ recall on the tool path — exact **619/620 (99.8%)**, fuzzy (the question as a user would type it) **538/620 = 86.8%**; precision **95.7%** of hit-recalls returned the right fact (E8, 620 facts) |
| Introspection gain | ❌ **not measured**, and the literature says be sceptical (see `RESEARCH.md` §2.2) |

**Latency caveat:** on a shared CPU the measurement is noise-dominated — a *null*
hook also measured between 0.87× and 1.09×. The defensible statement is "the
full tap costs about 2% on this machine", **not** a precise number.

---

## How the universality works

`venom/core/discovery.py` replaces the old hardcoded family table. Instead of
knowing that GPT-2 has `transformer.h` and Llama has `model.layers`, it walks
the module graph:

1. find every `nn.ModuleList` whose children look like transformer blocks
   (they have an attention child **and** an MLP/FFN child);
2. score the candidates — block ratio, internal richness, name hints, depth;
3. take the winner, and find the LM head and the final norm without assuming
   a name.

The result: a model whose architecture this code has never seen still attaches.
`fingerprint()` reports a `confidence` score, and `attach()` **refuses** to
attach below a threshold rather than guessing.

```bash
$ venom fingerprint --model gpt2
{
  "family": "gpt2",
  "confidence": 1.0,
  "blocks_path": "transformer.h",
  "num_layers": 12,
  "lm_head_path": "get_output_embeddings()",
  "norm_path": "transformer.ln_f"
}
```

---

## Architecture

```
venom/
├── integrations/        ★ 23 sibling repos as optional adapters
│   │                      (incl. RULE-FORAGER, LLM-EQUATION, DenseTap)
├── core/
│   ├── discovery.py     ★ universal architecture discovery (no hardcoded paths)
│   ├── runtime.py       ★ the framework-agnostic core (VenomRuntime)
│   ├── bus.py           read-only forward hooks; detach restores bit-exactly
│   ├── hostmap.py       legacy family table (kept for compatibility)
│   └── session.py       JSON-serialisable session state
├── shell/
│   ├── attach.py        ★ attach/detach any HF causal LM
│   ├── proxy.py         ★ OpenAI-compatible proxy for any API host
│   └── cli.py           ★ the `venom` command
├── core/
│   ├── probe.py         ★ live logits capture (the self-read sensor)
│   └── dials.py         ★ bounded, verified, revertible self-edit
├── memory/store.py      exact recall + digest guard + bounded LRU + abstain
├── reflex/              triggers, budget, injector (memory → prompt)
├── sensors/             uncertainty, logit lens
├── report/compiler.py   telemetry → natural language
├── verify/              drift (fixed/harmed/shifted/abstained), rollback
├── surgeon/report.py    dead-neuron analysis — report only, never edits weights
├── surgeon/prune.py     ★ gated self-surgery: apply -> verify -> restore
├── bench/               fix-rate vs harm-rate harness + the fact set
├── server.py            MCP JSON-RPC 2.0 stdio server
└── standalone.py        ★ single-file drop-in, no install
```

★ = new in v0.2.0 / v0.3.0

---

## The runtime

`VenomRuntime` is the whole layer minus the model. It owns the memory, the
budget, the reflex and the telemetry — and it produces a *prompt* and reads
*numbers*. It never generates the answer and never touches host weights.

```python
from venom.core.runtime import VenomRuntime, VenomConfig

rt = VenomRuntime(VenomConfig(max_calls=3))
rt.remember("capital of france", "Paris")

rt.observe("what is the capital of france?")
# {'fire': True, 'reason': 'memory_hit', 'key': 'capital of france', ...}

rt.prompt_for("what is the capital of france?")
# 'CONTEXT: Paris | what is the capital of france?'

rt.call_tool("venom.recall", {"query": "capital of france"})
# {'ok': True, 'status': 'hit', 'value': 'Paris', ...}
```

---

## The reflex vs the agent

| | Reflex | Agent |
|---|---|---|
| Driven by | VENOM, automatically | The host, via a tool call |
| Trigger | factual span + low margin + memory hit | the model's own choice |
| Intelligence | none (rule-based) | the host's |
| Cost | ~ms | extra forward passes |
| Budget | every token, cheap | max 3 calls per answer (re-armed per turn) |

The injector refuses **generic keys** (too short to be evidence of relevance)
because memory-induced tool-drift is a *measured* failure mode — see
`RESEARCH.md` §2.3.

---

## Metrics (targets, not results)

| Metric | How measured | Target |
|---|---|---|
| Fix rate | 200 wrong facts → how many became right | ≥ 40% |
| Harm rate | 200 right facts → how many broke | ≤ 2% |
| Tool-call recall | needed a call, called? | ≥ 60% |
| Tool-call precision | called, needed? | ≥ 50% |
| Abstain correctness | corrupted fact → stayed quiet? | ≥ 95% |
| Latency ratio | venom / baseline | reflex ≤ 1.15×, agent ≤ 4× |
| Detach exactness | attach→detach→logit hash | bit-exact — ✅ **verified on 3 architectures** |

---

## Kill criteria

Written down before the results so they cannot be quietly moved:

| When | Signal | Action |
|---|---|---|
| P0 | fix ≤ harm | the memory injection is wrong — debug, do not build further |
| P1 | tool-call recall < 30% | thicken the reflex, demote the agent path |
| P3 | introspection ablation gain = 0 | remove the self-read tools from the product, keep them offline |
| P4 | rollback fails | self-edit stays off, permanently |
| P5 | drift ≠ 0 after pruning | pruning is not lossless → report-only mode, permanently |

`RESEARCH.md` §5 argues that **two of these are more likely to fire than not**,
based on published results.

---

## Install

```bash
pip install -e ".[dev]"          # core, zero dependencies
pytest -q                        # 354 tests; most need no torch and no network

pip install -e ".[torch]"        # + torch, transformers, numpy
pip install -e ".[dev,torch]"
```

Experiments:

```bash
python experiments/e1_bus_detach.py         # bit-exactness + latency (GPT-2)
python experiments/e1b_latency_isolated.py   # randomised A/B latency isolation
python experiments/e2_universal_attach.py    # universal attach across 3 architectures
python experiments/e3_selfread.py            # the self-read tools on a real model
python experiments/e2b_architecture_sweep.py # 30 architectures, meta-device
python experiments/e4_gated_prune.py         # gated self-surgery + drift proof
python experiments/e5_fix_harm.py           # the P0 gate + neutral-memory control
```

---

## The surgery stack (new in v0.5.0)

The plan's "dead neuron removal" is now implemented, end to end, and it comes
with the write surface it needs.

```bash
venom census  --model gpt2 --prompts "a||b||c"      # per-neuron census
venom kill    --model gpt2 --prompts "calib||..." \
              --heldout "held||..." --mode remove   # kill + verify + roll back
venom install /path/to/model                        # make it addressable
venom write   --model gpt2 --action describe        # the full write surface
```

| Module | What it does |
|---|---|
| `venom/surgeon/census.py` | Per-**neuron** activation census. Counts, for every FFN unit, how many prompts made it fire. Separates exactly-dead from rarely-active. |
| `venom/surgeon/write.py` | The **full write surface**. `zero_units`, `remove_units` (a real shape rewrite), `set_weight`, `set_attr`, `load_state_dict`. Every mutation is journaled and snapshotted; a shape rewrite is undoable. |
| `venom/surgeon/kill.py` | The killer: census → refuse if nothing is dead → apply → verify the drift on a **disjoint held-out set** → roll back if it is over the threshold. |
| `venom/install.py` | Installs a `venom.manifest.json` into a model directory: the fingerprint, the writable surface, the capabilities, the guarantees and the non-guarantees. |

Three MCP tools were added: `venom.census`, `venom.kill`, `venom.write`
(Tier 1 only - they need the host's internals).

**What it is not.** `venom.write` can damage a model. It offers
*reversibility and an audit trail*, not *prevention*. Pruning buys memory and
compute, not intelligence.

### Measured on real GPT-2

| | Result |
|---|---|
| Census, 12 calibration prompts, 36 864 FFN units | **0** exactly-dead units, **0** rarely-active |
| Kill on real GPT-2 | correctly **refused** - nothing was dead, nothing was modified |
| Kill on a controlled fixture (12 units zeroed on purpose) | found all 12, removed them, drift on the held-out set **0.0**, top-1 agreement **1.0** |
| Shape rewrite, `mode="remove"`, 8 units of `mlp.c_fc` | `3072 → 3064`, consumer `mlp.c_proj` reshaped with it, model still runs, drift **0.2255**, top-1 agreement **1.0** |
| Restore after the shape rewrite | **bit-exact** - drift back to **0.0** |
| Install | manifest written, **49** writable modules, **no weight changed**, reload through the manifest gives a working write surface |

## The automated pipeline (v0.6.0)

One call runs every feature, feeds the answers into **one ordered ladder**,
and applies what the ladder decides. Nobody hand-picks neurons.

```bash
venom auto --model gpt2 \
  --prompts "calib one||calib two" \
  --heldout "held one||held two" \
  --mode remove --dry-run
```

The ladder is a MATLAB-shaped chain — **the first matching rule wins**:

```
1. if the unit fired on exactly zero calibration samples  -> REMOVE
2. elif it fired on < 0.1% of samples                    -> ZERO
3. elif its layer is a near-duplicate of another layer    -> FLAG_LAYER
4. elif its layer is compressible and flat-tailed        -> FLAG_COMPRESS
5. else                                                  -> KEEP
```

Only `REMOVE` and `ZERO` touch weights, and both go through the usual gate:
apply → measure the drift on a **disjoint held-out set** → roll back if it is
over the threshold. `FLAG_LAYER` and `FLAG_COMPRESS` are report-only.

Every stage is **native** — no sibling repo needed:

| Stage | Native implementation | What it asks |
|---|---|---|
| census | `venom/surgeon/census.py` | which units fired on how many prompts |
| redundancy | `venom/sensors/audit.py` | which consecutive layers look alike |
| compressibility | `venom/sensors/audit.py` | which layers have a low effective rank |
| twin towers | `venom/surgeon/pipeline.py` | which layers are near-duplicates (cross-layer) |
| skip-run | `venom/surgeon/pipeline.py` | does skipping the block change the output? |
| power-law | `venom/surgeon/pipeline.py` | is the spectrum structured or flat? |

### Measured on two small models

| | GPT-2 124M | SmolLM2-135M-Instruct |
|---|---|---|
| FFN units scanned | 36 864 | 92 160 |
| exactly-dead units | **0** | **0** |
| rarely-active units | **0** | **0** |
| near-duplicate layer pairs | 8 | 22 |
| twin-tower clusters | 1 (max cos **0.9999**) | 2 (max cos **0.99999**) |
| compressible layers | 5 of 6 | 5 of 6 |
| skip-run on layer 0 | Δ **83.56**, **not** skippable | Δ **37.81**, **not** skippable |
| ladder: REMOVE / ZERO | **0 / 0** | **0 / 0** |
| ladder: FLAG_LAYER / FLAG_COMPRESS | 24 576 / 6 144 | 67 584 / 6 144 |
| ladder: KEEP | 6 144 | 18 432 |
| weights changed | **none** | **none** |

**The interesting part is a contradiction the pipeline surfaces.** Redundancy
says 8 near-duplicate layer pairs (cosine > 0.99), but the skip-run test says
skipping a block changes the output by **83.56** in the logits — the layer is
doing real work. A pipeline that trusted redundancy alone would have flagged
8 layers as removable. That is the trap the plan's "redundant layers" feature
would have walked into, and it is why the ladder treats redundancy as
`FLAG_LAYER` (report-only) rather than as a licence to cut.

## Phase A (v0.7.0) — memory, reflex, tools, surgery safety

The 100-feature plan's first phase, built one feature at a time, each with
its honest limits:

| # | Feature | What it actually is |
|---|---|---|
| 1 | **Memory tiers** | `remember(key, value, tier=hot/warm/cold)`. A tier is an eviction priority (cold evicted first, hot last); a hit promotes one tier up. Not a correctness claim. |
| 2 | **Temporal metadata** | Every write records a timestamp; every hit reports `age_s`; stats report the tier counts and the oldest entry. Nothing expires on its own. |
| 8 | **Namespace isolation** | `VenomConfig(namespace="tenant-a")`. Keys are prefixed, and a namespaced store loading a shared persistence file sees only its own prefix. Two agents, one file, no leaks. |
| 16 | **Fuzzy recall + threshold** | `MemoryStore.search(query, threshold)` — overlap coefficient between the query's words and each key. Explicitly word overlap, NOT embeddings; scores returned with every result. |
| 21/23 | **Adaptive margin threshold** | `venom.reflex.calibrate.calibrate(model, tok, prompts)` measures the host's margin distribution and suggests a percentile-based `low_margin` threshold. The default 0.15 was a guess; this replaces the guess with a measurement. |
| 28 | **Uncertainty-gated injection** | `inject_only_uncertain=True` — the runtime consults the live probe and injects only on a measured `is_uncertain`. Without a probe, the reflex never injects (the memory stays available as a tool). |
| 32 | **Injection rate limiting** | `max_injections_per_window` / `injection_window` — a reflex that rewrites every prompt is a config choice now, not a fate. 0 = unlimited, the old behaviour. |
| 36 | **DenseTap adapter** | Builds the sibling's reference model in both modes, measures the parameter overhead (L(L+1)/2−1 scalars, verified exact) and its own reduction invariant (dense with one-hot-last taps ≡ seq). A feasibility probe for a future bus mode — no accuracy claim is made or reproduced. |
| 64/71 | **Pre-flight safety check** | `venom.surgeon.pipeline.preflight(...)` — held-out disjointness and size, the touched-unit fraction (capped), and a `safety_score` that is simply the fraction of units left untouched. `auto_surgery` runs it before the apply stage; an unsafe plan is reported, not applied. It measures the plan, not the outcome. |
| 70 | **Held-out auto-split** | An empty held-out set is auto-split from the tail of the calibration prompts — disjoint by construction, deterministic, and reported. With < 5 prompts it refuses rather than fake a holdout. |
| 76 | **`venom.search`** | The search above, as an MCP tool (Tier 1+2). |
| 79 | **`venom.health`** | Diagnostics as an MCP tool: memory health, budget, persistence file status, live sensors, available deps. Read-only. |
| 97 | **TOML config** | `VenomConfig.from_toml("venom.toml")` — a `[venom]` table builds the config; unknown keys are rejected loudly, not silently ignored. |

**Why the sibling repos were not imported:** the plan's `HierarchicalMemory`,
`TemporalMemory` and `ECC-Memory` are template stubs — three identical dummy
MLPs with no memory logic to call. Integrating them would have been a lie, so
their features are implemented natively here instead, and this note is the
receipt. `DenseTap` is the one Phase-A sibling with real, verified logic.

## Phase B (v0.7.1) — advanced memory, ranked reflex, self-explanation

The plan's second phase, same contract — one feature at a time, every limit
stated:

| # | Feature | What it actually is |
|---|---|---|
| 3 | **Causal chains** | `store.link(key, next_key)` + `store.chain(key, max_hops)` — caller-declared edges between stored facts, walked on demand. The store refuses to link facts it does not hold and never infers a link; a cycle is cut, not followed. Retrieval, not inference. |
| 4 | **Content-addressable recall** | `store.recall_content(value)` — find a fact by its exact value (sha256 digest match), key optional. A hit is certain; a miss proves nothing about similarity, because paraphrases miss. |
| 5* | **Integrity-checked persistence** | The persisted blob carries a sha256 checksum over its memory array. A mismatch QUARANTINES the file — nothing is loaded, `stats()` reports `quarantined: true`. This is DETECTION, not error correction: no ECC/Reed-Solomon code is implemented, and the docstring says so. |
| 7 | **Fact confidence + source** | `remember(..., confidence=0..1, source="...")` — caller-supplied metadata, stored verbatim and returned on recall. The store never re-weights facts on its own. |
| 11 | **Eviction policy plugins** | `MemoryStore(policy=...)`: `tier` (default), `lru`, `fifo`, `lfu`, `ttl`, plus `register_eviction_policy(name, fn)` for custom ones. TTL entries also expire at recall time (abstain, then removed). A policy that raises falls back to LRU — eviction must never take the host down. |
| 22 | **Trigger priority queue** | `Reflex.triggers(text)` returns EVERY firing trigger, ranked (`memory_hit` outranks `low_margin` by default, caller-overridable). The injector reports the full ranked list with every decision. |
| 24 | **Context window budget** | `Injector(context_budget=ContextBudget(max_chars))` — drops the lowest-priority recalls until (prefix + prompt) fits; if even one recall cannot fit, injects nothing rather than truncate the question. CHARACTERS, not tokens — a conservative bound, not a tokenizer. |
| 37 | **Entropy heatmap** | `venom.sensors.heatmap.entropy_heatmap(taps, norm, lm_head)` — per-layer logit-lens softmax entropy (nats) over the full vocabulary, rendered as an ASCII heatmap. Describes how spread out each readout is; NOT a hallucination score. |
| 38 | **Layer anomaly detection** | `venom.sensors.anomaly.detect_layer_anomalies(taps)` — z-scored hidden-state L2 norms across layers. The plan asked for ATTENTION anomaly detection; the bus captures hidden states, not attention weights, so this is the honest version and says so. With few layers \|z\| is mathematically bounded — the detector is honest, not weak. |
| 57 | **Attention-head surgery** | `venom.surgeon.heads`: `head_layout` (structural weight norms per head — NOT usage) and `zero_heads` / `restore_heads` (shape-preserving, explicit backup). GPT2-style q\|k\|v packing only. Does NOT run the FFN drift gate — the caller verifies on a held-out set before accepting. |
| 77 | **`venom.explain`** | The injector's last decision verbatim — including a decision not to act — plus the running stats. Degrades honestly when no injector is wired. |
| 78 | **`venom.compare`** | Two answers verified against memory side by side; a tie is reported as a tie, never a coin-flip winner. |
| 86 | **REST API server** | `venom.shell.rest.serve()` — stdlib-only HTTP over the same tool handlers. Binds to 127.0.0.1 ONLY; any other address raises at construction (no auth exists, so the network is not invited). |
| 96 | **Plugin system** | `PluginRegistry.register_tool(name, schema, fn)` — third-party tools with the same budget and exception guards as built-ins. A plugin CANNOT shadow a built-in: `register_tool("venom.recall", ...)` is refused. |

\* Feature #5 of the plan was "ECC-protected persistence (Reed-Solomon)". A
real ECC implementation that was not tested against injected bit errors would
be a claim without a measurement — so what shipped is checksum-based
detection with quarantine, labeled as exactly that.

## Phase C (v0.8.0) — bulk memory, tool governance, trajectories

The plan's third phase, same contract:

| # | Feature | What it actually is |
|---|---|---|
| 9 | **Bulk import/export** | `store.export()` (JSON-ready dict, digests included) + `store.import_entries(records, on_conflict=skip/overwrite)`. Every record validated individually; failures reported, never silently skipped. An import is a RESTORE — supplied digests are kept, so tamper-detection survives a round trip. |
| 10 | **Memory deduplication** | `store.deduplicate()` merges entries whose values are BYTE-IDENTICAL (same digest). It does not claim the merged keys were synonyms — no embeddings, no semantics. Dangling chain links are left for `gc()` to report honestly. |
| 14 | **Audit trail** | An append-only, in-memory record of every write (remember / delete / link / import / dedup) with timestamp and session. SESSION SCOPE — it is not persisted, and the API says so. |
| 15 | **Schema validation** | `store.validate()` checks entry shape, digest matches, tier and confidence ranges, chain endpoints — reporting each problem individually, never silently "fixing". |
| 17 | **Garbage collection** | `store.gc()` removes only OBJECTIVE garbage: expired entries and chain links whose endpoints no longer exist. Nothing is judged important; only the caller's traffic knows that. |
| 80/81 | **`venom.export` / `venom.import`** | The above as MCP tools (Tier 1+2). |
| 82 | **`venom.config`** | The configuration, READ-ONLY. Tuning is deliberately not a tool call: a host that could edit its own guard rails would grade its own homework. |
| 83 | **`venom.stats`** | Measured usage counters (answers, injections, tool calls, budget events, uptime). Counters only — nothing inferred. |
| 84 | **`venom.logs`** | The injector's recent interventions — rewrites AND no-ops — oldest first, session scope. |
| 87 | **Tool permissions** | `read_only_tools=True` (config or handler): every state-changing tool is refused at dispatch, BEFORE the budget is touched, so refusals never mute a read-only host. Enforcement, not advice. |
| 88 | **Per-tool caps** | `tool_caps={"venom.dial": 2}` — a total lifetime cap per tool name for the handler. A tool whose cap is burnt does not come back by asking again. |
| 25 | **Injection position** | `Injector(position="prefix" (default) / "suffix")`. A FORMAT choice only — no claim that either position is more accurate; that needs a benchmark, and none is run here. |
| 29 | **Injection templates** | `Injector(template="Facts: {context}\nQ: {prompt}")` — a caller-supplied phrasing; both slots required, validated at construction. |
| 40 | **Confidence timeline** | `venom.sensors.timeline.confidence_timeline(model, tok, text)` — one forward pass, per-position next-token entropy/margin/probability across the whole input. NOT word-importance: a high-entropy position can be genuinely open-ended. |
| 72 | **Conv1D → Linear** | `venom.surgeon.convert.to_linear(model)` — GPT-2's transposed Conv1D projections become nn.Linear in place, bit-identical outputs (verified `torch.equal`). The first step any Linear-speaking pruning tool needs. |

## Phase 2C (v0.9.0) — reasoning, real-time learning, mistake reflex

The reasoning/learning phase, same contract. Design sources are two
profile siblings, read and re-implemented natively (not imported): **TMU**
(`src/tmu/looping.py`, the DLR-IA per-layer loop pattern with zero-init
gates) and **ComplexityRouter** (`complexityrouter.py`, the complexity
score). Every intervention is a bit-exact no-op until it has earned an
effect - zero gates, zero B matrices, alpha=0 hooks.

| Feature | What it actually is | What it does NOT prove |
|---|---|---|
| **Uncertainty-triggered thinking** | `venom.reasoning.think` - when the probe's last margin < `think_threshold`, the runtime rewrites the prompt into CoT/scratchpad form (`VenomConfig.auto_think=True`). Measured rewrites counted in telemetry. | The measurement is one turn STALE by construction (it acts on the previous forward pass). A wrapped prompt is a hint; a weak host may ignore it. Off by default. |
| **Best-of-N voting** | `venom.reasoning.vote.best_of_n(generate_fn, prompt, n, verify_fn)` - N samples, each verified against memory, first verified wins; otherwise majority under normalization; equal support is reported as a tie. | The caller owns generation. Majority is agreement, NOT truth - majority fallback is labelled `selection="majority"`. |
| **Layer loops (DLR-IA)** | `venom.reasoning.refine.LayerLoopRefiner` - re-runs one block `loops` times, `h += tanh(gate) * delta`. Gate zero-init: bit-exact no-op (verified `torch.equal`). `venom.reasoning.loops.loops_for(score)` maps ComplexityRouter's `complexity_score` to loop counts, clamped + monotone. | With a zero gate it provably changes nothing; with a trained gate the quality effect is an open measurement, not a claim. |
| **Activation steering** | `venom.core.steering` - `SteeringVector.build` (mean positive minus mean negative hidden state, ActAdd recipe) + `Steerer.attach` forward hooks, `alpha=0` is a bit-exact no-op, `detach()` restores base logits exactly (verified). `max_norm` caps runaway vectors. | Building/attaching a vector is a mechanism, not a benefit claim. Wrong layer indices raise. |
| **Hebbian fast weights (TTT)** | `venom.learning.fastweights.FastWeightMemory` - a session-scope matrix OUTSIDE the model, `W <- decay*W + lr*outer(v,k)` per interaction, `apply(x) = x + W@x` bounded by a row-norm cap, `reset()` at session end. | Zero matrix applies exactly nothing. Whether the nudges help is the caller's measurement. |
| **Sleep-time LoRA consolidation** | `venom.learning.lora.consolidate(...)` - trains rank-decomposed adapters on the day's remembered examples (real autograd, adapter params only, rank<=16) and ACCEPTS them only when held-out logit drift <= `drift_threshold`. Fail -> adapters zeroed AND detached; base restored bit-exactly (verified). | The drift gate is a guard rail against forgetting, not a quality metric. Passing means "old logits barely moved", not "new knowledge is correct". |
| **Mistake-driven reflex** | `store.negate(key, wrong_value)` + `venom.negate` tool (29 tools now). Recall reports negatives; the injector renders them as `[WRONG, do not say: ...]`; `venom.verify` flags a repeated mistake as `contradicted` with `repeated_mistake`. Negations persist with the memory. | Negations are caller-asserted, not measured truth. The verbatim-match limitation of verify applies to them too. |
| **Semantic search (bonus)** | `venom.memory.semantic` - `HashingEmbedder` (deterministic char-ngram hashing, offline) or `MiniLMEmbedder` (local sentence-transformers weights, lazy-loaded). `SemanticMemory.search` scores cosine similarity over keys AND values. | Hashing embeddings know morphology, not meaning ("car" vs "automobile" stay far apart). Scores are similarity, never verification. |

Siblings read for this phase: `TMU` (DLR-IA looping), `ComplexityRouter`
(complexity scoring) - cloned, studied, re-implemented natively; no code
imported, no dependency added.

## Phase D (v0.10.0) — durability, migration, docs

The durability phase, same contract - nothing here invents data or claims
a security property it cannot measure:

| # | Feature | What it actually is | What it does NOT prove |
|---|---|---|---|
| 18 | **Encrypted memory at rest** | `venom.memory.vault.Vault` + `store.save_vault(path, passphrase)` / `MemoryStore.from_vault(...)`. PBKDF2-HMAC-SHA256 (200k iterations, 16-byte salt), SHA-256 counter-block keystream, HMAC over the whole envelope. A wrong passphrase and a tampered file both return `bad_mac` - the envelope never says which. | A purpose-built STDLIB construction, NOT an audited cipher suite - it defends a fact file against casual reading and tampering, not a motivated cryptanalyst. Protects at REST only; a running session holds plaintext in process memory. |
| 20 | **Memory migration tool** | `venom.memory.migrate` - `detect_version`, `migrate_blob` (v1/v2 -> v3 with DOCUMENTED defaults: tier=hot, confidence=1.0, source=host, seq=index), `migrate_file` (backs up to `.bak` first, re-checksums, refuses to down-grade a newer blob). | It never invents data - missing fields get defaults, not guesses. Anything unrecognisable is reported, not forced. |
| 12 | **Cross-session linking** | `store.link_peer(name, other_store)` + `recall_peer` / `recall_all`. Peer facts are labelled `peer:<name>` and NEVER copied into the local session - explicit read-through, not silent mixing. | A peer is read at call time; it is not a replication or sync system. |
| 13 | **Delta encoding** | `store.export_delta(since_seq)` - entries added/updated after a bookmark, digests travelling; `import_delta` applies them (overwrite default). The `seq` field is now persisted and restored verbatim, so cursors survive restarts. | Deletions are NOT captured (no tombstones) - the docstring says so; use a full export when deletions matter. |
| 98 | **CLI autocomplete** | `venom autocomplete --shell bash\|zsh\|fish` - a static completion script to source. | A generated suggestion, not parser reflection: new subcommands need the script updated. |
| 100 | **Docs site** | `mkdocs.yml` + `docs/` (index, tool surface, phase history, limitations). `pip install mkdocs && mkdocs serve`. | Static files; mkdocs itself is not a dependency. |

## v0.11.0 — semantic reflex, and three gate-harness corrections

Three changes, all driven by measured failures, not by tuning until a gate
turned green:

| # | Change | Why (the measurement that forced it) |
|---|---|---|
| 1 | **Semantic trigger fallback** — when no n-gram of the question matches a stored key, the reflex fires once on the best `SemanticMemory.best_key` match (char-ngram cosine ≥ 0.55) and the injector recalls that key. `Reflex(semantic=False)` restores the old behaviour bit-for-bit. | Fuzzy tool-path recall was **57.9%** — 260 questions were paraphrases ("main language spoken in Brazil") that never verbatim-match the stored key ("language of brazil"). With the fallback: **86.8%**. The threshold sits above every observed wrong-key score (0.40–0.48) and below the median correct one (0.80). |
| 2 | **Neutral-control keys made genuinely unrelated.** The old control stored facts under `"unrelated fact {key}"` — a prefix on the fact's own key. Semantic matching sees through prefixes: the control matched **541/620** of its own questions and the reflex fired on it (control arm: 100 injections, 25 answers changed). Control keys are now filler phrases from an unrelated domain, verified **0/620** matches, and a regression test keeps the control silent. | A semantic matcher makes "unrelated fact X" semantically EQUAL to X. A key prefix does not make a key neutral. |
| 3 | **Bench token budget 12 → 32.** | At 12 new tokens a base model given an injected context prefix often spent the whole budget echoing the context separators (`" | | | ..."`) and never emitted an answer — and an unfinished answer is counted as HARM. GPT-2, 400 facts: fix 0.263 / harm 0.446 (FAIL) → fix 0.3125 / harm 0.2812 (**PASS**) at 32. Both runs stay in the artifact. |

What none of this proves: the fix rate is still largely the host COPYING the
injected context, the semantic embedder knows morphology rather than meaning,
and the multi-model picture (smaller models) is unchanged or worse — see the
gate table.

## Real-time learning loop — a manual run, replayed

A manual interactive session (owner-run, GPT-2 + VENOM) asked 10 mundane
questions in 10 rounds; after every WRONG answer the fact was learned into
memory in real time (`learned_in_realtime`) — no weights changed, the fact
just became a memory-bank entry that the reflex injects next round:

| Run | Round 1 | Round 2+ (stable) | Fixed in one round | Never fixed |
|---|---|---|---|---|
| Manual session (transcript in `e9_realtime_learning.json`) | **20%** (2/10) | **70%** (7/10), 9 rounds, **zero regressions** | 5+7→12, sky→blue, Japan→Tokyo, √64→8, water→H2O | Romeo & Juliet, boiling point, 10×10 |
| Replay (`experiments/e9_realtime_loop.py --model gpt2 --rounds 10`) | **30%** (3/10) | **60%** (6/10), stable | sky→blue, √64→8, water→H2O | 5+7, Romeo & Juliet, boiling point, 10×10 |

Both runs show the same shape: one round of real-time learning, then a
stable plateau, and **not one correct answer ever flipped back to wrong**.

What this does NOT show: correctness is substring matching, the manual run
had no neutral-memory control, and the never-fixed questions are the loop's
real limit — the fact was learned every round, but the host kept ignoring
the injected context for them. Learning into memory is only as good as the
host's willingness to read what is injected.

Full transcript (verbatim), per-question outcomes and the replay are in
[`e9_realtime_learning.json`](e9_realtime_learning.json).

## Tier-1 sibling integrations: fluidtech + TMU

Two big siblings are wired as **tier-1 backends** — the sibling's exact,
verifiable core — AND as **full-surface capability registries** (v0.12.0):
EVERY module of BOTH repositories is wired, capability by capability, with
nothing re-implemented and nothing faked.

| Sibling | Tier 1 (exact core) | Full surface (v0.12.0) |
|---|---|---|
| **fluidtech** | `FrozenRegister` — append-only, write-once, 20-byte slot table; recall verifies a 64-bit key AND a 4-byte embedding signature and fails loud on mismatch | **20 capabilities, all measured OK**: sheaf Laplacian/energy, diffusion spectrum + Chebyshev bands, topology (Betti/Hodge/descriptor), int8 quantization, 3 KV-cache families (sharded round-robin, superfluid, combined base layer), 4 graft branches (numpy/torch/bulletproof/refactored), SheafMemoryAdapter, logit_override + budget_split, Adam, autodiff graph, losses, BPE + char tokenizers, RMSNorm/blocks, TinyTransformer/FluidLayerLM, acceleration probe |
| **TMU** | `AdvancedInternalClock` — elapsed/step time, token count, budget pressure | **17 capabilities, all measured OK**: cyclic time features, TimeManagementUnit (reported WITH its measured identity-at-init property), temporal fusion, capability heads, pace + advanced pace, traffic (basic + advanced), system monitor, both loop planners, prompt difficulty, anchor scheduler, layer importance, confidence-from-logits, per-layer timer, demo data, CUDA cycle timer (honest `cuda_required` on CPU), plugin/transplant/looped-forward availability |

```python
from venom.integrations.tier1 import FluidTier1, TmuClockTier1, register_tier1_tools

reg = FluidTier1(capacity=1024)     # tier 1 ONLY: the exact register
reg.remember("capital of france", "Paris")
reg.recall("capital of france")     # {'ok': True, 'value': 'Paris', ...}

# as MCP plugin tools (only registered when the sibling is importable):
from venom.tools.plugins import PluginRegistry
plugins = PluginRegistry()
register_tier1_tools(plugins)
runtime.bind_host(plugins=plugins)
# venom.fluid_remember / venom.fluid_recall / venom.fluid_stats
# venom.clock_tick / venom.clock_state
```

The value text lives in a local id→text table the wrapper owns; the
register guarantees the *id* is exact and fail-loud, not the text table —
stated, not hidden. Missing siblings degrade to `{"ok": False, ...}`;
`MemoryStore` stays the default memory and Python's `time` the default
clock. Tested in `tests/test_tier1_integrations.py` (skips honestly when a
sibling is absent).

### Full sibling surface (v0.12.0) — EVERY module of BOTH repos

```python
from venom.integrations.fluidtech_full import (fluidtech_full_report,
                                               register_full_tools as fluid_tools)
from venom.integrations.tmu_full import (tmu_full_report,
                                         register_full_tools as tmu_tools)
from venom.tools.plugins import PluginRegistry

print(fluidtech_full_report()["ok_count"])   # 20 / 20 (measured)
print(tmu_full_report()["ok_count"])         # 17 / 17 (measured)

plugins = PluginRegistry()
fluid_tools(plugins); tmu_tools(plugins)
# 14 new tools: venom.fluid_sheaf…report, venom.tmu_time_features…report
```

| Tool | What it runs |
|---|---|
| `venom.fluid_sheaf` | fluidtech sheaf: signed Laplacian, balance residual, sheaf energy |
| `venom.fluid_diffusion` | spectral summary, Chebyshev coefficients, band filter bank, jam time |
| `venom.fluid_topology` | connected components, Betti numbers, topological descriptor |
| `venom.fluid_quantize` | int8 round-trip with the measured error report |
| `venom.fluid_kv` | sharded KV cache + superfluid long-term memory (both bounded) |
| `venom.fluid_graft` | all four graft branches, each probed and reported honestly |
| `venom.fluid_report` | the entire 20-capability fluidtech surface |
| `venom.tmu_time_features` | cyclic calendar features for a timestamp |
| `venom.tmu_pace` | pace decision: active layers, token budget, temperature, refine passes |
| `venom.tmu_loop_plan` | both loop planners (basic + advanced) |
| `venom.tmu_difficulty` | prompt difficulty heuristic (no model needed) |
| `venom.tmu_traffic` | traffic monitor: request start/end + snapshot |
| `venom.tmu_system` | system monitor snapshot (CPU returns the sibling's fallback values) |
| `venom.tmu_report` | the entire 17-capability TMU surface |

Honesty notes, carried from the siblings' own docs: `TimeManagementUnit` is
the identity at init (the report MEASURES and states this); the CUDA cycle
timer reports `cuda_required` without a GPU; the bulletproof graft's
crypto claims are the sibling's own; heavy gpt2 paths (transplant mount,
looped generation) are availability-probed here and exercised in
`experiments/e10_full_integrations.py`. Tested in
`tests/test_full_integrations.py` (20 tests). Artifact:
[`e10_full_integrations.json`](e10_full_integrations.json).

## Phase G (v0.13.0) — the remaining P3s of the 100-feature plan

Every feature the plan still owed, built with the same contract: measured,
bounded, and honest about what it does NOT prove.

| # | Feature | What it actually is | What it does NOT prove |
|---|---|---|---|
| 6 | **Memory compaction** | `store.compact(threshold)` — merges entries whose keys AND values are BOTH near-identical (char-ngram cosine ≥ threshold). A similar key with a different value is a different fact and is kept. | Semantic merging — "car" vs "automobile" stay separate; only character overlap is measured. |
| 19 | **Replication** | `store.pull_from(source)` (one-way snapshot copy, digests travelling), `snapshot_replica(path)` + `MemoryStore.from_replica(...)` (checksum-verified; a tampered replica QUARANTINES). | Live sync or delete propagation — deletions in the source are NOT mirrored; the report says so. |
| 42/44 | **Activation magnitude + position-embedding health** | `venom.sensors.probes` — per-layer residual L2 norms, and the cosine decay of the position table against position 0. | Health verdicts — depth growth and geometry are described, not judged. |
| 48 | **Layer-dropout sensitivity** | `layer_sensitivity(model, tokenizer, text)` — ablates each block to identity and measures the final-distribution shift (top-1 change + KL), gradient-free, n+1 forwards. | A prune-safety ranking — ablation sensitivity and prune-safe-ness are different questions. |
| 50 | **Embedding drift detector** | `embedding_drift_fingerprint(model)` + `embedding_drift(a, b)` — a deterministic geometric fingerprint of the embedding table; identical tables → delta 0.0. | Semantic drift — embeddings can move while behaviour stays fixed. |
| 53 | **Knowledge boundary detection** | `boundary_report(store, questions)` — where the MEMORY BANK's coverage ends over a question set (covered / barely / uncovered). | The MODEL's knowledge — the host may know what the store lacks. |
| 54 | **Model fatigue indicator** | `fatigue_report(...)` — output instability across repeated identical calls. Greedy decoding is deterministic; the report says so instead of calling stability a success. | A health score — with sampling, variance may be GOOD. |
| 62 | **Pruning schedule** | `venom.surgeon.schedule.plan(target, steps, warmup)` — a monotone sparsity ramp ending exactly at the target; `check_progress` reports on/ahead/behind. | An executed prune — the surgeon stays report-only; the caller applies steps. |
| 67 | **Weight diff export/import** | `venom.surgeon.weight_diff` — per-tensor SHA-256 digests (float32-normalised), diff of two snapshots, export of named tensors, import with name+shape validation, `dry_run`. | A full checkpoint, or a guarantee the restored weights are GOOD. |
| 65/74/75 | **Report comparison, impact heatmap, HTML export** | `compare_reports(a, b)` (field deltas), `impact_heatmap_text` (ASCII bars, signs kept), `render_html(report)` (standalone page, escaped). | New analysis — they render whatever they were given. |
| 89 | **Tool chaining** | `venom.chain` (29th tool) — multi-step workflows with `{step}` substitution; every step re-enters the same dispatch, so budget/caps/read-only all apply per step; chains do not nest. | A governance bypass — a refused step refuses inside the chain. |
| 85 | **WebSocket server** | `venom.ws_server` — minimal RFC 6455 (handshake, masked client frames, ping/pong, 1 MiB cap) carrying the SAME JSON-RPC surface as the stdio server. Zero dependencies. | TLS, auth, or a production web server; binds 127.0.0.1 by default. |
| 93/94 | **Backend probe** | `venom.backends.backend_report()` — measured import availability of onnxruntime / llama_cpp / vllm, with `wired: false` stated plainly for every non-transformers backend. | A backend — availability is probed, attachment is NOT built. |
| 99 | **Docker image** | `Dockerfile` (base + `full` torch target) — stdio MCP server default, no weights bundled. | Built/pushed by CI — image publishing is the owner's call. |

Deliberately NOT faked: MoE hooks (#91), VLM support (#92) and distributed
VENOM (#95) need real infrastructure and real drift gates — they stay
unimplemented rather than stubbed.

Tested in `tests/test_v0130.py` (18 tests). Full suite: **409 passed +
1 skipped**.

## Phase H (v0.14.0) — the plan's final pass

The last features the 100-feature plan owed. Same contract.

| # | Feature | What it actually is | What it does NOT prove |
|---|---|---|---|
| 60 | **Quantization-aware reports** | `venom.surgeon.quantize.quantize_report` — per-tensor symmetric int8 SIMULATION: scale, max abs error, relative error, byte cost, reduction ×4.0 for int8. | An int8 runtime — nothing is quantized in place; the numbers describe a hypothetical dtype. |
| 58 | **Vocabulary pruning** | `venom.surgeon.vocab` — a usage census over a calibration text (`vocab_usage_report`), plus `zero_unused_rows(..., execute=True)`: unused embedding rows set to EXACTLY zero. Shapes are KEPT so token ids never shift — row REMOVAL would renumber the tokenizer. | A size reduction (shapes unchanged — contributions removed, not parameters), and not a proof the tokens are useless in another domain. `execute=False` is the default. |
| 59 | **Block-merge plan** | `venom.surgeon.merge.block_merge_plan` — adjacent-block flattened-weight cosine, ranked; twin towers (cos > 0.99) surface as candidates. | A merge — averaging two blocks still changes every downstream activation; nothing is merged. Weight cosine is parametric, not behavioural, evidence. |
| 63 | **Post-prune LoRA hook** | `venom.surgeon.lora_hook.prune_recovery_hook` — a deliberate THIN pipeline over the existing drift-gated `consolidate`: one training loop, one gate, one implementation to audit. | Recovery — a gate pass means held-out logits barely moved, not that the prune was repaired. |
| 91 | **MoE expert hooks** | `venom.sensors.moe` — detects same-shape ModuleList expert banks, attaches READ-ONLY forward counters, reports per-expert counts and a load-balance figure. | Routing control — the gate is never touched; an unrecognised layout reports `found: False` honestly. |
| 92 | **VLM support** | `venom.sensors.multimodal.vlm_map` — locates text backbone / vision tower / projector by walking the module tree, and marks the backbone ATTACHABLE only when block discovery succeeds, so the standard VENOM attach works unchanged. | Image understanding — the vision tower is located and left alone. |

Still honestly UNIMPLEMENTED (need real infrastructure + real drift gates,
not stubs): ONNX and GGUF execution backends (#93/#94 — probed, not
attached) and distributed VENOM (#95).

Tested in `tests/test_v0140.py` (7 tests). Full suite: **416 passed +
1 skipped**.

## The plan's exit gates — measured

Run them yourself:

```bash
python experiments/e8_all_gates.py --gates recall,abstain,latency --limit 400
python experiments/e8_all_gates.py --gates facts --model gpt2 --limit 400
python experiments/e8_all_gates.py --gates multimodel --limit 120
```

| Gate | Target | Measured | |
|---|---|---|---|
| Content-agnostic control | the scientific claim | **GENERIC** — an input-level perturbation moved the self-read signal **5× (GPT-2) to 48× (Qwen)** more than an activation-level one. The self-report tracks the input, not the computation. **Anomaly detector, not introspection.** (E5) | ✅ |
| Tool-call recall | ≥ 60% | exact **619/620 (99.8%)**, fuzzy **538/620 = 86.8%** (620 facts) — the fuzzy jump from 57.9% is the v0.11.0 semantic trigger fallback: when no n-gram of the question matches a stored key, the reflex fires once on the best semantic key match (score ≥ 0.55) and the injector recalls it | ✅ |
| Tool-call precision | ≥ 50% | **95.7%** of hit-recalls returned the RIGHT fact for the question (620 facts; every individual hit-recall counts, including the extra keys the n-gram scan pulls in) | ✅ |
| Abstain under corruption | ≥ 95% | **620/620 = 100%** abstained, every one `digest_mismatch`; a **hand-edited file** also abstained **100%** | ✅ |
| Reflex latency overhead | ≤ 15% | real 16-token generation, ABBA-interleaved, medians: base 1359.3 ms → attached 1369.2 ms → hook **+0.72%**, one tool call **+1.77%**, reflex evaluation **0.002%** → **layer overhead +0.73%** | ✅ |
| 400 facts, fix rate > harm rate | the P0 gate | GPT-2, 400 facts, **committed artifact** (`e8_gates.json`): fix **0.3125** (95 fixed) > harm **0.2812** (27 harmed) → **PASS**, baseline 0.240 → venom 0.430, neutral control clean (0 injections). The run at the old 12-token budget measured fix 0.263 / harm 0.446 → FAIL; a 12-token budget cuts base models off mid-answer after an injected prefix, and an unfinished answer is counted as harm. Both budgets are kept in the artifact; the gate is judged on the fair 32-token budget | ✅ |
| Fix rate ≥ 40% | ≥ 40% | **0.3125** on the 400-fact GPT-2 run — **FAIL**, honestly reported. The fix rate is largely the host COPYING the injected context, and the 32-token budget is the fair one; pushing this number higher would mean changing the benchmark, not the layer | ❌ |
| Multi-model | 5+ models | 6 models run, **4/6 pass** the P0 gate (120-fact subset, 32-token budget): SmolLM2-135M, pythia-70m, opt-125m and Qwen2.5-0.5B pass; gpt2 (passes the full 400-fact run, not this subset) and gpt-neo-125M fail here. Per-model numbers in `e8_gates.json` | ⚠️ 4/6 |

**A measurement note worth keeping.** The latency gate first reported
**28.65%** and failed. The measurement was wrong, not the layer: the hooked
arm ran a tool call as well, and a tool call runs *its own forward pass*, so
the tool's price and the layer's overhead were being added together. Split
apart, the layer's own cost is **+0.73%**. An earlier version of the same
measurement reported **−98%** — the hooked arm never generated at all, so it
was "faster than no layer", which is how you spot a measurement that is not
measuring anything.

## The write-up

[`PAPER.md`](PAPER.md) is the honest research write-up: what is measured, what
is *not* claimed, the prior art that constrains the project, the results that
land directly on our mechanisms, and the experiments we still owe — including
the one we predict will go against us.

[`ARCHIVE.md`](ARCHIVE.md) indexes all 131 sibling repositories (22 consumed
by VENOM, 109 archived). [`RESEARCH.md`](RESEARCH.md) is the full literature
scan. [`LIMITATIONS.md`](LIMITATIONS.md) is the long-form honesty file.

## Packaging

```bash
pip install venomlayer          # or: pip install -e ".[torch]"
venom --help
```

`pyproject.toml` ships a `venom` console script, an optional `torch` extra
and an optional `integrations` extra (the 23 sibling repos).

## License

MIT — see [`LICENSE`](LICENSE).
