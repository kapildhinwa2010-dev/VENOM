"""Tests for the v0.13.0 Phase-G P3 features.

  memory    near-duplicate compaction (#6), one-way replication (#19)
  surgeon   prune schedules (#62), weight diff export/import (#67),
            impact heatmap (#74), report comparison (#65), HTML export (#75)
  sensors   gradient-free probes: activation magnitude (#42), position
            embedding health (#44), layer ablation sensitivity (#48),
            embedding drift (#50), fatigue (#54), memory boundary (#53)
  tools     venom.chain workflow runner (#89)
  transport minimal WebSocket JSON-RPC server (#85)
  infra     backend availability probe (#93/#94)
"""
import json
import socket
import threading
import time

import pytest

from venom.memory.store import MemoryStore
from venom.tools.handlers import ToolHandlers
from venom.tools.schema import ALL_TOOLS


# ------------------------------------------------------------------ memory
def test_compact_merges_near_duplicates_but_keeps_different_facts():
    s = MemoryStore()
    s.remember("tower height", "the eiffel tower is 330 metres tall")
    s.remember("tower hieght", "the eiffel tower is 330 metres tall")
    s.remember("tower age", "the eiffel tower is 135 years old")
    out = s.compact(threshold=0.7)
    assert out["ok"] is True
    assert out["n_merged"] == 1
    assert out["merged"][0]["removed"] == "tower hieght"
    assert out["merged"][0]["kept"] == "tower height"
    assert s.has("tower height") and s.has("tower age")
    assert not s.has("tower hieght")


def test_compact_threshold_and_persistence():
    s = MemoryStore()
    assert s.compact(threshold=0.1)["ok"] is False
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "mem.json")
        s2 = MemoryStore(persist_path=path)
        s2.remember("capital of france", "Paris")
        s2.remember("capital of francee", "Paris")
        out = s2.compact()
        assert out["n_merged"] == 1
        s3 = MemoryStore(persist_path=path)
        assert not s3.has("capital of francee")
        assert s3.has("capital of france")


def test_replication_pull_snapshot_and_quarantine():
    a = MemoryStore(session_id="primary")
    a.remember("capital of japan", "Tokyo")
    a.remember("sky", "blue")
    a.negate("sky", "green")
    b = MemoryStore(session_id="replica")
    out = b.pull_from(a)
    assert out["ok"] is True and out["replication"] is True
    assert b.recall("capital of japan").status == "hit"
    assert b.recall("sky").negatives[0]["wrong_value"] == "green"

    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "replica.json")
        assert a.snapshot_replica(path)["ok"] is True
        c = MemoryStore.from_replica(path)
        assert c.recall("sky").status == "hit"
        assert c.recall("capital of japan").value == "Tokyo"
        blob = json.load(open(path, encoding="utf-8"))
        blob["memory"][0]["value"] = "tampered"
        json.dump(blob, open(path, "w", encoding="utf-8"))
        d2 = MemoryStore.from_replica(path)
        assert d2.quarantined is True
        assert d2.recall("sky").status != "hit"


# ----------------------------------------------------------------- surgeon
def test_prune_schedule_monotone_warmup_and_progress():
    from venom.surgeon.schedule import plan, check_progress
    out = plan(0.5, steps=4)
    assert out["ok"] and out["monotone"] and out["ends_at_target"]
    fracs = [s["fraction"] for s in out["schedule"]]
    assert fracs == [0.125, 0.25, 0.375, 0.5]
    w = plan(0.5, steps=4, warmup=1)
    assert [s["fraction"] for s in w["schedule"]][0] == 0.0
    assert w["schedule"][-1]["fraction"] == 0.5
    assert plan(1.5)["ok"] is False
    assert plan(0.4, warmup=2, steps=2)["ok"] is False
    p = check_progress(out, 0.3)
    assert p["state"] == "behind_plan"
    assert check_progress(out, 0.6)["state"] == "ahead_of_plan"
    assert check_progress(out, 0.5)["state"] == "on_plan"


def test_weight_diff_digests_export_import_roundtrip():
    pytest.importorskip("torch")
    import torch
    from venom.surgeon.weight_diff import (state_digests, weight_diff,
                                           export_weights, import_weights)

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Parameter(torch.ones(4))
            self.b = torch.nn.Parameter(torch.zeros(3))

    m1, m2 = Tiny(), Tiny()
    d1 = state_digests(m1)
    d2 = state_digests(m2)
    assert d1["ok"] and d1["total"] == d2["total"]
    with torch.no_grad():
        m1.a += 1.0
    diff = weight_diff(d2, state_digests(m1))
    assert diff["ok"] and diff["changed"] == ["a"] and diff["n_changed"] == 1

    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "delta.pt")
        ex = export_weights(m1, ["a", "b"], path)
        assert ex["ok"] and ex["n"] == 2
        fresh = Tiny()
        imp = import_weights(fresh, path)
        assert imp["ok"] and imp["restored"] == ["a", "b"]
        after = state_digests(fresh)
        assert after["digests"] == state_digests(m1)["digests"]
        dry = import_weights(Tiny(), path, dry_run=True)
        assert dry["ok"] and dry["restored"] == []

        class Smaller(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.a = torch.nn.Parameter(torch.ones(2))

        bad = import_weights(Smaller(), path)
        assert bad["ok"] is False and bad["error"] == "validation_failed"


def test_impact_heatmap_compare_and_html():
    from venom.surgeon.report import (impact_heatmap_text, compare_reports,
                                      render_html)
    hm = impact_heatmap_text({"block_0": 0.2, "block_1": 1.0, "block_2": -0.5},
                             width=10)
    assert hm["ok"] and hm["rows"][0]["name"] == "block_1"
    neg = [r for r in hm["rows"] if r["name"] == "block_2"][0]
    assert neg["bar"].startswith("-")
    assert impact_heatmap_text({})["ok"] is False

    a = {"dead": 5, "dead_pct": 12.5, "warning": "x"}
    b = {"dead": 3, "dead_pct": 7.5, "warning": "x"}
    cmp = compare_reports(a, b)
    assert cmp["ok"] and cmp["fields_compared"] == 3
    dmap = {r["field"]: r for r in cmp["rows"]}
    assert dmap["dead"]["delta"] == -2
    assert compare_reports(["x"], b)["ok"] is False

    html = render_html({"n": 3, "note": "<script>"}, title="T <est>")
    assert html["ok"] and "<script>" not in html["html"]
    assert "T &lt;est&gt;" in html["html"] and "<td>3</td>" in html["html"]


# -------------------------------------------------------- sensors (probes)
def test_activation_magnitude_report():
    from venom.sensors.probes import activation_magnitude_report
    torch = pytest.importorskip("torch")
    out = activation_magnitude_report(
        {"block_0": torch.randn(1, 3, 8), "block_1": torch.randn(1, 3, 8)})
    assert out["ok"] is True
    assert len(out["per_layer"]) == 2
    assert out["per_layer"][0]["layer"] == "block_0"
    assert out["summary"]["n"] == 2
    assert "ok" not in activation_magnitude_report({})


def test_position_embedding_health():
    pytest.importorskip("torch")
    import torch.nn as nn
    from venom.sensors.probes import position_embedding_health

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.wpe = nn.Embedding(10, 8)

    out = position_embedding_health(Tiny())
    assert out["ok"] is True and out["rows"] == 10
    assert len(out["sim_to_pos0"]) == out["span_measured"] - 1
    assert position_embedding_health(None)["ok"] is False


def test_layer_sensitivity_ablation_changes_logits():
    pytest.importorskip("torch")
    import torch
    import torch.nn as nn
    from venom.sensors.probes import layer_sensitivity

    class Blk(nn.Module):
        def __init__(self, w):
            super().__init__()
            self.w = w

        def forward(self, hidden_states, *a, **k):
            return hidden_states + self.w

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = nn.Module()
            self.transformer.h = nn.ModuleList(
                [Blk(torch.tensor([5.0, 3.0, 0.0, 0.0])), Blk(torch.zeros(4))])
            self.head = nn.Linear(4, 3, bias=False)
            with torch.no_grad():
                self.head.weight.copy_(torch.tensor(
                    [[0.0, 1.0, 0.0, 0.0],
                     [1.0, 0.0, 0.0, 0.0],
                     [0.0, 0.0, 1.0, 0.0]]))

        def forward(self, input_ids=None, **k):
            h = torch.zeros(input_ids.shape[0], input_ids.shape[1], 4)
            for blk in self.transformer.h:
                h = blk(h)
            return type("Out", (), {"logits": self.head(h)})()

    class Tok:
        eos_token_id = 0

        def __call__(self, text, return_tensors=None):
            t = torch.ones(1, 2).long()

            class Ids(dict):
                def to(self, dev):
                    return self

            return Ids(input_ids=t)

        def decode(self, ids):
            return "tok"

    out = layer_sensitivity(Tiny(), Tok(), "x")
    assert out["ok"] is True and out["ablated"] == 2
    assert out["rows"][0]["top1_changed"] is True
    assert out["rows"][1]["kl_to_base"] == 0.0


def test_embedding_drift_fingerprint_and_compare():
    pytest.importorskip("torch")
    import torch.nn as nn
    from venom.sensors.probes import (embedding_drift_fingerprint,
                                      embedding_drift)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(20, 8)

        def get_input_embeddings(self):
            return self.emb

    fp1 = embedding_drift_fingerprint(Tiny())
    fp2 = embedding_drift_fingerprint(Tiny())
    assert fp1["ok"] and fp1["rows_sampled"] == 20
    assert embedding_drift(fp1, fp2)["identical"] is False
    assert embedding_drift(fp1, fp1)["identical"] is True
    assert embedding_drift(fp1, fp1)["fingerprint_delta"] == 0.0
    assert embedding_drift({"ok": False}, fp1)["ok"] is False


def test_fatigue_report_deterministic_note():
    pytest.importorskip("torch")
    import torch
    from venom.sensors.probes import fatigue_report

    class Tok:
        eos_token_id = 0

        def __call__(self, prompt, return_tensors=None):
            return {"input_ids": torch.ones(1, 2).long()}

        def decode(self, seq):
            return "x"

    class M:
        def generate(self, **k):
            return torch.ones(1, 4).long()

    out = fatigue_report(M(), Tok(), "p", repeats=3)
    assert out["ok"] is True and out["distinct_continuations"] == 1
    assert out["instability"] == 0.0
    assert "deterministic" in out["deterministic_note"]
    assert fatigue_report(M(), Tok(), "p", repeats=1)["ok"] is False


def test_boundary_report_coverage():
    from venom.sensors.probes import boundary_report
    s = MemoryStore()
    s.remember("capital of france", "Paris")
    s.remember("sky colour", "blue")
    out = boundary_report(s, ["capital of france",
                              "what is quantum chromodynamics"])
    assert out["ok"] is True and out["questions"] == 2
    assert out["covered"] == 1 and out["uncovered"] == 1
    assert out["boundary"][0]["state"] == "uncovered"
    assert boundary_report(s, [])["ok"] is False
    assert boundary_report(None, ["q"])["ok"] is False


# --------------------------------------------------------------- venom.chain
def test_chain_substitution_and_happy_path():
    h = ToolHandlers(MemoryStore())
    out = h.call("venom.chain", {"steps": [
        {"call": "venom.time_now", "as": "t"},
        {"call": "venom.remember", "args": {"key": "checkpoint",
                                            "value": "noted at {t}"}},
        {"call": "venom.search", "args": {"query": "checkpoint"}},
    ]})
    assert out["ok"] is True and out["steps_run"] == 3
    val = out["trace"][1]["args"]["value"]
    assert val.startswith("noted at ") and val != "noted at {t}"
    assert out["trace"][2]["result"]["results"][0]["key"] == "checkpoint"


def test_chain_stops_on_failure_and_enforces_rules():
    from venom.reflex.budget import Budget
    h = ToolHandlers(MemoryStore(), budget=Budget(max_calls=32))
    out = h.call("venom.chain", {"steps": [
        {"call": "venom.recall", "args": {"query": "zzz nothing zzz"}},
        {"call": "venom.remember", "args": {"key": "k", "value": "v"}},
    ]})
    assert out["ok"] is False and out["error"] == "chain_stopped"
    assert out["stopped_at"] == 0
    assert not h.store.has("k")

    cont = h.call("venom.chain", {"steps": [
        {"call": "venom.recall", "args": {"query": "zzz nothing zzz"},
         "continue": True},
        {"call": "venom.remember", "args": {"key": "k", "value": "v"}},
    ]})
    assert cont["ok"] is True and h.store.has("k")

    nest = h.call("venom.chain", {"steps": [{"call": "venom.chain",
                                             "args": {"steps": []}}]})
    assert nest["ok"] is False and nest["error"] == "no_nesting"
    dup = h.call("venom.chain", {"steps": [
        {"call": "venom.time_now", "as": "x"},
        {"call": "venom.time_now", "as": "x"},
    ]})
    assert dup["ok"] is False and dup["error"] == "duplicate_step_name"
    many = h.call("venom.chain", {"steps": [
        {"call": "venom.time_now"} for _ in range(17)]})
    assert many["ok"] is False and many["error"] == "too_many_steps"
    assert h.call("venom.chain", {"steps": []})["ok"] is False

    ro = ToolHandlers(MemoryStore(), allow_write=False)
    out = ro.call("venom.chain", {"steps": [
        {"call": "venom.remember", "args": {"key": "k", "value": "v"}}]})
    assert out["ok"] is False and out["trace"][0]["result"]["error"] == "read_only"


def test_chain_is_a_builtin_and_plugins_cannot_shadow_it():
    assert "venom.chain" in [t["name"] for t in ALL_TOOLS]
    from venom.tools.plugins import PluginRegistry
    r = PluginRegistry()
    out = r.register_tool("venom.chain", "shadow", fn=lambda a: {})
    assert out["ok"] is False and out["error"] == "shadows_builtin"


# ---------------------------------------------------------- WebSocket server
def test_frame_roundtrip_and_masking_rule():
    from venom.ws_server import (encode_frame, decode_frame,
                                 encode_client_frame)
    op, payload, rest = decode_frame(encode_client_frame(b"hello"))
    assert op == 1 and payload == b"hello" and rest == b""
    big = b"x" * 70000
    op, payload, rest = decode_frame(encode_client_frame(big))
    assert op == 1 and payload == big
    with pytest.raises(ValueError):
        decode_frame(bytes([0x81, 0x02]) + b"hi")
    with pytest.raises(ValueError):
        decode_frame(encode_frame(b"server-frames-are-unmasked"))
    op, payload, _ = decode_frame(encode_frame(b"p", 0x9), require_mask=False)
    assert op == 0x9 and payload == b"p"


def test_ws_server_end_to_end_jsonrpc():
    from venom.ws_server import (serve_forever, accept_key,
                                 encode_client_frame)
    handlers = ToolHandlers(MemoryStore())
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    port = srv.getsockname()[1]
    srv.listen(4)
    t = threading.Thread(target=serve_forever,
                         args=(handlers, "127.0.0.1", port, srv), daemon=True)
    t.start()
    time.sleep(0.2)

    cli = socket.create_connection(("127.0.0.1", port), timeout=5)
    key = "dGhlIHNhbXBsZSBub25jZQ=="
    cli.sendall((
        "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
    ).encode())
    resp = b""
    while b"\r\n\r\n" not in resp:
        resp += cli.recv(4096)
    assert b"101" in resp.split(b"\r\n")[0]
    assert b"Sec-WebSocket-Accept: " + accept_key(key).encode() in resp

    req = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                      "params": {"name": "venom.time_now", "arguments": {}}})
    cli.sendall(encode_client_frame(req.encode()))

    def recv_exact(n):
        buf = b""
        while len(buf) < n:
            chunk = cli.recv(n - len(buf))
            if not chunk:
                break
            buf += chunk
        return buf

    head = recv_exact(2)
    ln = head[1] & 0x7F
    if ln == 126:
        ln = int.from_bytes(recv_exact(2), "big")
    elif ln == 127:
        ln = int.from_bytes(recv_exact(8), "big")
    body = recv_exact(ln)
    out = json.loads(body)
    assert out["id"] == 1
    content = json.loads(out["result"]["content"][0]["text"])
    assert content["ok"] is True and "utc" in content

    cli.sendall(encode_client_frame(b"ping-me", opcode=0x9))
    head = recv_exact(2)
    assert (head[0] & 0x0F) == 0xA
    assert recv_exact(head[1] & 0x7F) == b"ping-me"

    cli.close()
    srv.close()


# ------------------------------------------------------------------ backends
def test_backend_report_honest_wiring_flags():
    from venom.backends import backend_report, TARGETS
    out = backend_report()
    assert out["ok"] is True
    assert [b["module"] for b in out["backends"]] == [t[0] for t in TARGETS]
    wired = {t[0]: t[2] for t in TARGETS}
    for row in out["backends"]:
        assert isinstance(row["installed"], bool)
        assert row["wired"] == wired[row["module"]]
    assert any(b["wired"] is False for b in out["backends"])
