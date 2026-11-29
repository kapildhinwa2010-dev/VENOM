"""Tests for the v0.10.0 Phase-D features.

  memory    encrypted vaults (#18), the migration tool (#20),
            cross-session peers (#12), delta export/import (#13)
  cli       shell autocomplete (#98)
  docs      mkdocs site (#100) - file presence checks
"""
import json
import os

import pytest

from venom.memory.store import MemoryStore


# ------------------------------------------------------------- vault (#18)
def test_vault_seal_open_round_trip():
    from venom.memory.vault import Vault
    v = Vault("correct horse")
    sealed = v.seal({"version": 3, "memory": [{"key": "k", "value": "v"}]})
    assert sealed["vault"] is True and sealed["magic"] == "VENOMVAULT1"
    out = Vault("correct horse").open(sealed)
    assert out["ok"] is True and out["blob"]["memory"][0]["value"] == "v"


def test_vault_rejects_wrong_passphrase_and_tampering():
    from venom.memory.vault import Vault
    sealed = Vault("correct horse").seal({"memory": [{"key": "k", "value": "v"}]})
    wrong = Vault("wrong horse").open(sealed)
    assert wrong["ok"] is False and wrong["reason"] == "bad_mac"
    sealed["ciphertext"] = sealed["ciphertext"][:-2] + ("00" if sealed["ciphertext"][-2:] != "00" else "11")
    tampered = Vault("correct horse").open(sealed)
    assert tampered["ok"] is False and tampered["reason"] == "bad_mac"
    assert Vault("x").open({"vault": False})["reason"] == "not_a_vault"
    with pytest.raises(ValueError):
        Vault("")
    with pytest.raises(ValueError):
        Vault("p", iterations=10)


def test_save_vault_and_from_vault_round_trip():
    import tempfile
    s = MemoryStore(session_id="s1")
    s.remember("eiffel", "330 metres", confidence=0.9, source="user")
    s.link("eiffel", "eiffel")
    s.negate("eiffel", "324 metres")
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "mem.vault")
        out = s.save_vault(path, "passphrase")
        assert out["ok"] is True
        with open(path) as fh:
            assert "330 metres" not in fh.read()  # not plaintext on disk
        r = MemoryStore.from_vault(path, "passphrase")
        rec = r.recall("eiffel")
        assert rec.status == "hit" and rec.value == "330 metres"
        assert rec.confidence == 0.9 and rec.source == "user"
        assert rec.negatives[0]["wrong_value"] == "324 metres"
        assert r.chain("eiffel")["hops"]
        bad = MemoryStore.from_vault(path, "wrong")
        assert bad.quarantined is True and not bad._data


# ------------------------------------------------------ migration tool (#20)
def test_migrate_blob_fills_documented_defaults():
    from venom.memory.migrate import CURRENT_VERSION, migrate_blob
    old = {"session_id": "s", "memory": [{"key": "k", "value": "v",
                                          "digest": "x"}]}
    out = migrate_blob(old)
    assert out["ok"] is True
    assert out["blob"]["version"] == CURRENT_VERSION
    entry = out["blob"]["memory"][0]
    assert entry["tier"] == "hot" and entry["confidence"] == 1.0
    assert entry["source"] == "host" and entry["seq"] == 0
    assert out["blob"]["chains"] == {} and out["blob"]["negations"] == {}
    assert "checksum" in out["blob"]


def test_migrate_refuses_downgrade_and_reports_versionless_blobs():
    from venom.memory.migrate import detect_version, migrate_blob
    assert detect_version({"memory": []}) == 1
    out = migrate_blob({"version": 3, "memory": []}, to_version=2)
    assert out["ok"] is False and out["reason"] == "blob_newer_than_target"
    out = migrate_blob({"version": 1, "memory": []}, to_version=99)
    assert out["ok"] is False and out["reason"] == "unknown_target_version"


def test_migrate_file_backs_up_and_result_loads(tmp_path):
    from venom.memory.migrate import migrate_file
    s = MemoryStore(session_id="s")
    s.remember("k", "v")
    path = str(tmp_path / "mem.json")
    s2 = MemoryStore(persist_path=path)
    s2.remember("k", "v")
    blob = json.load(open(path))
    del blob["version"]
    del blob["chains"]
    for e in blob["memory"]:
        e.pop("tier", None)
        e.pop("confidence", None)
    json.dump(blob, open(path, "w"))
    out = migrate_file(path)
    assert out["ok"] is True and os.path.exists(out["backup"])
    r = MemoryStore(persist_path=path)
    assert r.recall("k").status == "hit"
    upgraded = migrate_file(path)
    assert upgraded["from_version"] == 3 and upgraded["changes"] == ["checksum recomputed"]
    assert migrate_file(str(tmp_path / "nope.json"))["reason"] == "no_such_file"


# ------------------------------------------------ cross-session peers (#12)
def test_peers_explicit_cross_session_recall():
    a = MemoryStore(session_id="agent-a")
    b = MemoryStore(session_id="agent-b")
    a.remember("project", "venom")
    b.remember("deadline", "friday")
    assert a.recall_peer("nope", "deadline").reason == "unknown_peer"
    assert a.link_peer("b", a)["reason"] == "self_peer"
    linked = a.link_peer("b", b)
    assert linked["ok"] is True
    rec = a.recall_peer("b", "deadline")
    assert rec.status == "hit" and rec.value == "friday"
    assert rec.source == "peer:b"
    everything = a.recall_all("deadline")
    assert everything["hits"][0]["origin"] == "peer:b"
    assert a.recall("deadline").status == "abstain"  # nothing copied locally
    assert a.recall_all("project")["hits"][0]["origin"] == "session:agent-a"


# --------------------------------------------------------- delta sync (#13)
def test_delta_export_captures_updates_and_import_applies():
    src = MemoryStore()
    src.remember("k1", "v1")
    mark = src.cursor
    src.remember("k2", "v2")
    src.remember("k1", "v1-updated")
    delta = src.export_delta(mark)
    assert delta["ok"] is True and delta["cursor"] == src.cursor
    keys = {e["key"] for e in delta["changed"]}
    assert keys == {"k1", "k2"}
    assert "deletions are NOT" in delta["note"]

    dst = MemoryStore()
    out = dst.import_delta(delta["changed"])
    assert out["ok"] is True and out["delta"] is True
    assert dst.recall("k1").value == "v1-updated"
    assert dst._data[dst._k("k1")]["digest"] == \
        src._data[src._k("k1")]["digest"]  # digests travel with the delta
    assert src.export_delta("not-a-number")["error"] == "bad_since_seq"


def test_delta_cursor_survives_persistence(tmp_path):
    path = str(tmp_path / "mem.json")
    s = MemoryStore(persist_path=path)
    s.remember("k1", "v1")
    s.remember("k2", "v2")
    cursor = s.cursor
    s2 = MemoryStore(persist_path=path)
    assert s2.cursor >= cursor
    delta = s2.export_delta(cursor - 2)
    assert delta["n_changed"] == 2


# ---------------------------------------------------- cli autocomplete (#98)
def test_cli_autocomplete_scripts_per_shell(capsys):
    # venom.shell.cli pulls venom/shell/__init__ -> discovery -> torch
    pytest.importorskip("torch")
    from venom.shell.cli import main  # noqa: E402
    for shell in ("bash", "zsh", "fish"):
        assert main(["autocomplete", "--shell", shell]) == 0
        out = capsys.readouterr().out
        assert "venom" in out and len(out) > 100
    with pytest.raises(SystemExit):
        main(["autocomplete", "--shell", "tcsh"])


# -------------------------------------------------------------- docs (#100)
def test_docs_site_files_exist_and_are_wired():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    assert os.path.exists(os.path.join(root, "mkdocs.yml"))
    for page in ("index.md", "tools.md", "phases.md", "limitations.md"):
        p = os.path.join(root, "docs", page)
        assert os.path.exists(p), p
    nav = open(os.path.join(root, "mkdocs.yml")).read()
    for page in ("index.md", "tools.md", "phases.md", "limitations.md"):
        assert page in nav


# --------------------------------------- semantic trigger fallback (gate fix)
def test_semantic_trigger_fires_on_paraphrase():
    from venom.reflex.triggers import Reflex
    s = MemoryStore()
    s.remember("language of brazil", "portuguese")
    r = Reflex(s)
    ranked = r.triggers("what is the main language spoken in Brazil?")
    assert ranked and ranked[0].reason == "semantic_hit"
    assert ranked[0].key == "language of brazil"
    # the plain n-gram path still outranks it when it fires
    ranked2 = r.triggers("language of brazil")
    assert ranked2[0].reason == "memory_hit"


def test_semantic_trigger_threshold_blocks_weak_matches():
    from venom.reflex.triggers import Reflex
    s = MemoryStore()
    s.remember("birth year of gauss", "1777")
    r = Reflex(s, semantic_threshold=0.9)
    assert r.triggers("who was gauss") == []
    r2 = Reflex(s, semantic=False)
    assert r2.triggers("what is the birth year of the mathematician gauss") == []


def test_semantic_trigger_injects_value_through_the_injector():
    from venom.reflex.injector import Injector
    s = MemoryStore()
    s.remember("language of brazil", "portuguese")
    inj = Injector(s)
    out = inj.maybe_inject("what language do they speak in brazil")
    assert out["changed"] is True
    assert "portuguese" in out["injected"]
    assert out["recalls"][0]["key"] == "language of brazil"


def test_semantic_trigger_no_fire_on_empty_store_or_unrelated():
    from venom.reflex.triggers import Reflex
    s = MemoryStore()
    assert Reflex(s).triggers("anything at all") == []
    s.remember("capital of france", "paris")
    ranked = Reflex(s).triggers("how many bones are in the adult human body")
    assert not any(t.reason == "semantic_hit" for t in ranked)


def test_best_key_uses_cache_and_stays_live():
    from venom.memory.semantic import HashingEmbedder, SemanticMemory
    s = MemoryStore()
    s.remember("language of brazil", "portuguese")
    sem = SemanticMemory(s, embedder=HashingEmbedder())
    first = sem.best_key("main language spoken in brazil", threshold=0.4)
    assert first["found"] is True and first["key"] == "language of brazil"
    assert sem._key_cache
    s.delete("language of brazil")
    second = sem.best_key("main language spoken in brazil", threshold=0.4)
    assert second["found"] is False  # cache validated against the live keys
    assert sem.best_key("", threshold=0.4)["reason"] == "empty_query"
    assert sem.best_key("x", threshold=1.5)["reason"] == "bad_threshold"


def test_neutral_control_stays_silent_under_semantic_trigger():
    from venom.bench.facts import facts
    from venom.bench.real_bench import seed_neutral_memory
    from venom.reflex.injector import Injector
    fs = facts()[:120]
    s = MemoryStore(capacity=2048)
    seed_neutral_memory(s, fs)
    inj = Injector(s)
    fired = sum(1 for f in fs if inj.maybe_inject(f["q"])["changed"])
    assert fired == 0


def test_recall_tool_semantic_fallback_and_exact_precedence():
    from venom.tools.handlers import ToolHandlers
    s = MemoryStore()
    s.remember("language of brazil", "portuguese")
    h = ToolHandlers(s)

    exact = h.call("venom.recall", {"query": "language of brazil"})
    assert exact["ok"] is True and exact["reason"] == "exact"

    para = h.call("venom.recall", {"query": "the main language spoken in brazil"})
    assert para["ok"] is True
    assert para["reason"] == "semantic_fallback"
    assert para["matched_key"] == "language of brazil"
    assert para["value"] == "portuguese"

    miss = h.call("venom.recall", {"query": "how many bones in the human body"})
    assert miss["ok"] is False

    empty = h.call("venom.recall", {"query": "  "})
    assert empty["ok"] is False

    s.corrupt_for_test("language of brazil", "TAMPERED")
    other = h.call("venom.recall", {"query": "something else entirely"})
    assert other["ok"] is False


def test_batch_one_sets_recalled_on_hit():
    # venom.shell.cli transitively imports torch (cli -> attach -> discovery)
    pytest.importorskip("torch")
    from venom.shell.cli import _batch_one
    from venom.tools.handlers import ToolHandlers
    s = MemoryStore()
    s.remember("language of brazil", "portuguese")
    h = ToolHandlers(s)

    class Host:
        def call_tool(self, name, args):
            return h.call(name, args)

        def generate(self, text, **kw):
            return "GENERATED"

    rec = _batch_one(Host(), "the main language spoken in brazil", 8)
    assert rec["recalled"] is True
    assert rec["generated"] is None
    assert rec["recall"]["matched_key"] == "language of brazil"

    rec2 = _batch_one(Host(), "how many bones in the adult human body", 8)
    assert rec2["recalled"] is False
    assert rec2["generated"] == "GENERATED"
