"""Tests for the v0.6.2 additions: the RULE-FORAGER and LLM-EQUATION
adapters, the loader's flat-import path fix, and the batch CLI command.

The integration tests follow the same two rules as tests/test_integrations.py:
the layer never raises, and every function returns a dict with an "ok" key.
The sibling repos are NOT installed in the test environment, so the
source-load path (VENOM_SIBLINGS_DIR) is what makes the happy paths run -
which is exactly what the loader fix exists for.
"""
import importlib
import os

import pytest

SIBLING_FIXTURES = os.path.join(os.path.dirname(__file__), "siblings_fixture")


@pytest.fixture()
def siblings_dir(tmp_path, monkeypatch):
    """A fake sibling checkout with the two flat siblings in it."""
    root = tmp_path / "siblings"
    root.mkdir()
    (root / "RULE-FORAGER").mkdir()
    (root / "RULE-FORAGER" / "rule_forager.py").write_text(
        "def demo_kb():\n"
        "    return [('a', 'capital_of', 'x'), ('x', 'country_of', 'a')]\n"
        "def forage(atoms, min_support=3):\n"
        "    return {'n_atoms': len(atoms), 'inverse_rules': [],\n"
        "            'shared_filler_rules': []}\n"
    )
    (root / "LLM-EQUATION").mkdir()
    (root / "LLM-EQUATION" / "known_laws.py").write_text(
        "def print_law_cards():\n    return 'cards'\n"
    )
    (root / "LLM-EQUATION" / "llm_equation.py").write_text(
        "from known_laws import print_law_cards\n"
        "def equation_card(name, x, y, holdout=0.8):\n"
        "    return {'curve': name, 'n_points': len(x),\n"
        "            'verdict': 'equation', 'best': {'family': 'linear',\n"
        "            'equation': 'y = 1.0 x', 'r2': 1.0, 'r2_holdout': 1.0}}\n"
    )
    import sys
    from venom.integrations import _loader
    monkeypatch.setattr(_loader, "SIBLINGS_DIR", str(root))
    # a previous test (or an earlier source load of a real checkout) can have
    # left the sibling modules in sys.modules - importlib would then hand back
    # the stale module instead of the fixture
    for stale in ("rule_forager", "llm_equation", "known_laws"):
        sys.modules.pop(stale, None)
    _loader._CACHE.clear()
    yield root
    _loader._CACHE.clear()


# ------------------------------------------------------- loader flat-import

def test_flat_source_load_resolves_sibling_internal_import(siblings_dir):
    """llm_equation.py imports known_laws, which lives next to it in the
    checkout. Before the loader fix the module-level import failed and the
    whole sibling was reported missing."""
    from venom.integrations import _loader
    module = _loader.load("llm_equation")
    assert module is not None
    assert module.equation_card("x", [1, 2], [1, 2])


def test_flat_source_load_cleans_sys_path(siblings_dir):
    from venom.integrations import _loader
    _loader.load("llm_equation")
    assert siblings_dir not in __import__("sys").path


# --------------------------------------------------------------- forager

def test_forager_run_on_demo_kb(siblings_dir):
    from venom.integrations import forager
    out = forager.forager_run()
    assert out["ok"] is True
    assert out["source"] == "RULE-FORAGER"
    assert out["n_atoms"] > 0


def test_forager_run_on_supplied_atoms(siblings_dir):
    from venom.integrations import forager
    atoms = [("a", "capital_of", "x"), ("x", "country_of", "a")]
    out = forager.forager_run(atoms, min_support=1)
    assert out["ok"] is True
    assert out["n_atoms"] == 2


def test_forager_rejects_bad_atoms_without_raising():
    from venom.integrations import forager
    out = forager.forager_run([("a", "b")])
    assert out["ok"] is False
    assert "error" in out


def test_forager_from_keys(siblings_dir):
    from venom.integrations import forager
    out = forager.forager_from_keys([("capital of france", "Paris"),
                                     ("capital of italy", "Rome")])
    assert out["ok"] is True
    assert out["n_atoms"] == 2
    assert "fixed relation" in out["note"]


def test_forager_degrades_when_missing(monkeypatch):
    from venom.integrations import _loader, forager
    monkeypatch.setattr(_loader, "_load_installed", lambda sib: None)
    monkeypatch.setattr(_loader, "_load_source", lambda sib: None)
    _loader._CACHE.clear()
    out = forager.forager_run()
    assert out["ok"] is False
    assert out["error"]
    _loader._CACHE.clear()


# -------------------------------------------------------------- equation

def test_equation_run_demo_curve(siblings_dir):
    pytest.importorskip("numpy")
    from venom.integrations import equation
    out = equation.equation_run()
    assert out["ok"] is True
    assert out["source"] == "LLM-EQUATION"
    assert out["verdict"] in ("equation", "curve-fit-only", "no-fit")


def test_equation_run_supplied_curve(siblings_dir):
    pytest.importorskip("numpy")
    from venom.integrations import equation
    xs = list(range(1, 21))
    ys = [2.0 * v for v in xs]
    out = equation.equation_run(xs, ys, name="double")
    assert out["ok"] is True
    assert out["curve"] == "double"


def test_equation_run_rejects_mismatched_lengths(siblings_dir):
    pytest.importorskip("numpy")
    from venom.integrations import equation
    out = equation.equation_run([1, 2, 3], [1, 2])
    assert out["ok"] is False


# ------------------------------------------------------------- batch CLI

def test_batch_parser_and_batch_one_unit():
    pytest.importorskip("torch")  # venom.shell.cli pulls in core.runtime -> discovery
    from venom.shell import cli

    args = cli.build_parser().parse_args(
        ["batch", "--model", "m", "--queries-file", "q.txt"])
    assert args.func is cli.cmd_batch


def test_batch_one_never_raises_on_bad_lines():
    """One malformed line must come back as a failure record, not kill the
    batch."""
    pytest.importorskip("torch")  # venom.shell.cli pulls in core.runtime -> discovery
    from venom.shell import cli

    class Host:
        def call_tool(self, name, args=None):
            if name in ("venom.remember", "venom.forget", "venom.report"):
                return {"ok": True}
            if name == "venom.recall":
                return {"ok": False, "error": "corrupt"}
            raise RuntimeError("boom")

        def generate(self, prompt, **kwargs):
            return "gen:" + prompt

    host = Host()
    assert cli._batch_one(host, "remember: bad line without equals", 8)["ok"] is False
    rec = cli._batch_one(host, "remember: k=v", 8)
    assert rec == {"action": "remember", "ok": True, "key": "k"}
    assert cli._batch_one(host, "forget: k", 8)["action"] == "forget"
    assert cli._batch_one(host, "report:", 8)["action"] == "report"
    out = cli._batch_one(host, "a query", 8)
    assert out["action"] == "query" and out["ok"] is True
    assert out["recalled"] is False and out["generated"] == "gen:a query"


def test_batch_end_to_end_on_a_tiny_model(tmp_path, monkeypatch, capsys):
    torch = pytest.importorskip("torch")
    from transformers import GPT2Config, GPT2LMHeadModel

    from venom.shell import cli

    cfg = GPT2Config(n_layer=1, n_head=1, n_embd=16, vocab_size=64,
                     n_positions=32, n_inner=32)
    model = GPT2LMHeadModel(cfg).eval()

    class Tok:
        pad_token = "<pad>"
        eos_token = "<eos>"

        def __call__(self, text, return_tensors="pt"):
            ids = [(abs(hash(t)) % 30) + 1 for t in text.split()][:6] or [1]
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}

        def decode(self, ids, **kwargs):
            return "generated"

        @property
        def model_max_length(self):
            return 32

    monkeypatch.setattr(cli, "_load_model", lambda name, dtype="auto": (model, Tok()))
    queries = tmp_path / "q.txt"
    queries.write_text("remember: k=v\nreport:\nsome question\n", encoding="utf-8")
    out_file = tmp_path / "out.jsonl"

    rc = cli.main(["batch", "--model", "tiny", "--queries-file", str(queries),
                   "--jsonl", str(out_file), "--max-new-tokens", "8"])
    assert rc == 0
    lines = [ln for ln in out_file.read_text().splitlines() if ln.strip()]
    assert len(lines) == 3
    import json
    recs = [json.loads(ln) for ln in lines]
    assert [r["action"] for r in recs] == ["remember", "report", "query"]
    assert all(r["ok"] for r in recs)


def test_new_adapters_are_wired_into_the_registry():
    from venom.integrations import _loader
    for name in ("rule_forager", "llm_equation"):
        assert name in _loader.SIBLINGS
    for mod_name in ("forager", "equation"):
        module = importlib.import_module(f"venom.integrations.{mod_name}")
        runners = [n for n in dir(module)
                   if not n.startswith("_") and callable(getattr(module, n))
                   and n.endswith("_run")]
        assert runners, f"{mod_name} exposes no integration functions"
        for name in runners:
            out = getattr(module, name)()
            assert isinstance(out, dict) and "ok" in out
