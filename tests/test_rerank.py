"""gc-rerank: the model only reorders candidates; the retrieval gate keeps the original scores; no torch or weights needed."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

os.environ["GROQ_API_KEY"] = ""
os.environ["FORCE_EXTRACTIVE"] = "true"
os.environ["RATE_LIMIT_PER_MINUTE"] = "1000000"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, pipeline, retrieval  # noqa: E402
from app.models import base, rerank  # noqa: E402


class FakeModel:
    def __init__(self):
        self.name, self.path, self.kind = "rerank", Path("."), "fake"
        self.manifest = {"pool": 6, "max_len": 64}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in config.MODEL_NAMES:
        monkeypatch.delenv(f"GC_MODEL_{n.upper()}", raising=False)
        monkeypatch.delenv(f"GC_MODEL_{n.upper()}_PATH", raising=False)
    monkeypatch.delenv("GC_RERANK_POOL", raising=False)
    base.reset()
    rerank._cached.cache_clear()
    yield
    base.reset()
    rerank._cached.cache_clear()


@pytest.fixture(scope="module", autouse=True)
def _index_ready():
    try:
        retrieval.load_index()
    except FileNotFoundError:
        retrieval.build_index()
        retrieval.load_index()


def cands(cosines):
    return [({"id": f"R{i}", "text": f"text {i}"}, c) for i, c in enumerate(cosines)]


def use(monkeypatch, mode, scorer):
    monkeypatch.setenv("GC_MODEL_RERANK", mode)
    monkeypatch.setitem(base._loaded, "rerank", FakeModel())
    monkeypatch.setattr(rerank, "score_pairs", lambda q, texts: scorer(len(texts)))
    rerank._cached.cache_clear()


pools = st.lists(st.floats(0, 1, allow_nan=False), min_size=2, max_size=20)


@given(pools, st.integers(1, 8), st.randoms(use_true_random=False))
def test_reorder_keeps_records_and_cosines(cosines, k, rnd):
    pool = cands(cosines)
    scores = [rnd.random() for _ in pool]
    out = rerank.reorder(pool, scores, k)
    assert len(out) == min(k, len(pool))
    assert all(item in pool for item in out)
    assert len({r["id"] for r, _ in out}) == len(out)
    assert rerank.invariants_hold(pool[:k], pool, out, k)


@given(pools, st.integers(1, 6), st.randoms(use_true_random=False), st.sampled_from(["enforce", "shadow"]))
@settings(max_examples=60, deadline=None)
def test_gate_score_is_the_original_best_cosine(cosines, k, rnd, mode):
    os.environ["GC_MODEL_RERANK"] = mode
    base._loaded["rerank"] = FakeModel()
    scores = [rnd.random() for _ in cosines]
    orig = rerank.score_pairs
    rerank.score_pairs = lambda q, texts: scores[:len(texts)]
    rerank._cached.cache_clear()
    try:
        pool = cands(cosines)
        original = pool[:k]
        out = rerank.apply("q", original, lambda n: pool[:n], k)
    finally:
        rerank.score_pairs = orig
        os.environ.pop("GC_MODEL_RERANK")
    if mode == "shadow":
        assert out is original
    elif isinstance(out, rerank.RankedResults):
        assert out.gate_score == max(c for _, c in original)
        assert all(rec["id"] in {r["id"] for r, _ in pool} for rec, _ in out)


def test_off_returns_the_same_object(monkeypatch):
    original = cands([0.9, 0.5, 0.4])
    assert rerank.apply("q", original, lambda n: pytest.fail("pool fetched while off"), 3) is original


def test_unavailable_model_means_off(monkeypatch, tmp_path):
    monkeypatch.setenv("GC_MODEL_RERANK", "enforce")
    monkeypatch.setenv("GC_MODEL_RERANK_PATH", str(tmp_path / "none"))
    original = cands([0.9, 0.5])
    assert rerank.apply("q", original, lambda n: original, 2) is original
    assert base.active("rerank") == ("off", None)


def test_shadow_changes_nothing_but_records(monkeypatch):
    use(monkeypatch, "shadow", lambda n: [float(i) for i in range(n)])
    original = cands([0.9, 0.8, 0.7])
    assert rerank.apply("q", original, lambda n: original, 3) is original
    assert base.shadow_records() and base.shadow_records()[-1]["model"] == "rerank"


def test_enforce_reorders_and_keeps_gate(monkeypatch):
    use(monkeypatch, "enforce", lambda n: [float(i) for i in range(n)])
    pool = cands([0.9, 0.8, 0.7, 0.2, 0.1])
    out = rerank.apply("q", pool[:2], lambda n: pool[:n], 2)
    assert [r["id"] for r, _ in out] == ["R4", "R3"]
    assert out.gate_score == 0.9
    assert dict((r["id"], s) for r, s in out) == {"R4": 0.1, "R3": 0.2}


def test_failing_scorer_falls_back(monkeypatch):
    def boom(n):
        raise RuntimeError

    use(monkeypatch, "enforce", boom)
    original = cands([0.9, 0.5])
    assert rerank.apply("q", original, lambda n: original, 2) is original


def test_bad_scorer_output_falls_back(monkeypatch):
    use(monkeypatch, "enforce", lambda n: [1.0])
    original = cands([0.9, 0.5, 0.3])
    assert rerank.apply("q", original, lambda n: original, 3) is original


QUERIES = ["What is the usual dose?", "Tell me about quantum chromodynamics", "Zalortin side effects",
           "side effects of the medicine", "What is the capital of France?", "how is it stored",
           "interactions with warfarin", "Remdodaprex dose in kidney disease"]


def test_gate_refusals_never_change_with_random_reranking(monkeypatch):
    base_out = {q: pipeline.run(q, review=False, client_id="t", check_only=True) for q in QUERIES}
    rng = random.Random(7)
    use(monkeypatch, "enforce", lambda n: [rng.random() for _ in range(n)])
    for q in QUERIES:
        got = pipeline.run(q, review=False, client_id="t", check_only=True)
        was_gate = base_out[q].reason_code == "no_relevant_source"
        assert (got.reason_code == "no_relevant_source") == was_gate, q
        if was_gate:
            assert got.decision == "refuse"


def test_search_scores_are_cosines_and_gate_is_original(monkeypatch):
    q = "What are the side effects of the medicine?"
    original = retrieval.search(q, 4)
    rng = random.Random(3)
    use(monkeypatch, "enforce", lambda n: [rng.random() for _ in range(n)])
    out = retrieval.search(q, 4)
    assert isinstance(out, rerank.RankedResults)
    assert out.gate_score == max(s for _, s in original)
    full = {r["id"]: s for r, s in retrieval._search_expanded(q, 12)}
    assert all(full[r["id"]] == s for r, s in out)


def test_import_needs_no_torch():
    code = "import sys; import app.models.rerank, app.retrieval; assert 'torch' not in sys.modules"
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_manifest_refuses_non_tier_a(tmp_path):
    m = {"training_data": [{"name": "msmarco", "licence": "non-commercial", "tier": "C"}], "licence": "mit", "sha256": "0"}
    w = tmp_path / "model.onnx"
    w.write_bytes(b"x")
    with pytest.raises(base.ModelLicenceError):
        base.check_manifest(m, w)


def test_shipped_manifest_is_tier_a_only():
    p = ROOT / "models" / "gc-rerank" / "manifest.json"
    if not p.exists():
        pytest.skip("no weights in this checkout")
    import json

    m = json.loads(p.read_text())
    assert m["training_data"] and all(d["tier"] == "A" for d in m["training_data"])
