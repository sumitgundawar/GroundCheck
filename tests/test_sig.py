"""gc-sig: the tagger can only make a proposal check stricter, and the app runs without torch or weights."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

os.environ["GROQ_API_KEY"] = ""
os.environ["FORCE_EXTRACTIVE"] = "true"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import config, proposal, retrieval  # noqa: E402
from app.models import base, sig  # noqa: E402

RANK = {"match": 0, "mismatch": 1, "unverifiable": 2}
QUESTIONS = ["Is 15 mg of Caloradine okay once daily?", "Is 15 mg a day okay for Caloradine?",
             "Can I take Caloradine 15 mg by mouth twice a day for 14 days?", "Is 80 mg a day okay for Caloradine?",
             "Is Caloradine 15 mg bid po x 14d fine?", "Take one tab of Caloradine every morning, is that right?",
             "Is 25 mL twice daily for 7 days right for Velvalondel?", "What is the dose of Caloradine?"]


class FakeModel:
    def __init__(self, tau=0.5):
        self.name, self.path, self.kind = "sig", Path("."), "fake"
        self.manifest = {"thresholds": {"span": tau}}


@pytest.fixture(scope="module", autouse=True)
def _index():
    try:
        retrieval.load_index()
    except FileNotFoundError:
        retrieval.build_index()
        retrieval.load_index()


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in config.MODEL_NAMES:
        monkeypatch.delenv(f"GC_MODEL_{n.upper()}", raising=False)
        monkeypatch.delenv(f"GC_MODEL_{n.upper()}_PATH", raising=False)
    monkeypatch.delenv("GC_SIG_TAU", raising=False)
    base.reset()
    sig._cached.cache_clear()
    yield
    base.reset()
    sig._cached.cache_clear()


def use(monkeypatch, mode, spans):
    monkeypatch.setenv("GC_MODEL_SIG", mode)
    monkeypatch.setitem(base._loaded, "sig", FakeModel())
    monkeypatch.setattr(sig, "tag", lambda text: list(spans(text)) if callable(spans) else list(spans))


def status(q):
    out = proposal.evaluate(q)
    return None if out is None else out.check.status


def test_default_off_changes_nothing():
    p = proposal.parse("Take 5 mg daily")
    assert sig.hint("Take 5 mg daily", p.prepared, p.residual, {}) == []
    assert sig.tag("Take 5 mg daily") is None


def test_missed_mention_is_flagged(monkeypatch):
    q = "Is Caloradine 15 mg okay qwerty?"
    use(monkeypatch, "enforce", [(q.index("qwerty"), q.index("qwerty") + 6, "FREQ")])
    p = proposal.read(q).parsed
    assert "frequency" in p.ambiguities
    assert status(q) == "unverifiable"


def test_consumed_mention_is_not_flagged(monkeypatch):
    q = "Is 15 mg of Caloradine okay once daily?"
    use(monkeypatch, "enforce", [(q.index("15"), q.index("15") + 2, "DOSE"), (q.index("mg"), q.index("mg") + 2, "UNIT"),
                                 (q.index("once"), q.index("daily") + 5, "FREQ")])
    assert proposal.read(q).parsed.ambiguities == {}
    assert status(q) == "match"


def test_shadow_records_and_changes_nothing(monkeypatch):
    q = "Is 15 mg of Caloradine okay once daily by qwerty?"
    use(monkeypatch, "shadow", [(q.index("qwerty"), q.index("qwerty") + 6, "ROUTE")])
    before = status(q)
    assert "route" not in proposal.read(q).parsed.ambiguities
    assert status(q) == before
    rec = base.shadow_records()
    assert rec and rec[0]["model"] == "sig" and rec[0]["would_be"] == "review"


def test_no_weights_means_no_change(monkeypatch):
    monkeypatch.setenv("GC_MODEL_SIG", "enforce")
    monkeypatch.setenv("GC_MODEL_SIG_PATH", str(ROOT / "does-not-exist"))
    q = "Is 15 mg of Caloradine okay once daily?"
    assert proposal.read(q).parsed.ambiguities == {}
    assert sig.tag(q) is None
    assert base.unavailable_reason("sig")


def test_broken_runtime_is_ignored(monkeypatch):
    monkeypatch.setenv("GC_MODEL_SIG", "enforce")

    class Boom(FakeModel):
        def run(self, feeds):
            raise RuntimeError("x")

    monkeypatch.setitem(base._loaded, "sig", Boom())
    monkeypatch.setattr(sig, "_tokenizer", lambda m: type("T", (), {"encode_batch": lambda s, t: []})())
    assert sig.tag("Is 15 mg okay once daily?") is None


span_st = st.tuples(st.integers(0, 80), st.integers(1, 20), st.sampled_from(sig.FIELDS))


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.sampled_from(QUESTIONS), st.lists(span_st, max_size=6), st.sampled_from(["off", "shadow", "enforce"]))
def test_tagger_never_makes_a_check_more_permissive(monkeypatch, q, raw, mode):
    base.reset()
    sig._cached.cache_clear()
    monkeypatch.delenv("GC_MODEL_SIG", raising=False)
    before = status(q)
    spans = [(a, min(len(q), a + n), f) for a, n, f in raw if a < len(q)]
    use(monkeypatch, mode, spans)
    after = status(q)
    if before is None:
        assert mode != "off" or after is None
    else:
        assert after is not None and RANK[after] >= RANK[before]
        if before == "unverifiable":
            assert after == "unverifiable"
        if mode in ("off", "shadow"):
            assert after == before


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.sampled_from(QUESTIONS), st.lists(span_st, max_size=6))
def test_flags_only_add_ambiguities(monkeypatch, q, raw):
    base.reset()
    sig._cached.cache_clear()
    monkeypatch.delenv("GC_MODEL_SIG", raising=False)
    plain = proposal.parse(q)
    spans = [(a, min(len(q), a + n), f) for a, n, f in raw if a < len(q)]
    use(monkeypatch, "enforce", spans)
    hinted = proposal.parse(q)
    proposal._tagger_hint(q, hinted)
    for dim, reasons in plain.ambiguities.items():
        assert set(reasons) <= set(hinted.ambiguities.get(dim, []))
    assert hinted.dose == plain.dose and hinted.freq == plain.freq and hinted.route == plain.route
    assert hinted.duration == plain.duration and hinted.max_daily == plain.max_daily


def test_decode_joins_neighbours_and_applies_threshold():
    text = "take 5 mg orally"
    offs = [(0, 4), (5, 6), (7, 9), (10, 16)]
    z = (0.0,) * 7

    def p(i, v):
        r = list(z)
        r[0] = 1 - v
        r[i] = v
        return tuple(r)

    probs = [p(0, 1.0), p(1, 0.9), p(1, 0.8), p(4, 0.7)]
    assert sig.decode(text, offs, probs, 0.5) == [(5, 9, "DOSE"), (10, 16, "ROUTE")]
    assert sig.decode(text, offs, probs, 0.85) == [(5, 6, "DOSE")]
    assert sig.decode(text, offs, probs, 1.01) == []


def test_unaligned_text_falls_back_to_dimension_level(monkeypatch):
    q = "Is 15 mg ½ Caloradine okay?"
    use(monkeypatch, "enforce", [(q.index("15"), q.index("15") + 2, "DOSE")])
    found = sig.hint(q, "different length", "", {"dose": True})
    assert found == []
    found = sig.hint(q, "different length", "", {"dose": False})
    assert found and found[0][0] == "dose"


def test_module_imports_without_torch():
    code = ("import sys; sys.modules['torch']=None; sys.modules['onnxruntime']=None; sys.modules['tokenizers']=None;"
            "from app.models import sig; from app import proposal;"
            "p = proposal.parse('Is 5 mg daily ok?'); assert sig.hint('x', p.prepared, p.residual, {}) == []")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_manifest_refuses_non_tier_a(tmp_path):
    m = {"training_data": [{"name": "x", "licence": "cc-by-nc", "tier": "B"}], "licence": "mit", "sha256": "0"}
    w = tmp_path / "model.onnx"
    w.write_bytes(b"x")
    with pytest.raises(base.ModelLicenceError):
        base.check_manifest(m, w)


def test_threshold_env_override(monkeypatch):
    assert sig.threshold({"thresholds": {"span": 0.8}}) == 0.8
    monkeypatch.setenv("GC_SIG_TAU", "0.3")
    assert sig.threshold({"thresholds": {"span": 0.8}}) == 0.3
    assert sig.threshold({}) == 0.3


def test_synthetic_gold_spans_match_text():
    sys.path.insert(0, str(ROOT / "training" / "sig"))
    import synth

    for split in ("train", "dev", "test"):
        for r in synth.generate(300, split, 5):
            for a, b, f in r["spans"]:
                assert 0 <= a < b <= len(r["text"]) and f in sig.FIELDS and r["text"][a:b].strip()


def test_splits_share_no_text_or_label():
    d = ROOT / "data" / "datasets" / "sig"
    if not (d / "train.jsonl").is_file():
        pytest.skip("corpus not built")
    import json

    rows = {s: [json.loads(l) for l in (d / f"{s}.jsonl").read_text().splitlines()] for s in ("train", "dev", "test")}
    texts = {s: {r["text"].lower() for r in v if r["src"] in ("fda_weak", "synth")} for s, v in rows.items()}
    docs = {s: {r["doc"] for r in v if "doc" in r} for s, v in rows.items()}
    for a, b in (("train", "dev"), ("train", "test"), ("dev", "test")):
        assert not (docs[a] & docs[b])
    sy = {s: {r["text"].lower() for r in v if r["src"] == "synth"} for s, v in rows.items()}
    assert not (sy["train"] & sy["test"]) and not (sy["dev"] & sy["test"])


def test_spans_inside_a_word_are_dropped():
    text = "Is 20 mg once daily okay for Pullosestal?"
    i = text.index("tal")
    offs = [(3, 5), (6, 8), (i, i + 3)]
    z = [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)] * 3
    probs = [(0, 1, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0, 0), (0, 0, 0, 0, 1, 0, 0)]
    assert sig.decode(text, offs, probs, 0.5) == [(3, 5, "DOSE"), (6, 8, "UNIT")]
    assert sig.decode("5mg daily", [(0, 1), (1, 3)], [(0, 1, 0, 0, 0, 0, 0), (0, 0, 1, 0, 0, 0, 0)], 0.5) == [(0, 1, "DOSE"), (1, 3, "UNIT")]
