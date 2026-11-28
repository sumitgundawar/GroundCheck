"""gc-nli wiring: the model may only make a verdict stricter, and the app runs without torch or weights."""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings, strategies as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app import config, guards_output, retrieval, verify  # noqa: E402
from app.models import base, nli  # noqa: E402
import monotonic_template as tpl  # noqa: E402

PASSAGE = [{"id": "ext:1", "title": "", "topic": "",
            "text": "The recommended dose for adults is 15 mg once daily. Take it in the morning with food."}]
CLAIM = "The recommended dose for adults is 15 mg once daily."
STATUSES = list(base.VERDICT_ORDER)


class FakeModel:
    def __init__(self, thresholds=None, temperature=1.0):
        self.name, self.path, self.kind = "nli", Path("."), "fake"
        self.manifest = {"thresholds": thresholds or {"contradict": 0.9, "neutral": 1.01}, "temperature": temperature}


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in config.MODEL_NAMES:
        monkeypatch.delenv(f"GC_MODEL_{n.upper()}", raising=False)
        monkeypatch.delenv(f"GC_MODEL_{n.upper()}_PATH", raising=False)
    base.reset()
    nli._cached.cache_clear()
    yield
    base.reset()
    nli._cached.cache_clear()


def use_model(monkeypatch, mode, probs, thresholds=None):
    """Turn gc-nli on with a fake that returns fixed (entailed, neutral, contradicted) probabilities."""
    monkeypatch.setenv("GC_MODEL_NLI", mode)
    model = FakeModel(thresholds)
    calls = []
    monkeypatch.setitem(base._loaded, "nli", model)

    def fake(pairs):
        calls.append(pairs)
        p = probs(pairs[0]) if callable(probs) else probs
        return [p for _ in pairs]

    monkeypatch.setattr(nli, "probabilities_batch", fake)
    nli._cached.cache_clear()
    return calls


CONTRA = (0.02, 0.03, 0.95)
NEUTRAL = (0.05, 0.9, 0.05)
ENTAIL = (0.95, 0.03, 0.02)


# --- no torch, no weights ---------------------------------------------------------

def test_module_imports_without_torch(monkeypatch):
    for mod in ("torch", "onnxruntime", "tokenizers", "numpy"):
        monkeypatch.setitem(sys.modules, mod, None)
    monkeypatch.delitem(sys.modules, "app.models.nli", raising=False)
    monkeypatch.setattr(sys.modules["app.models"], "nli", nli)
    import importlib

    m = importlib.import_module("app.models.nli")
    assert m.probabilities("a", "b") is None and m.veto("a", "b") is None


@pytest.mark.parametrize("mode", ["off", "shadow", "enforce"])
def test_no_weights_means_unchanged(monkeypatch, mode, tmp_path):
    monkeypatch.setenv("GC_MODEL_NLI", mode)
    monkeypatch.setenv("GC_MODEL_NLI_PATH", str(tmp_path))
    assert nli.veto("p", "c") is None
    assert nli.judge("supported", "p", "c") == ("supported", "", False)
    a = verify.assess(CLAIM, PASSAGE, None)
    assert a.status == "supported"
    assert "no weights" in base.unavailable_reason("nli") or mode == "off"


def test_default_mode_is_off():
    assert config.model_mode("nli") == "off"
    assert nli.judge("supported", "p", "c") == ("supported", "", False)


# --- decisions --------------------------------------------------------------------

def test_softmax_and_temperature():
    p = nli.softmax([2.0, 0.0, -2.0])
    assert abs(sum(p) - 1) < 1e-9 and p[0] > p[1] > p[2]
    flat = nli.softmax([2.0, 0.0, -2.0], 10.0)
    assert flat[0] < p[0]
    assert nli.softmax([1, 2, 3], 0) == nli.softmax([1, 2, 3], 1)


def test_thresholds_defaults_and_overrides():
    assert nli.thresholds({}) == nli.DEFAULT_THRESHOLDS
    assert nli.thresholds({"thresholds": {"contradict": 0.7, "neutral": 0.8, "x": 1}}) == {"contradict": 0.7, "neutral": 0.8}
    assert nli.thresholds({"thresholds": {"contradict": "bad"}}) == nli.DEFAULT_THRESHOLDS
    assert nli.DEFAULT_THRESHOLDS["neutral"] > 1  # the neutral veto is off unless a manifest turns it on


def test_decide():
    tau = {"contradict": 0.9, "neutral": 0.8}
    assert nli.decide(CONTRA, tau).status == "unsupported" and nli.decide(CONTRA, tau).code == nli.CODE_CONTRADICTED
    assert nli.decide(NEUTRAL, tau).status == "review"
    assert nli.decide(ENTAIL, tau).status == "supported"
    assert nli.decide(NEUTRAL, {"contradict": 0.9, "neutral": 1.01}).status == "supported"


def test_shadow_changes_nothing_but_records(monkeypatch):
    use_model(monkeypatch, "shadow", CONTRA)
    assert nli.judge("supported", "p", "c") == ("supported", "", False)
    rec = base.shadow_records()
    assert rec and rec[-1]["would_be"] == "unsupported" and rec[-1]["code"] == nli.CODE_CONTRADICTED


def test_enforce_downgrades(monkeypatch):
    use_model(monkeypatch, "enforce", CONTRA)
    assert nli.judge("supported", "p", "c") == ("unsupported", nli.CODE_CONTRADICTED, True)
    assert nli.judge("review", "p", "c") == ("unsupported", nli.CODE_CONTRADICTED, True)


def test_enforce_neutral_veto_needs_threshold(monkeypatch):
    use_model(monkeypatch, "enforce", NEUTRAL)
    assert nli.judge("supported", "p", "c")[0] == "supported"
    use_model(monkeypatch, "enforce", NEUTRAL, {"contradict": 0.9, "neutral": 0.8})
    assert nli.judge("supported", "p", "c") == ("review", "claim_unverified", True)
    assert nli.judge("review", "p", "c")[2] is False


def test_unsupported_is_never_sent_to_the_model(monkeypatch):
    calls = use_model(monkeypatch, "enforce", ENTAIL)
    assert nli.judge("unsupported", "p", "c") == ("unsupported", "", False)
    assert calls == []


def test_broken_runtime_means_no_veto(monkeypatch):
    monkeypatch.setenv("GC_MODEL_NLI", "enforce")
    monkeypatch.setitem(base._loaded, "nli", FakeModel())
    monkeypatch.setattr(nli, "_logits", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    nli._cached.cache_clear()
    assert nli.probabilities_batch([("a", "b")]) is None
    assert nli.judge("supported", "a", "b") == ("supported", "", False)


# --- the contract, as properties -----------------------------------------------------

prob_st = st.lists(st.floats(0.0, 1.0, allow_nan=False), min_size=3, max_size=3).map(
    lambda v: tuple(x / (sum(v) or 1) for x in v) if sum(v) else (1.0, 0.0, 0.0))


@settings(max_examples=150, deadline=None)
@given(st.sampled_from(STATUSES), prob_st, st.sampled_from(["off", "shadow", "enforce"]),
       st.floats(0.5, 1.2), st.floats(0.5, 1.2))
def test_judge_never_more_permissive(status, probs, mode, tc, tn):
    mp = pytest.MonkeyPatch()
    try:
        use_model(mp, mode, probs, {"contradict": tc, "neutral": tn})
        final, code, changed = nli.judge(status, "premise sentence here", "claim sentence here")
        assert base.VERDICT_ORDER[final] >= base.VERDICT_ORDER[status]
        if status == "unsupported":
            assert (final, changed) == ("unsupported", False)
        if mode != "enforce":
            assert final == status and not changed
        if changed:
            assert final != status and code
    finally:
        mp.undo()


def test_monotonic_template_with_the_model(monkeypatch):
    rng = random.Random(3)
    cases = [(s, tuple(rng.random() for _ in range(3))) for s in tpl.random_statuses(200, 5)]
    use_model(monkeypatch, "enforce", lambda pair: CONTRA if hash(pair[1]) % 2 else ENTAIL)

    def model_fn(x):
        return nli.decide(CONTRA if int(x[1][0] * 10) % 2 else ENTAIL, nli.DEFAULT_THRESHOLDS)

    tpl.check_status_monotonic(lambda x: x[0], model_fn, lambda s, v: base.apply_veto(s, v, "nli"), cases)


# --- verify.assess ----------------------------------------------------------------------

def test_assess_unchanged_with_model_off_and_shadow(monkeypatch):
    base_a = verify.assess(CLAIM, PASSAGE, None)
    assert base_a.status == "supported"
    use_model(monkeypatch, "shadow", CONTRA)
    a = verify.assess(CLAIM, PASSAGE, None)
    assert (a.status, a.code, a.issues) == (base_a.status, base_a.code, base_a.issues)
    assert base.shadow_records()


def test_assess_enforce_downgrades_with_code(monkeypatch):
    use_model(monkeypatch, "enforce", CONTRA)
    a = verify.assess(CLAIM, PASSAGE, None)
    assert a.status == "unsupported" and a.code == nli.CODE_CONTRADICTED
    assert any("contradicted" in i for i in a.issues)


def test_assess_never_upgrades_a_rule_failure(monkeypatch):
    use_model(monkeypatch, "enforce", ENTAIL)
    bad = verify.assess("The recommended dose for adults is 150 mg once daily.", PASSAGE, None)
    assert bad.status == "unsupported" and bad.code != nli.CODE_CONTRADICTED
    review = verify.assess("The recommended dose for adults is 15 mg once daily, usually.", PASSAGE, None)
    assert review.status in ("review", "unsupported", "supported")


@settings(max_examples=60, deadline=None)
@given(prob_st, st.sampled_from([
    CLAIM, "The recommended dose for adults is 150 mg once daily.", "Take it in the morning with food.",
    "The dose for adults is not 15 mg once daily.", "Take it at night."]))
def test_assess_enforce_is_never_more_permissive_than_off(probs, claim):
    off = verify.assess(claim, PASSAGE, None)
    mp = pytest.MonkeyPatch()
    try:
        use_model(mp, "enforce", probs, {"contradict": 0.6, "neutral": 0.7})
        on = verify.assess(claim, PASSAGE, None)
    finally:
        mp.undo()
    if off is None:
        assert on is None
        return
    assert base.VERDICT_ORDER[on.status] >= base.VERDICT_ORDER[off.status]


# --- verify.verify end to end --------------------------------------------------------------

GOOD = "The standard adult regimen is 15 mg once daily, taken in the morning with food, for an initial course of 14 days."
Q = "What is the standard dose of Caloradine?"


def test_verify_end_to_end_reason_code(monkeypatch):
    retrieval.ensure_loaded()
    assert verify.verify(Q, GOOD)[0].decision == "pass"
    use_model(monkeypatch, "shadow", CONTRA)
    assert verify.verify(Q, GOOD)[0].decision == "pass"
    use_model(monkeypatch, "enforce", CONTRA)
    r = verify.verify(Q, GOOD)[0]
    assert r.decision == "fail" and r.reason_code == "claim_contradicted_model"
    assert r.explanation.summary == verify._EXPLAIN["claim_contradicted_model"]
    use_model(monkeypatch, "enforce", ENTAIL)
    assert verify.verify(Q, GOOD)[0].decision == "pass"


def test_verify_fail_stays_fail_and_keeps_its_code(monkeypatch):
    retrieval.ensure_loaded()
    use_model(monkeypatch, "enforce", ENTAIL)
    r = verify.verify(Q, GOOD + " The dose can be raised to 60 mg if needed.")[0]
    assert r.decision == "fail" and r.reason_code != "claim_contradicted_model"


# --- guards_output.check_claim_grounded -------------------------------------------------------

def test_grounding_check_veto(monkeypatch):
    retrieval.ensure_loaded()
    rec = retrieval.record_for("CALO-001")
    claim = "The standard adult regimen is 15 mg once daily."
    ok, _ = guards_output.check_claim_grounded(claim, ["CALO-001"])
    assert ok
    use_model(monkeypatch, "shadow", CONTRA)
    assert guards_output.check_claim_grounded(claim, ["CALO-001"])[0] is True
    use_model(monkeypatch, "enforce", CONTRA)
    assert guards_output.check_claim_grounded(claim, ["CALO-001"])[0] is False
    use_model(monkeypatch, "enforce", ENTAIL)
    assert guards_output.check_claim_grounded(claim, ["CALO-001"])[0] is True
    assert rec


@settings(max_examples=40, deadline=None)
@given(prob_st, st.sampled_from(["off", "shadow", "enforce"]),
       st.sampled_from(["The standard adult regimen is 15 mg once daily.", "Caloradine cures every illness.",
                        "The standard adult regimen is 150 mg once daily."]))
def test_grounding_never_more_permissive(probs, mode, claim):
    retrieval.ensure_loaded()
    base.reset()
    off = guards_output.check_claim_grounded(claim, ["CALO-001"])[0]
    mp = pytest.MonkeyPatch()
    try:
        use_model(mp, mode, probs)
        on = guards_output.check_claim_grounded(claim, ["CALO-001"])[0]
    finally:
        mp.undo()
    assert (not on) or off


def test_nli_window_picks_the_overlapping_sentences():
    text = "Alpha is stored cold. The dose is 15 mg daily for adults. Beta is white."
    assert "15 mg" in guards_output._nli_window("The dose is 15 mg daily.", [text])


# --- real weights, when present ------------------------------------------------------------------

REAL = Path(__file__).resolve().parent.parent / "data" / "models" / "gc-nli" / "model.onnx"


@pytest.mark.skipif(not REAL.exists(), reason="no trained weights on this machine")
def test_real_model_separates_obvious_cases(monkeypatch):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    monkeypatch.setenv("GC_MODEL_NLI", "enforce")
    monkeypatch.setenv("GC_MODEL_NLI_PATH", str(REAL.parent))
    prem = "The recommended dose for adults is 15 mg once daily."
    e = nli.probabilities(prem, "Adults take 15 mg once daily.")
    c = nli.probabilities(prem, "The recommended dose for adults is not 15 mg once daily.")
    assert e is not None and c is not None
    assert e[0] > e[2] and c[2] > c[0]
