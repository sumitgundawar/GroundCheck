"""The trained de-identification model is optional and union-only: it can add redactions, never remove one,
and nothing here needs torch, onnxruntime or weights (the model is replaced by a fake backend)."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

import pytest
from hypothesis import HealthCheck, given, settings, strategies as st

os.environ["GROQ_API_KEY"] = ""
os.environ["FORCE_EXTRACTIVE"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import config, deid  # noqa: E402
from app.models import base, deid_ner  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CASES = json.loads((ROOT / "eval" / "pii_cases.json").read_text())["cases"]
TEXTS = [c["text"] for c in CASES]
KINDS = deid_ner.KINDS


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in config.MODEL_NAMES:
        monkeypatch.delenv(f"GC_MODEL_{n.upper()}", raising=False)
        monkeypatch.delenv(f"GC_MODEL_{n.upper()}_PATH", raising=False)
    base.reset()
    deid_ner.reset()
    yield
    base.reset()
    deid_ner.reset()


def covered(text: str, result: deid.Result) -> set[int]:
    out = set()
    for e in result.entities:
        out.update(range(e.start, e.end))
    return out


def fake(spans):
    return lambda text: [s for s in spans if s[1] <= len(text)]


def run(text, backend=None, mode="enforce", monkeypatch=None):
    if backend is not None:
        deid_ner.set_backend(backend)
        monkeypatch.setenv("GC_MODEL_DEID_NER", mode)
    return deid.deidentify(text)


# --- add_only ----------------------------------------------------------------

span_st = st.tuples(st.integers(0, 60), st.integers(1, 20)).map(lambda t: (t[0], t[0] + t[1]))


@given(st.lists(span_st, max_size=6), st.lists(span_st, max_size=6))
def test_add_only_never_overlaps_base_and_stays_inside_model(base_spans, model_spans):
    extra = base.add_only(base_spans, model_spans, min_len=1)
    for a, b in extra:
        assert a < b
        assert not any(a < e and s < b for s, e in base_spans)
        assert any(ms <= a and b <= me for ms, me in model_spans)


@given(st.lists(span_st, max_size=6), st.lists(span_st, max_size=6))
def test_add_only_union_covers_base(base_spans, model_spans):
    extra = base.add_only(base_spans, model_spans, min_len=1)
    before = {i for s, e in base_spans for i in range(s, e)}
    after = before | {i for s, e in extra for i in range(s, e)}
    assert before <= after
    assert after == before | {i for s, e in model_spans for i in range(s, e)}


def test_add_only_keeps_extra_fields():
    assert base.add_only([(5, 10)], [(0, 20, "name", 0.9)], min_len=1) == [(0, 5, "name", 0.9), (10, 20, "name", 0.9)]


def test_add_only_empty():
    assert base.add_only([], []) == []
    assert base.add_only([(0, 5)], [(1, 4)]) == []


# --- union property on the real de-identifier ---------------------------------

model_span_st = st.tuples(st.integers(0, 80), st.integers(1, 25), st.sampled_from(KINDS),
                          st.floats(0.6, 1.0)).map(lambda t: (t[0], t[0] + t[1], t[2], t[3]))


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.sampled_from(TEXTS), st.lists(model_span_st, max_size=6), st.sampled_from(["enforce", "shadow", "off"]))
def test_model_never_removes_a_rule_redaction(monkeypatch, text, spans, mode):
    monkeypatch.delenv("GC_MODEL_DEID_NER", raising=False)
    deid_ner.set_backend(None)
    without = deid.deidentify(text)
    deid_ner.set_backend(fake(spans))
    monkeypatch.setenv("GC_MODEL_DEID_NER", mode)
    with_model = deid.deidentify(text)
    assert covered(text, without) <= covered(text, with_model)
    rule_kinds = {(e.start, e.end, e.kind) for e in without.entities}
    assert rule_kinds <= {(e.start, e.end, e.kind) for e in with_model.entities}


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(st.lists(st.sampled_from(TEXTS), min_size=1, max_size=3), st.lists(model_span_st, max_size=5))
def test_union_holds_on_composed_text(monkeypatch, parts, spans):
    text = " ".join(parts)
    monkeypatch.delenv("GC_MODEL_DEID_NER", raising=False)
    without = deid.deidentify(text)
    deid_ner.set_backend(fake(spans))
    monkeypatch.setenv("GC_MODEL_DEID_NER", "enforce")
    with_model = deid.deidentify(text)
    assert covered(text, without) <= covered(text, with_model)


def test_union_on_every_regression_case_with_a_greedy_model(monkeypatch):
    """A model that tags every word as a name must still leave every rule redaction in place."""
    import re

    def greedy(text):
        return [(m.start(), m.end(), "NAME", 0.99) for m in re.finditer(r"\w+", text)]

    for text in TEXTS:
        deid_ner.set_backend(None)
        monkeypatch.delenv("GC_MODEL_DEID_NER", raising=False)
        without = deid.deidentify(text)
        deid_ner.set_backend(greedy)
        monkeypatch.setenv("GC_MODEL_DEID_NER", "enforce")
        with_model = deid.deidentify(text)
        assert covered(text, without) <= covered(text, with_model), text


# --- off by default, shadow, failures ------------------------------------------

def test_off_by_default_even_with_a_backend():
    deid_ner.set_backend(fake([(0, 5, "NAME", 0.99)]))
    assert deid.deidentify("Zorblat visited the clinic.").text == deid.deidentify("Zorblat visited the clinic.").text
    assert "[NAME]" not in deid.deidentify("Zorblat visited the clinic.").text


def test_enforce_adds_a_name_the_rules_miss(monkeypatch):
    text = "Zorblat visited the clinic on a bicycle."
    assert "[NAME]" not in deid.deidentify(text).text
    out = run(text, fake([(0, 7, "NAME", 0.95)]), monkeypatch=monkeypatch)
    assert out.text.startswith("[NAME] visited")
    assert any(e.detector == deid.MODEL_DETECTOR for e in out.entities)


def test_shadow_adds_nothing(monkeypatch):
    text = "Zorblat visited the clinic on a bicycle."
    out = run(text, fake([(0, 7, "NAME", 0.95)]), mode="shadow", monkeypatch=monkeypatch)
    assert out.text == text


def test_backend_exception_means_rules_only(monkeypatch):
    def boom(_):
        raise RuntimeError("x")

    text = "Mr Smith has a fever."
    base_out = deid.deidentify(text)
    out = run(text, boom, monkeypatch=monkeypatch)
    assert out.text == base_out.text


def test_garbage_spans_are_ignored(monkeypatch):
    text = "Mr Smith has a fever."
    spans = [(-3, 4, "NAME", 0.9), (5, 5, "NAME", 0.9), (2, 999, "NAME", 0.9), (0, 3, "NOPE", 0.9), (0, 3, "NAME", 0.1)]
    deid_ner.set_backend(None)
    monkeypatch.delenv("GC_MODEL_DEID_NER", raising=False)
    plain = deid.deidentify(text).text
    deid_ner.set_backend(fake(spans))
    monkeypatch.setenv("GC_MODEL_DEID_NER", "enforce")
    assert deid.deidentify(text).text == plain


def test_low_confidence_is_dropped(monkeypatch):
    text = "Zorblat visited the clinic."
    out = run(text, fake([(0, 7, "NAME", 0.3)]), monkeypatch=monkeypatch)
    assert out.text == text


# --- filters on model spans -----------------------------------------------------

def test_formulary_drug_is_not_redacted_below_high_confidence(monkeypatch):
    text = "Take warfarin with food."
    out = run(text, fake([(5, 13, "NAME", 0.8)]), monkeypatch=monkeypatch)
    assert "warfarin" in out.text


def test_dose_is_not_an_id(monkeypatch):
    text = "Give 500 mg twice daily."
    out = run(text, fake([(5, 8, "ID", 0.99)]), monkeypatch=monkeypatch)
    assert "500 mg" in out.text


def test_id_needs_a_digit_and_date_needs_a_date(monkeypatch):
    text = "Take it with water in the morning."
    out = run(text, fake([(8, 12, "ID", 0.99), (13, 18, "DATE", 0.99)]), monkeypatch=monkeypatch)
    assert out.text == text


def test_model_id_with_digits_is_added(monkeypatch):
    text = "Ref X9Z7Q2 was logged."
    out = run(text, fake([(4, 10, "ID", 0.95)]), monkeypatch=monkeypatch)
    assert "[ID]" in out.text and "X9Z7Q2" not in out.text


def test_model_phone_email_address_kinds(monkeypatch):
    text = "Reach me at 4155550123 or ab@zz.io, I live at 12 Quux Lane."
    spans = [(12, 22, "PHONE", 0.9), (26, 34, "EMAIL", 0.9), (49, 60, "ADDRESS", 0.9)]
    out = run(text, fake(spans), monkeypatch=monkeypatch).text
    assert "4155550123" not in out and "ab@zz.io" not in out and "Quux" not in out


def test_model_span_does_not_split_a_rule_span(monkeypatch):
    text = "Patient NHS number 943 476 5919 was seen."
    deid_ner.set_backend(None)
    monkeypatch.delenv("GC_MODEL_DEID_NER", raising=False)
    plain = deid.deidentify(text)
    out = run(text, fake([(15, 25, "ID", 0.99)]), monkeypatch=monkeypatch)
    assert [(e.start, e.end, e.kind) for e in plain.entities] == [
        (e.start, e.end, e.kind) for e in out.entities if e.detector != deid.MODEL_DETECTOR]


# --- no heavy dependencies ---------------------------------------------------------

def test_runtime_module_imports_no_torch():
    tree = ast.parse((ROOT / "app" / "models" / "deid_ner.py").read_text())
    names = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            names.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module:
            names.add(n.module.split(".")[0])
    assert "torch" not in names and "transformers" not in names


def test_enforce_without_weights_changes_nothing(monkeypatch, tmp_path):
    monkeypatch.setenv("GC_MODEL_DEID_NER", "enforce")
    monkeypatch.setenv("GC_MODEL_DEID_NER_PATH", str(tmp_path / "missing"))
    for text in TEXTS[:40]:
        monkeypatch.delenv("GC_MODEL_DEID_NER", raising=False)
        plain = deid.deidentify(text).text
        monkeypatch.setenv("GC_MODEL_DEID_NER", "enforce")
        assert deid.deidentify(text).text == plain
    assert deid_ner.spans("John Smith") == ("off", [])


def test_non_tier_a_manifest_is_refused(tmp_path):
    w = tmp_path / "model.onnx"
    w.write_bytes(b"x")
    man = {"licence": "MIT", "sha256": base._sha256(w),
           "training_data": [{"name": "ai4privacy", "licence": "non-commercial", "tier": "B"}]}
    with pytest.raises(base.ModelLicenceError):
        base.check_manifest(man, w)


def test_exported_manifest_is_tier_a_only(tmp_path):
    from training.deid import export

    w = tmp_path / "model.onnx"
    w.write_bytes(b"weights")
    man = export.build_manifest(w, 0.6)
    base.check_manifest(man, w)
    assert all(d["tier"] == "A" for d in man["training_data"])
    assert not any("ai4privacy" in d["name"].lower() for d in man["training_data"])
    assert man["labels"] == deid_ner.LABELS


def test_label_sets_agree():
    from training.deid import common

    assert common.LABELS == deid_ner.LABELS and common.KINDS == deid_ner.KINDS


# --- decoder ----------------------------------------------------------------------------

def test_decode_merges_pieces_and_trims():
    text = "see John Smith now"
    offs = [(0, 0), (0, 3), (3, 8), (8, 14), (14, 18), (0, 0)]
    ids = [0, 0, deid_ner.LABELS.index("B-NAME"), deid_ner.LABELS.index("I-NAME"), 0, 0]
    out = deid_ner._decode(offs, ids, [1, 1, 0.9, 0.7, 1, 1], text)
    assert out == [(4, 14, "NAME", pytest.approx(0.8))]


def test_decode_splits_on_new_b_and_kind_change():
    L = deid_ner.LABELS.index
    offs = [(0, 3), (4, 7), (8, 11)]
    out = deid_ner._decode(offs, [L("B-NAME"), L("B-NAME"), L("I-DATE")], [1, 1, 1], "abc def ghi")
    assert [(a, b, k) for a, b, k, _ in out] == [(0, 3, "NAME"), (4, 7, "NAME"), (8, 11, "DATE")]


# --- word expansion and validity ---------------------------------------------------------

@pytest.mark.parametrize("text,span,kind,want", [
    ("Dr Rao came", (4, 6), "NAME", (3, 6)),
    ("Dr Rao came", (3, 5), "NAME", (3, 6)),
    ("seen 2024-03-12 ok", (7, 9), "DATE", (5, 15)),
    ("seen 2024-03-12 ok", (5, 15), "DATE", (5, 15)),
    ("a b", (0, 1), "NAME", (0, 1)),
    ("mail ab@zz.io. Next", (5, 8), "EMAIL", (5, 13)),
])
def test_expand_to_whole_words(text, span, kind, want):
    assert deid_ner.expand(text, span[0], span[1], kind) == want


def test_expand_never_shrinks_or_leaves_text():
    for text in TEXTS:
        for a in range(0, len(text), 7):
            b = min(len(text), a + 5)
            a2, b2 = deid_ner.expand(text, a, b, "ID")
            assert 0 <= a2 <= a and b <= b2 <= len(text)


def test_email_needs_at_sign_and_phone_needs_digits(monkeypatch):
    deid_ner.set_backend(fake([(0, 3, "EMAIL", 0.9), (4, 8, "PHONE", 0.9), (9, 12, "EMAIL", 0.9)]))
    monkeypatch.setenv("GC_MODEL_DEID_NER", "enforce")
    assert deid_ner.spans("the call me a@b")[1] == []


def test_expanded_span_is_still_union_only(monkeypatch):
    text = "Dr Rao came. NHS number 943 476 5919."
    deid_ner.set_backend(None)
    monkeypatch.delenv("GC_MODEL_DEID_NER", raising=False)
    plain = deid.deidentify(text)
    deid_ner.set_backend(fake([(4, 6, "NAME", 0.95)]))
    monkeypatch.setenv("GC_MODEL_DEID_NER", "enforce")
    out = deid.deidentify(text)
    assert covered(text, plain) <= covered(text, out)


def test_trim_name_drops_lowercase_edges():
    assert deid_ner.trim_name("my mum Aoife said", 3, 12) == (7, 12)
    assert deid_ner.trim_name("mum", 0, 3) is None
    assert deid_ner.trim_name("Ana Maria da Silva", 0, 18) == (0, 18)
    assert deid_ner.trim_name("Ana to", 0, 6) == (0, 3)


def test_address_needs_a_number_and_name_is_trimmed_in_spans(monkeypatch):
    text = "mum Aoife lives in Leeds at 12 Oak Rd."
    deid_ner.set_backend(fake([(0, 9, "NAME", 0.9), (19, 24, "ADDRESS", 0.9), (28, 37, "ADDRESS", 0.9)]))
    monkeypatch.setenv("GC_MODEL_DEID_NER", "enforce")
    mode, spans = deid_ner.spans(text)
    assert [(a, b, k) for a, b, k, _ in spans] == [(4, 9, "NAME"), (28, 37, "ADDRESS")]
