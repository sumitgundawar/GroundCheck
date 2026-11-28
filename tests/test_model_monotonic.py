import json
import hashlib
import sys
from pathlib import Path

import pytest
from hypothesis import given, strategies as st

from app import config
from app.models import base
from app.models.base import ModelLicenceError, ModelVeto, apply_veto, union_spans, worse
import monotonic_template as tpl

STATUSES = list(base.VERDICT_ORDER)
status_st = st.sampled_from(STATUSES)
veto_st = st.one_of(
    st.none(),
    st.builds(ModelVeto, model=st.just("nli"), status=status_st, code=st.text(max_size=8),
              score=st.floats(0, 1, allow_nan=False)),
)
mode_st = st.sampled_from(["off", "shadow", "enforce", "bogus", "", "ENFORCE ", "Shadow"])


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for n in config.MODEL_NAMES:
        monkeypatch.delenv(f"GC_MODEL_{n.upper()}", raising=False)
        monkeypatch.delenv(f"GC_MODEL_{n.upper()}_PATH", raising=False)
    base.reset()
    yield
    base.reset()


@given(status_st, status_st)
def test_worse_is_max_commutative_idempotent(a, b):
    o = base.VERDICT_ORDER
    assert worse(a, b) == worse(b, a)
    assert o[worse(a, b)] >= max(o[a], o[b]) and worse(a, b) in (a, b)
    assert worse(a, a) == a


@given(status_st, status_st, status_st)
def test_worse_associative(a, b, c):
    assert worse(worse(a, b), c) == worse(a, worse(b, c))


def test_worse_rejects_unknown():
    with pytest.raises(ValueError):
        worse("supported", "maybe")
    with pytest.raises(ValueError):
        ModelVeto(model="nli", status="pass")
    with pytest.raises(ValueError):
        apply_veto("pass", None)


def test_ordering():
    assert worse("supported", "review") == "review"
    assert worse("review", "unsupported") == "unsupported"
    assert worse("unsupported", "supported") == "unsupported"


@given(status_st, veto_st, mode_st)
def test_apply_never_more_permissive_in_any_mode(rule, veto, m):
    import os

    os.environ["GC_MODEL_NLI"] = m
    try:
        final, changed = apply_veto(rule, veto, "nli")
    finally:
        del os.environ["GC_MODEL_NLI"]
    assert base.VERDICT_ORDER[final] >= base.VERDICT_ORDER[rule]
    assert changed == (final != rule)


@given(status_st, veto_st)
def test_refusal_is_never_lifted(rule, veto):
    import os

    for m in ("off", "shadow", "enforce"):
        os.environ["GC_MODEL_NLI"] = m
        try:
            if rule == "unsupported":
                assert apply_veto(rule, veto, "nli")[0] == "unsupported"
        finally:
            del os.environ["GC_MODEL_NLI"]


def test_off_and_unset_are_inert(monkeypatch):
    v = ModelVeto("nli", "unsupported", "x", 0.99)
    assert apply_veto("supported", v, "nli") == ("supported", False)
    monkeypatch.setenv("GC_MODEL_NLI", "off")
    assert apply_veto("supported", v, "nli") == ("supported", False)
    monkeypatch.setenv("GC_MODEL_NLI", "garbage")
    assert apply_veto("supported", v, "nli") == ("supported", False)


def test_shadow_logs_but_changes_nothing(monkeypatch, caplog):
    monkeypatch.setenv("GC_MODEL_NLI", "shadow")
    v = ModelVeto("nli", "unsupported", "claim_contradicted_model", 0.97)
    with caplog.at_level("INFO", logger="groundcheck.models"):
        assert apply_veto("supported", v, "nli") == ("supported", False)
    rec = base.shadow_records()
    assert rec == [{"model": "nli", "rule": "supported", "would_be": "unsupported",
                    "code": "claim_contradicted_model", "score": 0.97}]
    assert "model shadow" in caplog.text
    apply_veto("unsupported", v, "nli")
    apply_veto("supported", ModelVeto("nli"), "nli")
    assert len(base.shadow_records()) == 1


def test_shadow_buffer_is_bounded(monkeypatch):
    monkeypatch.setenv("GC_MODEL_NLI", "shadow")
    v = ModelVeto("nli", "review")
    for _ in range(base._SHADOW_MAX + 50):
        apply_veto("supported", v, "nli")
    assert len(base.shadow_records()) == base._SHADOW_MAX


def test_enforce_tightens(monkeypatch):
    monkeypatch.setenv("GC_MODEL_NLI", "enforce")
    assert apply_veto("supported", ModelVeto("nli", "review"), "nli") == ("review", True)
    assert apply_veto("review", ModelVeto("nli", "unsupported"), "nli") == ("unsupported", True)
    assert apply_veto("review", ModelVeto("nli", "supported"), "nli") == ("review", False)
    assert apply_veto("unsupported", ModelVeto("nli", "supported"), "nli") == ("unsupported", False)
    assert apply_veto("supported", None, "nli") == ("supported", False)


def test_template_runs_with_random_inputs(monkeypatch):
    monkeypatch.setenv("GC_MODEL_NLI", "enforce")
    inputs = tpl.random_statuses(500, seed=3)
    tpl.check_status_monotonic(lambda x: x, lambda x: ModelVeto("nli", "unsupported" if x == "review" else "supported"),
                               lambda s, v: apply_veto(s, v, "nli"), inputs)
    tpl.check_status_monotonic(lambda x: x, lambda x: None, lambda s, v: apply_veto(s, v, "nli"), inputs)


def test_template_catches_a_loosening_model():
    def bad_apply(rule, veto):
        return "supported", True

    with pytest.raises(AssertionError):
        tpl.check_status_monotonic(lambda x: x, lambda x: None, bad_apply, ["review"])


@given(st.lists(st.tuples(st.integers(0, 50), st.integers(0, 50), st.sampled_from(["NAME", "DATE"]))),
       st.lists(st.tuples(st.integers(0, 50), st.integers(0, 50), st.sampled_from(["NAME", "DATE", "ID"]))))
def test_union_spans_is_superset(rule, model):
    out = union_spans(rule, model)
    assert set(rule) <= set(out) and set(model) <= set(out)
    assert out[: len(rule)] == [tuple(s) for s in rule]
    assert len(out) == len(set(out)) + (len(rule) - len(set(rule)))


def test_union_spans_keeps_rule_spans_even_if_model_disagrees():
    assert union_spans([(0, 5, "NAME")], [(0, 3, "NAME")]) == [(0, 5, "NAME"), (0, 3, "NAME")]
    assert union_spans([(0, 5, "NAME")], []) == [(0, 5, "NAME")]


def test_unknown_model_name_is_an_error():
    with pytest.raises(KeyError):
        base.mode("nope")


def test_config_mode_parsing(monkeypatch):
    for raw, want in [("enforce", "enforce"), (" Shadow ", "shadow"), ("OFF", "off"), ("on", "off"), ("", "off")]:
        monkeypatch.setenv("GC_MODEL_RERANK", raw)
        assert config.model_mode("rerank") == want
    monkeypatch.delenv("GC_MODEL_RERANK")
    assert config.model_mode("rerank") == "off"


# --- loading ---------------------------------------------------------------

def _make_model(tmp_path, tier="A", sha=None, licence="MIT", weights=b"not a real model"):
    d = tmp_path / "gc-test"
    d.mkdir()
    (d / "model.onnx").write_bytes(weights)
    manifest = {"licence": licence, "sha256": sha or hashlib.sha256(weights).hexdigest(),
                "training_data": [{"name": "PubHealth", "licence": "MIT", "tier": tier}]}
    (d / "manifest.json").write_text(json.dumps(manifest))
    return d


def test_active_is_off_when_flag_off_and_never_loads(monkeypatch):
    called = []
    monkeypatch.setattr(base, "_load", lambda n: called.append(n))
    assert base.active("nli") == ("off", None)
    assert called == []


def test_missing_weights_means_off(monkeypatch, tmp_path):
    monkeypatch.setenv("GC_MODEL_NLI", "enforce")
    monkeypatch.setenv("GC_MODEL_NLI_PATH", str(tmp_path / "nothing"))
    assert base.active("nli") == ("off", None)
    assert "no weights" in base.unavailable_reason("nli")


def test_missing_optional_dependency_means_off(monkeypatch, tmp_path):
    d = _make_model(tmp_path)
    monkeypatch.setenv("GC_MODEL_NLI", "enforce")
    monkeypatch.setenv("GC_MODEL_NLI_PATH", str(d))
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    assert base.active("nli") == ("off", None)
    assert "cannot load" in base.unavailable_reason("nli")


def test_corrupt_weights_mean_off_when_runtime_present(monkeypatch, tmp_path):
    d = _make_model(tmp_path)
    monkeypatch.setenv("GC_MODEL_NLI", "shadow")
    monkeypatch.setenv("GC_MODEL_NLI_PATH", str(d))
    assert base.active("nli")[0] == "off"


@pytest.mark.parametrize("tier", ["B", "C", "", None])
def test_non_tier_a_training_data_refused(monkeypatch, tmp_path, tier):
    d = _make_model(tmp_path, tier=tier)
    monkeypatch.setenv("GC_MODEL_NLI", "enforce")
    monkeypatch.setenv("GC_MODEL_NLI_PATH", str(d))
    assert base.active("nli") == ("off", None)
    assert "manifest refused" in base.unavailable_reason("nli")


def test_sha_mismatch_refused(monkeypatch, tmp_path):
    d = _make_model(tmp_path, sha="0" * 64)
    monkeypatch.setenv("GC_MODEL_NLI", "enforce")
    monkeypatch.setenv("GC_MODEL_NLI_PATH", str(d))
    assert base.active("nli") == ("off", None)
    assert "sha256" in base.unavailable_reason("nli")


def test_missing_or_bad_manifest_refused(monkeypatch, tmp_path):
    d = _make_model(tmp_path)
    monkeypatch.setenv("GC_MODEL_NLI", "enforce")
    monkeypatch.setenv("GC_MODEL_NLI_PATH", str(d))
    (d / "manifest.json").write_text("[1]")
    assert base.active("nli") == ("off", None)
    base.reset()
    (d / "manifest.json").write_text("{not json")
    assert base.active("nli") == ("off", None)
    base.reset()
    (d / "manifest.json").unlink()
    assert base.active("nli") == ("off", None)


def test_check_manifest_requirements(tmp_path):
    w = tmp_path / "w.onnx"
    w.write_bytes(b"x")
    sha = hashlib.sha256(b"x").hexdigest()
    ok = {"licence": "MIT", "sha256": sha, "training_data": [{"name": "d", "licence": "MIT", "tier": "A"}]}
    base.check_manifest(ok, w)
    for bad in ({**ok, "training_data": []}, {**ok, "licence": ""}, {**ok, "sha256": ""},
                {**ok, "training_data": [{"name": "d", "tier": "A"}]},
                {**ok, "training_data": ["d"]}):
        with pytest.raises(ModelLicenceError):
            base.check_manifest(bad, w)


def test_core_modules_do_not_import_ml_dependencies():
    import subprocess

    code = ("import sys\nfrom app.models import base\nbase.active('nli')\n"
            "bad=[m for m in ('torch','onnxruntime','transformers','datasets','optimum') if m in sys.modules]\n"
            "print(bad)")
    root = Path(__file__).resolve().parent.parent
    out = subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True, text=True)
    assert out.stdout.strip() == "[]", out.stderr


def test_all_flags_off_by_default():
    assert all(base.mode(n) == "off" for n in config.MODEL_NAMES)
