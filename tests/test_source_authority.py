"""Approval-status and source-authority checks (region profiles). Both only add a notice, a refusal
or an unverifiable proposal; neither can turn a refusal or a failed check into an answer."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

os.environ["GROQ_API_KEY"] = ""
os.environ["FORCE_EXTRACTIVE"] = "true"
os.environ["RATE_LIMIT_PER_MINUTE"] = "1000000"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import pipeline, proposal, regions, retrieval  # noqa: E402
from app.schemas import AskResponse, LLMClaim, Notice  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
REGISTER_NAMES = {"US": "FDA NDC Directory", "UK": "dm+d", "EU": "EMA EPAR and national registers", "IN": "CDSCO", "AU": "ARTG",
                  "CA": "Health Canada DPD"}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch, tmp_path):
    monkeypatch.delenv("GC_REGION", raising=False)
    monkeypatch.delenv("GC_SITE_REGIONS", raising=False)
    monkeypatch.setenv("GC_REGISTER_DIR", str(tmp_path / "registers"))
    regions.reset_caches()
    pipeline.clear_answer_cache()
    yield
    regions.reset_caches()
    pipeline.clear_answer_cache()


@pytest.fixture(scope="module", autouse=True)
def _index():
    try:
        retrieval.load_index()
    except FileNotFoundError:
        retrieval.build_index()


def run_in(monkeypatch, code, question, **kw):
    monkeypatch.setenv("GC_REGION", code)
    regions._default.cache_clear()
    return pipeline.run(question, **{"review": False, **kw})


def write_register(tmp_path, code, names, **over):
    folder = tmp_path / "registers"
    folder.mkdir(exist_ok=True)
    data = {"register": REGISTER_NAMES[code], "source": "unit-test list", "version": "test-1", "names": names}
    data.update(over)
    (folder / f"{code.lower()}.json").write_text(json.dumps(data), encoding="utf-8")
    regions.reset_caches()


# --- Register files ---------------------------------------------------------------------------

def test_no_register_file_means_unknown_for_every_region():
    for code in regions.available():
        assert regions.load(code).register() is None
        assert regions.load(code).register_status("caloradine") == "unknown"


@pytest.mark.parametrize("code", ["US", "UK", "EU", "IN", "AU", "CA"])
def test_a_listed_medicine_is_registered_and_an_unlisted_one_is_not(tmp_path, code):
    write_register(tmp_path, code, ["Caloradine", "Orrin"])
    p = regions.load(code)
    assert p.register().version == "test-1"
    assert p.register_status("caloradine") == "registered"
    assert p.register_status("CALORADINE") == "registered"
    assert p.register_status("  Caloradine ") == "registered"
    assert p.register_status("zalortin") == "not_registered"


def test_a_name_with_accents_and_punctuation_is_normalised(tmp_path):
    write_register(tmp_path, "EU", ["Paracetamól", "co-codamol"])
    p = regions.load("EU")
    assert p.register_status("paracetamol") == "registered"
    assert p.register_status("Co Codamol") == "registered"
    assert p.register_status("codamol") == "not_registered"


def test_another_name_of_the_same_ingredient_counts_as_listed(tmp_path):
    write_register(tmp_path, "UK", ["paracetamol", "adrenaline"])
    p = regions.load("UK")
    assert p.register_status("acetaminophen") == "registered"
    assert p.register_status("epinephrine") == "registered"
    assert p.register_status("albuterol") == "not_registered"


def test_a_synonym_never_registers_a_different_ingredient(tmp_path):
    write_register(tmp_path, "UK", ["paracetamol"])
    assert regions.load("UK").register_status("ibuprofen") == "not_registered"


@pytest.mark.parametrize("value", [None, "", "   ", 5, [], {}, "!!!"])
def test_a_missing_or_unreadable_name_is_unknown_never_not_registered(tmp_path, value):
    write_register(tmp_path, "US", ["caloradine"])
    assert regions.load("US").register_status(value) == "unknown"


@pytest.mark.parametrize("data,why", [
    ([], "must be an object"),
    ({"register": "other", "source": "s", "version": "v", "names": ["a"]}, "register must be"),
    ({"register": "FDA NDC Directory", "source": "", "version": "v", "names": ["a"]}, "source"),
    ({"register": "FDA NDC Directory", "source": "s", "version": " ", "names": ["a"]}, "version"),
    ({"register": "FDA NDC Directory", "source": "s", "version": "v", "names": []}, "names"),
    ({"register": "FDA NDC Directory", "source": "s", "version": "v", "names": "a"}, "names"),
    ({"register": "FDA NDC Directory", "source": "s", "version": "v", "names": ["a", 3]}, "names"),
    ({"register": "FDA NDC Directory", "source": "s", "version": "v", "names": ["a", "!!"]}, "names"),
])
def test_register_validation(data, why):
    with pytest.raises(regions.RegionError, match=why):
        regions.parse_register(data, "FDA NDC Directory")


@pytest.mark.parametrize("content", ["not json", "[]", '{"register": "x"}', ""])
def test_an_invalid_register_file_is_ignored_not_trusted(tmp_path, content):
    folder = tmp_path / "registers"
    folder.mkdir()
    (folder / "us.json").write_text(content, encoding="utf-8")
    regions.reset_caches()
    assert regions.load("US").register() is None
    assert regions.load("US").register_status("anything") == "unknown"


def test_a_register_named_for_another_register_is_ignored(tmp_path):
    write_register(tmp_path, "US", ["caloradine"], register="dm+d")
    assert regions.load("US").register() is None


def test_each_region_reads_only_its_own_register(tmp_path):
    write_register(tmp_path, "UK", ["caloradine"])
    assert regions.load("UK").register_status("caloradine") == "registered"
    assert regions.load("US").register_status("caloradine") == "unknown"
    assert regions.load("EU").register_status("caloradine") == "unknown"


def test_the_register_directory_can_be_the_bundled_one(monkeypatch):
    monkeypatch.delenv("GC_REGISTER_DIR")
    assert regions.register_dir() == regions.REGION_DIR / "registers"


def test_available_regions_ignore_register_files(tmp_path):
    write_register(tmp_path, "US", ["a"])
    assert regions.available() == ["AU", "CA", "EU", "IN", "UK", "US"]


# --- Source authority -------------------------------------------------------------------------

@pytest.mark.parametrize("code", ["US", "UK", "EU", "IN", "AU", "CA"])
def test_every_listed_authority_belongs_to_its_own_region(code):
    for label in regions.load(code).source_authority:
        assert regions.authority_region(label) == code, label


def test_no_authority_is_listed_by_two_regions():
    seen = {}
    for code in regions.available():
        for label in regions.load(code).source_authority:
            key = regions._norm_name(label)
            assert key not in seen, (label, seen.get(key), code)
            seen[key] = code


@pytest.mark.parametrize("label", ["mhra smpc", "  MHRA   SmPC ", "MHRA-SmPC", "Mhra, SmPC."])
def test_authority_labels_are_normalised(label):
    assert regions.authority_region(label) == "UK"


@pytest.mark.parametrize("label", [None, "", "Hospital leaflet", "MHRA", 7, [], "FDA", "dm"])
def test_an_unlisted_authority_names_no_region(label):
    assert regions.authority_region(label) is None


def rec(**kw):
    return {"id": "X-1", "title": "T", "topic": "t", "section": "Dosage and Administration", "text": "x", **kw}


@pytest.mark.parametrize("profile,record,foreign", [
    ("UK", rec(), set()),
    ("UK", rec(region="UK"), set()),
    ("UK", rec(region="uk"), set()),
    ("UK", rec(region=" US "), {"US"}),
    ("UK", rec(authority="MHRA SmPC"), set()),
    ("UK", rec(authority="dm+d"), set()),
    ("UK", rec(authority="FDA labeling (DailyMed SPL)"), {"US"}),
    ("UK", rec(authority="EMA SmPC (EPAR)"), {"EU"}),
    ("US", rec(authority="MHRA SmPC"), {"UK"}),
    ("US", rec(authority="USP"), set()),
    ("US", rec(authority="Ph. Eur."), {"EU"}),
    ("EU", rec(authority="FDA labeling (DailyMed SPL)"), {"US"}),
    ("EU", rec(authority="national competent authority SmPC"), set()),
    ("EU", rec(region="UK", authority="EMA SmPC (EPAR)"), {"UK"}),
    ("UK", rec(region="EU", authority="MHRA SmPC"), {"EU"}),
    ("UK", rec(region="US", authority="FDA labeling (DailyMed SPL)"), {"US"}),
    ("UK", rec(authority="a hospital's own leaflet"), set()),
    ("UK", rec(region=""), set()),
    ("UK", rec(region="United Kingdom"), set()),
    ("UK", rec(region=5, authority=None), set()),
    ("UK", {}, set()),
    ("UK", None, set()),
    ("UK", "text", set()),
])
def test_foreign_regions(profile, record, foreign):
    assert regions.load(profile).foreign_regions(record) == foreign


def test_also_accepts_lets_a_profile_take_another_regions_sources(tmp_path, monkeypatch):
    import dataclasses

    uk = dataclasses.replace(regions.load("UK"), also_accepts=("EU",))
    assert uk.foreign_regions(rec(authority="EMA SmPC (EPAR)")) == frozenset()
    assert uk.foreign_regions(rec(authority="FDA labeling (DailyMed SPL)")) == {"US"}


def test_also_accepts_is_validated():
    base = json.loads((regions.REGION_DIR / "uk.json").read_text(encoding="utf-8"))
    for bad in ("EU", ["eu"], [5], ["EUROPE"]):
        with pytest.raises(regions.RegionError, match="also_accepts"):
            regions._validate({**base, "also_accepts": bad}, "uk.json")
    assert regions._validate({**base, "also_accepts": ["EU"]}, "uk.json").also_accepts == ("EU",)


def test_shipped_profiles_have_not_changed_their_meaning():
    for code in ("US", "UK", "EU"):
        assert regions.load(code).also_accepts == ()


# --- Pipeline: source authority ----------------------------------------------------------------

def calo_record():
    return retrieval.record_for("CALO-001")


def test_the_baseline_answers_the_dose_question():
    r = pipeline.run("What is the standard dose of Caloradine?", review=False)
    assert r.decision == "answer" and r.notices == []
    assert all(s.authority == "" and s.region == "" for s in r.sources)


@pytest.mark.parametrize("code,authority,expected", [
    ("US", "EMA SmPC (EPAR)", "refuse"),
    ("US", "MHRA SmPC", "refuse"),
    ("US", "FDA labeling (DailyMed SPL)", "answer"),
    ("UK", "FDA labeling (DailyMed SPL)", "refuse"),
    ("UK", "MHRA SmPC", "answer"),
    ("EU", "MHRA SmPC", "refuse"),
    ("EU", "EMA SmPC (EPAR)", "answer"),
    ("EU", "national competent authority SmPC", "answer"),
])
def test_an_answer_citing_another_regions_source_is_refused(monkeypatch, code, authority, expected):
    rec_ = calo_record()
    monkeypatch.setitem(rec_, "authority", authority)
    r = run_in(monkeypatch, code, "What is the standard dose of Caloradine?", review=False)
    assert r.decision == expected
    if expected == "refuse":
        assert r.reason_code == "source_other_region"
        assert r.outcome == "refused"
        assert r.reason_params["region"] == code
        assert r.reason_params["sources"][0]["id"] == "CALO-001"
        assert authority in r.refused_reason
        assert r.claims and r.explanation.summary


def test_an_explicit_region_on_a_record_counts_even_without_an_authority(monkeypatch):
    monkeypatch.setitem(calo_record(), "region", "EU")
    assert run_in(monkeypatch, "UK", "What is the standard dose of Caloradine?", review=False).reason_code == "source_other_region"
    assert run_in(monkeypatch, "EU", "What is the standard dose of Caloradine?", review=False).decision == "answer"


def test_the_source_cards_carry_the_labels(monkeypatch):
    monkeypatch.setitem(calo_record(), "authority", "FDA labeling (DailyMed SPL)")
    monkeypatch.setitem(calo_record(), "region", "US")
    r = pipeline.run("What is the standard dose of Caloradine?", review=False)
    labelled = [s for s in r.sources if s.id == "CALO-001"]
    assert labelled and labelled[0].authority == "FDA labeling (DailyMed SPL)" and labelled[0].region == "US"


def test_a_foreign_source_that_is_not_cited_does_not_refuse(monkeypatch):
    other = next(r for r in retrieval._view().metadata if r["id"] not in ("CALO-001",))
    monkeypatch.setitem(other, "authority", "MHRA SmPC")
    r = pipeline.run("What is the standard dose of Caloradine?", review=False)
    cited = {sid for c in r.claims for sid in c.source_ids}
    if other["id"] not in cited:
        assert r.decision == "answer"


def test_the_answer_cache_does_not_serve_one_regions_answer_to_another(monkeypatch):
    monkeypatch.setitem(calo_record(), "authority", "MHRA SmPC")
    assert run_in(monkeypatch, "UK", "What is the standard dose of Caloradine?", review=False).decision == "answer"
    assert run_in(monkeypatch, "US", "What is the standard dose of Caloradine?", review=False).decision == "refuse"


def test_a_refusal_is_routed_to_review_like_any_other(monkeypatch):
    monkeypatch.setitem(calo_record(), "authority", "MHRA SmPC")
    r = run_in(monkeypatch, "US", "What is the standard dose of Caloradine?", review=True)
    assert r.decision == "refuse" and r.review.note


def test_foreign_sources_helper_reports_each_source_once(monkeypatch):
    monkeypatch.setitem(calo_record(), "authority", "MHRA SmPC")
    claims = [LLMClaim(text="a", source_ids=["CALO-001", "CALO-001"]), LLMClaim(text="b", source_ids=["CALO-001", "NOPE"])]
    with regions.use(regions.load("US")):
        found = pipeline._foreign_sources(claims, [calo_record()])
    assert found == [{"id": "CALO-001", "authority": "MHRA SmPC", "regions": ["UK"]}]
    with regions.use(regions.load("UK")):
        assert pipeline._foreign_sources(claims, [calo_record()]) == []


# --- Pipeline: approval register ---------------------------------------------------------------

DOSE_Q = "What is the standard dose of Caloradine?"
PROPOSAL_Q = "Is Caloradine 15 mg once daily for 14 days correct?"


def test_the_baseline_proposal_is_checked():
    r = pipeline.run(PROPOSAL_Q, review=False)
    assert r.decision == "answer" and r.proposal_check.status == "match"


@pytest.mark.parametrize("code", ["US", "UK", "EU", "IN", "AU", "CA"])
def test_an_unregistered_medicine_gets_a_notice_and_the_answer_stands(tmp_path, code, monkeypatch):
    base = pipeline.run(DOSE_Q, review=False)
    write_register(tmp_path, code, ["ibuprofen"])
    pipeline.clear_answer_cache()
    r = run_in(monkeypatch, code, DOSE_Q, review=False)
    assert r.decision == base.decision == "answer"
    assert r.answer_text == base.answer_text
    assert [n.code for n in r.notices] == ["not_in_region_register"]
    n = r.notices[0]
    assert n.params == {"drug": "caloradine", "register": REGISTER_NAMES[code], "region": code}
    assert "caloradine" in n.message and REGISTER_NAMES[code] in n.message


@pytest.mark.parametrize("code", ["US", "UK", "EU", "IN", "AU", "CA"])
def test_a_registered_medicine_has_no_notice(tmp_path, code, monkeypatch):
    write_register(tmp_path, code, ["caloradine"])
    r = run_in(monkeypatch, code, DOSE_Q, review=False)
    assert r.decision == "answer" and r.notices == []


def test_without_a_register_nothing_changes(monkeypatch):
    r = pipeline.run(DOSE_Q, review=False)
    assert r.notices == []
    assert run_in(monkeypatch, "UK", DOSE_Q, review=False).notices == []


@pytest.mark.parametrize("code", ["US", "UK", "EU", "IN", "AU", "CA"])
def test_a_proposal_for_an_unregistered_medicine_is_unverifiable(tmp_path, code, monkeypatch):
    write_register(tmp_path, code, ["ibuprofen"])
    r = run_in(monkeypatch, code, PROPOSAL_Q, review=False)
    assert r.decision == "refuse"
    assert r.reason_code == "not_in_region_register"
    assert r.proposal_check.status == "unverifiable"
    dim = next(d for d in r.proposal_check.dimensions if d.code == "not_in_region_register")
    assert dim.name == "drug" and dim.proposed == "caloradine"
    assert REGISTER_NAMES[code] in r.refused_reason
    assert [n.code for n in r.notices] == ["not_in_region_register"]


def test_a_proposal_for_a_registered_medicine_is_unchanged(tmp_path, monkeypatch):
    write_register(tmp_path, "UK", ["caloradine"])
    r = run_in(monkeypatch, "UK", PROPOSAL_Q, review=False)
    assert r.decision == "answer" and r.proposal_check.status == "match"


def test_a_wrong_proposal_for_an_unregistered_medicine_is_still_refused(tmp_path, monkeypatch):
    write_register(tmp_path, "UK", ["ibuprofen"])
    r = run_in(monkeypatch, "UK", "Is Caloradine 50 mg once daily correct?", review=False)
    assert r.decision == "refuse"


def test_the_register_applies_through_a_synonym_in_the_proposal_check(tmp_path):
    write_register(tmp_path, "UK", ["caloradine"])
    out = None
    with regions.use(regions.load("UK")):
        out = proposal.evaluate(PROPOSAL_Q)
    assert out.check.status == "match"


def test_proposal_evaluate_marks_the_dimension(tmp_path):
    write_register(tmp_path, "EU", ["ibuprofen"])
    with regions.use(regions.load("EU")):
        out = proposal.evaluate(PROPOSAL_Q)
    assert out.check.status == "unverifiable" and not out.claims
    assert "register for this region" in out.message


def test_drugs_named_finds_topic_names():
    assert proposal.drugs_named("what is the dose of Caloradine") == ["caloradine"]
    assert proposal.drugs_named("hello there") == []
    assert proposal.drugs_named("") == []


def test_notices_are_part_of_the_response_schema():
    assert AskResponse.model_fields["notices"].default == []
    n = Notice(code="not_in_region_register", message="m", params={"a": 1})
    assert n.model_dump() == {"code": "not_in_region_register", "message": "m", "params": {"a": 1}}
    with pytest.raises(ValueError):
        Notice(code="other", message="m")


def test_the_openapi_file_lists_the_new_fields_and_codes():
    spec = json.loads((ROOT / "openapi" / "v1.json").read_text(encoding="utf-8"))
    text = json.dumps(spec)
    for word in ("source_other_region", "not_in_region_register", "notices"):
        assert word in text


# --- Monotonic: the checks only add refusals, notices and unverifiable proposals -----------------

def _questions():
    cases = json.loads((ROOT / "eval" / "golden.json").read_text(encoding="utf-8"))
    return [c["query"] for c in cases[:120]] + [
        PROPOSAL_Q, "Is Caloradine 30 mg once daily for 14 days correct?", "Is Caloradine 15 mg twice daily correct?"]


@pytest.mark.parametrize("code", ["US", "UK", "EU", "IN", "AU", "CA"])
def test_registers_and_authority_labels_never_loosen_any_decision(tmp_path, monkeypatch, code):
    questions = _questions()
    base = {q: run_in(monkeypatch, code, q, review=False) for q in questions}
    write_register(tmp_path, code, ["ibuprofen", "paracetamol"])
    foreign = {"US": "MHRA SmPC", "UK": "EMA SmPC (EPAR)", "EU": "FDA labeling (DailyMed SPL)", "IN": "MHRA SmPC",
               "AU": "Health Canada DPD", "CA": "TGA Product Information"}[code]
    for r in retrieval._view().metadata[::2]:
        monkeypatch.setitem(r, "authority", foreign)
    pipeline.clear_answer_cache()
    changed = 0
    for q in questions:
        with_checks = run_in(monkeypatch, code, q, review=False)
        before = base[q]
        if before.decision == "refuse":
            assert with_checks.decision == "refuse", q
            assert with_checks.reason_code in {before.reason_code, "source_other_region", "not_in_region_register"}
            continue
        if with_checks.decision == "answer":
            assert with_checks.answer_text == before.answer_text, q
        else:
            changed += 1
            assert with_checks.reason_code in {"source_other_region", "not_in_region_register",
                                               "stated_value_unsupported", "form_unsupported"}, q
    assert changed > 0


def test_refusal_categories_and_translations_exist():
    from app import governance

    for code in ("source_other_region", "not_in_region_register"):
        assert governance.categorise("x", code)
        for locale in ("en", "es"):
            from app import messages

            assert messages.message(f"reason.{code}", locale)
    from app import messages

    assert messages.message("msg.notice.not_in_region_register", "es", drug="d", register="r") == "d no figura en el registro r de esta región."
    assert messages.message("msg.notice.not_in_region_register", "en", drug="d", register="r") == \
        "d is not listed in the r register for this region."
