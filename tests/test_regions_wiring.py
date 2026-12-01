"""Region profiles wired into retrieval, the coverage guard, claim verification, FHIR units and patient
checks: synonyms and units add evidence or refuse, and never loosen anything else."""

from __future__ import annotations

import dataclasses
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

os.environ["GROQ_API_KEY"] = ""
os.environ["FORCE_EXTRACTIVE"] = "true"
os.environ["RATE_LIMIT_PER_MINUTE"] = "1000000"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import fhir, guards_output, patient_checks, pipeline, regions, retrieval, verify  # noqa: E402
from app.schemas import Claim, PatientContext  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RECENT = (datetime.now(timezone.utc) - timedelta(days=3)).isoformat()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("GC_REGION", raising=False)
    monkeypatch.delenv("GC_SITE_REGIONS", raising=False)
    regions.reset_caches()
    yield
    regions.reset_caches()


@pytest.fixture(scope="module", autouse=True)
def _index():
    try:
        retrieval.load_index()
    except FileNotFoundError:
        retrieval.build_index()


def no_synonyms(code="UK"):
    base = regions.load(code)
    return dataclasses.replace(base, synonyms=regions.Synonyms({}, {}), preferred_names={})


def record(rid, title, text):
    return {"id": rid, "title": title, "topic": title.lower(), "section": "Dosage and Administration", "text": text}


PARA = record("PARA-1", "Paracetamol", "Paracetamol 500 mg is taken every 6 hours for adults. Do not exceed 4 g in 24 hours.")
ACET = record("ACET-1", "Acetaminophen", "Acetaminophen 500 mg is taken every 6 hours for adults. Do not exceed 4 g in 24 hours.")


# --- Retrieval ----------------------------------------------------------------------------------

def test_a_question_without_a_listed_name_searches_exactly_once(monkeypatch):
    calls = []
    monkeypatch.setattr(retrieval, "_search", lambda q, k=None, h=None: calls.append(q) or [(PARA, 0.7)])
    with regions.use(regions.load("UK")):
        assert retrieval.search("What is the dose of Caloradine?") == [(PARA, 0.7)]
    assert calls == ["What is the dose of Caloradine?"]


def test_acetaminophen_questions_retrieve_paracetamol_sources_under_uk(monkeypatch):
    def fake(q, k=None, h=None):
        words = set(q.lower().split())
        return [(PARA, 0.62)] if "paracetamol" in words else [(record("OTHER-1", "Other", "Other text"), 0.2)]

    monkeypatch.setattr(retrieval, "_search", fake)
    with regions.use(regions.load("UK")):
        hits = retrieval.search("What is the usual acetaminophen dose?", k=3)
    assert hits[0][0]["id"] == "PARA-1" and hits[0][1] == 0.62
    assert {h[0]["id"] for h in hits} == {"PARA-1", "OTHER-1"}
    with regions.use(no_synonyms()):
        only = retrieval.search("What is the usual acetaminophen dose?", k=3)
    assert [h[0]["id"] for h in only] == ["OTHER-1"]


def test_the_merge_keeps_the_best_score_per_record_and_at_most_k(monkeypatch):
    def fake(q, k=None, h=None):
        if "paracetamol" in q.split():
            return [(PARA, 0.9), (ACET, 0.3)]
        return [(ACET, 0.5), (record("X-1", "x", "x"), 0.4), (record("X-2", "x", "x"), 0.1)]

    monkeypatch.setattr(retrieval, "_search", fake)
    with regions.use(regions.load("UK")):
        hits = retrieval.search("acetaminophen", k=2)
    assert [(h[0]["id"], h[1]) for h in hits] == [("PARA-1", 0.9), ("ACET-1", 0.5)]


def test_expansion_never_lowers_the_score_of_an_original_hit(monkeypatch):
    base = [(PARA, 0.55), (ACET, 0.41)]
    monkeypatch.setattr(retrieval, "_search", lambda q, k=None, h=None: base if "paracetamol" not in q.split() else [(PARA, 0.2)])
    with regions.use(regions.load("UK")):
        hits = dict((h[0]["id"], h[1]) for h in retrieval.search("acetaminophen dose", k=5))
    assert hits["PARA-1"] == 0.55 and hits["ACET-1"] == 0.41


def test_real_index_questions_without_synonyms_are_unchanged():
    for q in ["What is the dose of Caloradine?", "How is Leslusas Deficiency monitored?", "Veltris syndrome management"]:
        expected = retrieval._search(q)
        with regions.use(regions.load("UK")):
            got = retrieval.search(q)
        assert [(r["id"], s) for r, s in got] == [(r["id"], s) for r, s in expected]


def test_real_index_synonym_question_returns_at_least_the_original_hits():
    q = "Is acetaminophen safe in pregnancy?"
    original = retrieval._search(q)
    with regions.use(regions.load("UK")):
        got = retrieval.search(q)
    best_original = {r["id"]: s for r, s in original}
    got_scores = {r["id"]: s for r, s in got}
    for rid, score in best_original.items():
        if rid in got_scores:
            assert got_scores[rid] >= score


# --- Coverage guard -----------------------------------------------------------------------------

@pytest.mark.parametrize("code", ["US", "UK", "EU", "IN", "AU", "CA"])
def test_covered_accepts_the_same_ingredient_under_another_name(code):
    with regions.use(regions.load(code)):
        assert guards_output._covered("acetaminophen", {"paracetamol", "dose"})
        assert guards_output._covered("paracetamol", {"acetaminophen"})
        assert guards_output._covered("epinephrine", {"adrenaline"})
        assert guards_output._covered("albuterol", {"salbutamol", "inhaler"})
        assert guards_output._covered("cyclosporin", {"ciclosporin"})


@pytest.mark.parametrize("code", ["US", "UK", "EU", "IN", "AU", "CA"])
@pytest.mark.parametrize("term,vocab", [
    ("carbimazole", {"thiamazole", "methimazole"}), ("amfetamine", {"dexamfetamine"}), ("dexamfetamine", {"amfetamine"}),
    ("adrenaline", {"noradrenaline"}), ("methylergometrine", {"ergometrine"}), ("hydrochloride", {"sulfate", "sulphate"}),
    ("acetaminophen", {"ibuprofen", "dose"}), ("acetaminophen", set()), ("paracetamol", {"acetaminophe"}),
    ("sulfate", {"hydrochloride"}), ("niacin", {"nicotinamide", "niacinamide"}), ("zzzz", {"paracetamol"}),
])
def test_covered_never_crosses_ingredients_or_salts(code, term, vocab):
    with regions.use(regions.load(code)):
        assert not guards_output._covered(term, vocab)


def test_a_profile_without_synonyms_behaves_as_before():
    with regions.use(no_synonyms()):
        assert not guards_output._covered("acetaminophen", {"paracetamol", "dose"})


def test_coverage_report_finds_the_regional_name_in_the_source():
    sources = [PARA]
    with regions.use(regions.load("UK")):
        report = guards_output.coverage_report("What is the acetaminophen dose?", sources)
    assert "acetaminophen" not in report["uncovered"] and "acetaminophen" in report["covered"]
    with regions.use(no_synonyms()):
        report = guards_output.coverage_report("What is the acetaminophen dose?", sources)
    assert "acetaminophen" in report["uncovered"]


def test_coverage_still_refuses_a_different_medicine():
    with regions.use(regions.load("UK")):
        report = guards_output.coverage_report("What is the ibuprofen dose?", [PARA])
    assert "ibuprofen" in report["uncovered"]
    with regions.use(regions.load("UK")):
        report = guards_output.coverage_report("What is the carbimazole dose?", [record("T-1", "Thiamazole", "Thiamazole 10 mg daily.")])
    assert "carbimazole" in report["uncovered"]


# --- Claim verification ---------------------------------------------------------------------------

def status(text, source, profile=None):
    ctx = regions.use(profile) if profile else regions.use(regions.load("UK"))
    with ctx:
        a = verify.assess(text, [source], None)
    return None if a is None else a.status


def test_a_claim_in_the_other_name_is_supported_by_the_same_ingredient():
    assert status("Acetaminophen 500 mg is taken every 6 hours for adults.", PARA) == "supported"
    assert status("Paracetamol 500 mg is taken every 6 hours for adults.", ACET) == "supported"
    assert status("Paracetamol 500 mg is taken every 6 hours for adults.", ACET, regions.load("US")) == "supported"
    assert status("Acetaminophen 500 mg is taken every 6 hours for adults.", PARA, no_synonyms()) != "supported"


@pytest.mark.parametrize("claim,why", [
    ("Acetaminophen 1000 mg is taken every 6 hours for adults.", "wrong dose"),
    ("Acetaminophen 500 mg is taken every 4 hours for adults.", "wrong interval"),
    ("Acetaminophen 500 mcg is taken every 6 hours for adults.", "wrong unit"),
    ("Do not take acetaminophen 500 mg every 6 hours for adults.", "negation added"),
    ("Acetaminophen 500 mg is taken every 6 hours for children.", "population swap"),
    ("Acetaminophen 500 mg is taken every 6 hours for adults. Exceed 4 g in 24 hours.", "negation dropped"),
    ("Ibuprofen 500 mg is taken every 6 hours for adults.", "different drug"),
    ("Carbimazole 500 mg is taken every 6 hours for adults.", "different drug in the same class"),
    ("Acetaminophen sulfate 500 mg is taken every 6 hours for adults.", "salt not in the source"),
])
def test_synonyms_never_rescue_a_claim_that_is_wrong_for_another_reason(claim, why):
    assert status(claim, PARA) != "supported", why


def test_a_different_ingredient_is_not_supported_by_a_synonym_of_another():
    thia = record("T-1", "Thiamazole", "Thiamazole 10 mg is taken once daily for adults.")
    assert status("Carbimazole 10 mg is taken once daily for adults.", thia) != "supported"
    assert status("Methimazole 10 mg is taken once daily for adults.", thia) == "supported"
    am = record("A-1", "Amfetamine", "Amfetamine 10 mg is taken once daily for adults.")
    assert status("Dexamfetamine 10 mg is taken once daily for adults.", am) != "supported"


def test_verify_results_are_identical_with_and_without_synonyms_when_names_match():
    cases = json.loads((ROOT / "eval" / "verify_cases.json").read_text())["cases"][::25]
    assert len(cases) > 100
    for c in cases:
        question, answer = c["question"], c["answer"]
        outs = []
        for profile in (regions.load("UK"), no_synonyms("UK"), regions.load("US"), regions.load("EU")):
            with regions.use(profile):
                try:
                    response, _ = verify.verify(question, answer, c.get("sources"), None)
                except verify.SourceNotFound:
                    outs.append("not-found")
                    continue
            outs.append((response.decision, response.reason_code,
                         [(v.grounded, tuple(v.issues)) for v in response.claims]))
        assert outs[0] == outs[1] == outs[2] == outs[3], (c["id"], outs)


# --- FHIR units -------------------------------------------------------------------------------------

def obs(loinc, value, unit, **extra):
    q = {"value": value}
    if unit is not None:
        q["unit"] = unit
    return {"resourceType": "Observation", "id": loinc, "status": "final", "effectiveDateTime": RECENT,
            "code": {"coding": [{"system": fhir.LOINC, "code": loinc}]}, "valueQuantity": {**q, **extra}}


def creatinine_of(value, unit, **extra):
    loaded = fhir.map_patient({"resourceType": "Patient", "birthDate": "1960-01-01"}, [obs("2160-0", value, unit, **extra)],
                              [], [], [], {})
    return loaded.context.creatinine_umol_l, loaded


@pytest.mark.parametrize("value,unit,expected", [
    (1.0, "mg/dL", 88.4), (1.2, "mg/dL", 106.1), (2.0, "mg/dl", 176.8), (0.9, "MG/DL", 79.6), (1.4, "mg/dL", 123.8),
    (106, "umol/L", 106.0), (106, "µmol/L", 106.0), (106, "μmol/L", 106.0), (106, "micromol/L", 106.0),
    (0.106, "mmol/L", 106.0), (88.4, "umol/l", 88.4),
])
def test_fhir_creatinine_units_are_converted_exactly(value, unit, expected):
    got, _ = creatinine_of(value, unit)
    assert got == pytest.approx(expected, abs=0.051)


@pytest.mark.parametrize("unit", [None, "", " ", "mg/L", "mg", "ng/mL", "%", "mmol", "umol", "g/dL", "mg/100g", "unknown"])
def test_fhir_creatinine_without_a_usable_unit_is_left_out_with_a_warning(unit):
    got, loaded = creatinine_of(1.2, unit)
    assert got is None
    assert any("creatinine" in w and "can't convert" in w for w in loaded.warnings)


def test_fhir_prefers_code_over_unit_text():
    got, _ = creatinine_of(1.0, "milligram per deciliter", code="mg/dL")
    assert got == pytest.approx(88.4, abs=0.1)
    got, _ = creatinine_of(1.0, "mg/dL", code="mg/L")
    assert got is None


def test_other_fhir_quantities_are_unchanged():
    loaded = fhir.map_patient({"resourceType": "Patient"}, [obs("29463-7", 154, "[lb_av]"), obs("2823-3", 5.8, "mmol/L")],
                              [], [], [], {})
    assert loaded.context.weight_kg == pytest.approx(69.9, abs=0.1)


def claim(text):
    return Claim(text=text, source_ids=["X-1"], grounded=True, grounding_score=0.9)


def codes(query, **patient):
    result = patient_checks.review(query, [claim("Caloradine 10 mg once daily.")], PatientContext(**patient))
    return {f.code: f.severity for f in result.findings}, result


def test_a_creatinine_without_a_unit_leads_to_a_missing_data_block():
    base = dict(age_years=60, sex="female", weight_kg=70)
    _, loaded = creatinine_of(1.2, None)
    patient = loaded.context.model_dump(exclude_none=True)
    patient.update({k: v for k, v in base.items() if k not in patient})
    found, result = codes("What dose of Caloradine should I give?", **patient)
    assert any(f.severity == "block" and "kidney" in f.message.lower() for f in result.findings), found
    assert "creatinine_clearance" not in result.derived


def test_the_same_creatinine_with_a_unit_gives_a_clearance():
    _, loaded = creatinine_of(1.2, "mg/dL")
    patient = {**loaded.context.model_dump(exclude_none=True), "age_years": 60, "sex": "female", "weight_kg": 70}
    found, result = codes("What dose of Caloradine should I give?", **patient)
    assert result.derived["creatinine_clearance"] > 0
    assert not any("kidney function (eGFR" in f.message for f in result.findings)


def test_creatinine_is_displayed_in_the_profile_unit():
    patient = dict(age_years=60, sex="female", weight_kg=70, creatinine_umol_l=106.0)
    with regions.use(regions.load("UK")):
        _, uk = codes("What dose of Caloradine should I give?", **patient)
    with regions.use(regions.load("US")):
        _, us = codes("What dose of Caloradine should I give?", **patient)
    assert uk.derived["creatinine_display"] == {"value": 106.0, "unit": "umol/L"}
    assert us.derived["creatinine_display"]["unit"] == "mg/dL"
    assert us.derived["creatinine_display"]["value"] == pytest.approx(1.2, abs=0.01)
    assert uk.derived["creatinine_clearance"] == us.derived["creatinine_clearance"]


def test_findings_do_not_depend_on_the_region():
    patient = dict(age_years=80, sex="male", weight_kg=55, creatinine_umol_l=230.0)
    outs = []
    for code in ("US", "UK", "EU"):
        with regions.use(regions.load(code)):
            found, result = codes("What dose of Caloradine should I give?", **patient)
        outs.append((found, result.derived["creatinine_clearance"]))
    assert outs[0] == outs[1] == outs[2]


# --- Pipeline --------------------------------------------------------------------------------------------

def test_the_answer_cache_key_names_the_region(monkeypatch):
    cfg = pipeline.Settings()
    keys = {}
    for code in ("US", "UK", "EU"):
        monkeypatch.setenv("GC_REGION", code)
        keys[code] = pipeline._cache_key("What is the dose of Caloradine?", cfg)
    assert len(set(keys.values())) == 3


def test_region_for_a_question_follows_the_site_mapping(monkeypatch):
    assert pipeline._region(None).code == "US"
    monkeypatch.setenv("GC_REGION", "UK")
    assert pipeline._region(None).code == "UK" and pipeline._region(123).code == "UK"


def test_answers_are_the_same_in_every_region_for_questions_without_regional_names(monkeypatch):
    cases = json.loads((ROOT / "eval" / "golden.json").read_text())[::40]
    assert len(cases) > 40
    results = {}
    for code in ("US", "UK", "EU"):
        monkeypatch.setenv("GC_REGION", code)
        out = []
        for c in cases:
            r = pipeline.run(c["query"], review=False)
            out.append((r.decision, r.answer_text))
        results[code] = out
    assert results["US"] == results["UK"] == results["EU"]
    expected = ["answer" if c["expect"] == "answer" else "refuse" for c in cases]
    assert [d for d, _ in results["UK"]] == expected


def test_a_regional_name_never_turns_a_refusal_into_an_answer_for_an_unknown_medicine(monkeypatch):
    monkeypatch.setenv("GC_REGION", "UK")
    for q in ["What is the dose of acetaminophen?", "Is paracetamol safe in pregnancy?", "How much salbutamol should a child take?"]:
        r = pipeline.run(q, review=False)
        assert r.decision == "refuse", q
