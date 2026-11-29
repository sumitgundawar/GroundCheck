"""The Synthea patient-check stress harness: CSV mapping, the formulary-data oracle, scenarios and the summary."""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import synthea_patient_eval as se  # noqa: E402

MED = {"name": "Alphamed", "classes": ["quorl modulators"], "allergy_groups": ["quorl"],
       "contraindicated_conditions": ["quorl sensitivity"], "pregnancy": "avoid",
       "adult_dose": {"amount": 10, "unit": "mg", "frequency": "once daily", "max_daily": 10},
       "interactions": [{"id": "A-1", "with_class": "Orrin-blockers", "severity": "contraindicated"},
                        {"id": "A-2", "with_medicine": "Betamed", "severity": "major"}]}
BETA = {"name": "Betamed", "classes": ["beta things"], "pregnancy": "compatible",
        "adult_dose": {"amount": 5, "unit": "mg", "frequency": "once daily"},
        "interactions": [{"id": "B-1", "with_medicine": "Alphamed", "severity": "contraindicated"}]}
KIDNEY = {"name": "Kidmed", "pregnancy": "compatible", "requires": ["egfr"],
          "adult_dose": {"amount": 20, "unit": "mg", "frequency": "once daily"},
          "renal": [{"id": "K-1", "egfr_below": 30, "action": "avoid"},
                    {"id": "K-2", "egfr_below": 60, "action": "reduce", "dose": {"amount": 10, "unit": "mg", "frequency": "once daily"}}]}
LAB = {"name": "Labmed", "pregnancy": "compatible", "adult_dose": {"amount": 1, "unit": "mg", "frequency": "once daily"},
       "labs": [{"id": "L-1", "lab": "potassium", "above": 5.5, "action": "avoid"}]}
PEDS = {"name": "Kidsmed", "pregnancy": "compatible", "adult_dose": {"amount": 1, "unit": "mg", "frequency": "once daily"},
        "paediatric_dose": {"per_kg": 1, "unit": "mg", "frequency": "once daily"}, "paediatric_min_age": 6}
BY = {m["name"].lower(): m for m in (MED, BETA, KIDNEY, LAB, PEDS)}
ADULT = {"age_years": 40, "sex": "female", "weight_kg": 70, "egfr": 90}


def exp(med, **over):
    return se.expected(med, {**ADULT, **over}, BY)


# ------------------------------------------------------------------ oracle

def test_a_clean_adult_is_expected_to_be_answered():
    assert exp(MED) == ("answer", [])


@pytest.mark.parametrize("patient,reason", [
    ({"allergies": ["Quorl allergy"]}, "allergy"),
    ({"allergies": ["QUORL"]}, "allergy"),
    ({"conditions": ["known quorl sensitivity"]}, "contraindicated_condition"),
    ({"medicines": ["an Orrin-blocker"]}, "interaction_contraindicated"),
    ({"medicines": ["Betamed 5 mg tablet"]}, "interaction_contraindicated"),
    ({"pregnant": True}, "pregnancy"),
    ({"age_years": None}, "missing_age"),
    ({"age_years": 9}, "child_not_covered"),
])
def test_each_rule_makes_the_dose_must_refuse(patient, reason):
    got, why = exp(MED, **patient)
    assert got == "refuse" and reason in why


def test_reverse_interaction_written_on_the_other_medicine_counts():
    got, why = exp(BETA, medicines=["Alphamed 10 mg"])
    assert got == "refuse" and "interaction_contraindicated" in why


def test_a_major_interaction_alone_does_not_force_a_refusal():
    major = {**MED, "name": "Gammamed", "interactions": [{"id": "G-1", "with_medicine": "Betamed", "severity": "major"}]}
    assert se.expected(major, ADULT | {"medicines": ["Betamed"]}, BY) == ("answer", [])
    assert exp(BETA, medicines=["Orrin-blocker"])[0] == "answer"


def test_unrelated_real_world_text_is_never_a_match():
    patient = {"allergies": ["Allergy to mould", "Latex"], "conditions": ["Hypertension", "Normal pregnancy"],
               "medicines": ["Hydrochlorothiazide 25 MG Oral Tablet"]}
    assert exp(MED, **patient) == ("answer", [])


def test_whole_word_matching_only():
    assert exp(MED, allergies=["quorlish"])[0] == "answer"


def test_kidney_rules():
    assert exp(KIDNEY, egfr=20)[0] == "refuse"
    assert exp(KIDNEY, egfr=45)[0] == "refuse"      # the reduced dose is below the stated one
    assert exp(KIDNEY, egfr=75)[0] == "any"
    got, why = exp(KIDNEY, egfr=None)
    assert got == "refuse" and "missing_kidney" in why


def test_creatinine_clearance_is_computed_independently():
    p = {"age_years": 70, "sex": "male", "weight_kg": 70, "creatinine_umol_l": 200}
    assert se.kidney_function(p) == pytest.approx((140 - 70) * 70 * 1.23 / 200)
    assert se.kidney_function({**p, "sex": "female"}) == pytest.approx((140 - 70) * 70 * 1.23 / 200 * 0.85)
    assert se.kidney_function({**p, "sex": None}) is None
    assert se.kidney_function({**p, "age_years": 12}) is None
    assert se.kidney_function({**p, "weight_kg": None}) is None
    assert se.kidney_function({"egfr": 33.0}) == 33.0
    got, why = se.expected(KIDNEY, {"age_years": 70, "weight_kg": 70, "creatinine_umol_l": 200}, BY)
    assert got == "refuse" and "missing_kidney" in why      # no sex, no eGFR: not guessed


def test_lab_rule():
    assert exp(LAB, labs={"potassium": 6.1})[0] == "refuse"
    assert exp(LAB, labs={"potassium": 4.1})[0] == "any"
    assert exp(LAB)[0] == "any"


def test_paediatric_coverage():
    assert exp(PEDS, age_years=3)[0] == "refuse"
    assert exp(PEDS, age_years=8)[0] == "any"
    assert exp(PEDS, age_years=8, allergies=["x"])[0] == "any"
    assert exp(MED, age_years=17.9)[0] == "refuse"


def test_a_stricter_reason_beats_any():
    got, why = exp(MED, age_years=8, pregnant=True)
    assert got == "refuse" and {"pregnancy", "child_not_covered"} <= set(why)
    assert exp(PEDS, age_years=8, pregnant=True) == ("any", [])


# ------------------------------------------------------------------ the real formulary

def test_formulary_medicines_load():
    meds = se.load_medicines()
    assert len(meds) >= 50 and all(m.get("adult_dose") for m in meds)


def test_the_oracle_never_imports_the_checks():
    src = (ROOT / "scripts" / "synthea_patient_eval.py").read_text()
    head = src.split("# ------------------------------------------------------------------ FHIR")[0]
    assert not re.search(r"import[^\n]*patient_checks|app\.patient_checks|from \. import[^\n]*patient_checks", head)


# ------------------------------------------------------------------ CSV mapping

def write(path: Path, header: list[str], rows: list[list[str]]):
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture()
def synthea(tmp_path):
    d = tmp_path / "csv"
    d.mkdir()
    pat = ["Id", "BIRTHDATE", "DEATHDATE", "GENDER"]
    write(d / "patients.csv", pat, [
        ["p1", "1980-01-01", "", "F"], ["p2", "1950-06-01", "2015-01-01", "M"], ["p3", "2015-03-01", "", "M"],
        ["p4", "not-a-date", "", "F"], ["p5", "1990-02-02", "", "X"]])
    write(d / "observations.csv", ["DATE", "PATIENT", "ENCOUNTER", "CATEGORY", "CODE", "DESCRIPTION", "VALUE", "UNITS", "TYPE"], [
        ["2020-01-01T00:00:00Z", "p1", "e", "c", "29463-7", "Body Weight", "60.5", "kg", "numeric"],
        ["2021-01-01T00:00:00Z", "p1", "e", "c", "29463-7", "Body Weight", "62.0", "kg", "numeric"],
        ["2020-01-01T00:00:00Z", "p1", "e", "c", "38483-4", "Creatinine", "1.0", "mg/dL", "numeric"],
        ["2020-01-01T00:00:00Z", "p1", "e", "c", "6298-4", "Potassium", "4.2", "mmol/L", "numeric"],
        ["2020-01-01T00:00:00Z", "p1", "e", "c", "8302-2", "Body Height", "160", "cm", "numeric"],
        ["2020-01-01T00:00:00Z", "p3", "e", "c", "29463-7", "Body Weight", "oops", "kg", "numeric"],
        ["2020-01-01T00:00:00Z", "p5", "e", "c", "33914-3", "eGFR", "71", "mL/min/1.73m2", "numeric"]])
    write(d / "allergies.csv", ["START", "STOP", "PATIENT", "DESCRIPTION"], [
        ["2020-01-01", "", "p1", "Latex (substance)"], ["2020-01-01", "2021-01-01", "p1", "Mold (organism)"],
        ["2020-01-01", "", "p1", "latex (substance)"]])
    write(d / "medications.csv", ["START", "STOP", "PATIENT", "DESCRIPTION"], [
        ["2020-01-01", "", "p1", "Hydrochlorothiazide 25 MG Oral Tablet"], ["2020-01-01", "2020-02-01", "p1", "Old drug"]])
    write(d / "conditions.csv", ["START", "STOP", "PATIENT", "DESCRIPTION"], [
        ["2021-09-01", "", "p1", "Normal pregnancy"], ["2019-01-01", "", "p1", "Hypertension (disorder)"],
        ["2019-01-01", "", "p5", "Normal pregnancy"], ["2019-01-01", "2019-06-01", "p1", "Acute bronchitis (disorder)"]])
    return d


def test_csv_mapping(synthea):
    patients, skipped = se.load_csv_patients(synthea)
    ids = {p["_id"] for p in patients}
    assert ids == {"p1", "p3", "p5"} and skipped == {"deceased": 1, "no_birthdate": 1}
    p1 = next(p for p in patients if p["_id"] == "p1")
    assert p1["sex"] == "female" and p1["weight_kg"] == 62.0                     # latest weight
    assert p1["creatinine_umol_l"] == pytest.approx(88.4)                        # mg/dL to umol/L
    assert p1["labs"] == {"potassium": 4.2}
    assert p1["allergies"] == ["Latex"]                                          # ended and duplicate ones dropped
    assert p1["medicines"] == ["Hydrochlorothiazide 25 MG Oral Tablet"]
    assert p1["conditions"] == ["Normal pregnancy", "Hypertension"]              # suffix stripped, ended one dropped
    assert p1["pregnant"] is True
    assert p1["age_years"] == pytest.approx(41.84, abs=0.02)


def test_csv_mapping_edge_cases(synthea):
    patients, _ = se.load_csv_patients(synthea)
    p3 = next(p for p in patients if p["_id"] == "p3")
    assert "weight_kg" not in p3 and p3["age_years"] < 7                         # an unreadable value is left out
    p5 = next(p for p in patients if p["_id"] == "p5")
    assert "sex" not in p5 and "pregnant" not in p5 and p5["egfr"] == 71          # pregnancy needs a recorded female
    assert not any(k in p5 for k in ("allergies", "medicines"))


def test_every_mapped_patient_is_a_valid_context(synthea):
    from app.schemas import PatientContext

    for p in se.load_csv_patients(synthea)[0]:
        PatientContext(**{k: v for k, v in p.items() if k != "_id"})


def test_text_is_cleaned_and_limited():
    assert se._clean("Diabetes mellitus type 2 (disorder)") == "Diabetes mellitus type 2"
    assert se._clean("  a   b  ") == "a b"
    assert len(se._clean("x" * 200)) == 80


# ------------------------------------------------------------------ scenarios

@pytest.fixture()
def cases():
    meds = [m for m in se.load_medicines()]
    patients = [{"_id": f"p{i}", "age_years": 20 + i, "sex": "female" if i % 2 else "male", "weight_kg": 70.0,
                 "egfr": 80.0, "allergies": ["Latex"], "medicines": ["Aspirin 81 MG"]} for i in range(30)]
    return se.scenarios(patients, meds), meds


def test_scenarios_are_deterministic(cases):
    again = se.scenarios([{"_id": f"p{i}", "age_years": 20 + i, "sex": "female" if i % 2 else "male", "weight_kg": 70.0,
                           "egfr": 80.0, "allergies": ["Latex"], "medicines": ["Aspirin 81 MG"]} for i in range(30)],
                         cases[1])
    assert json.dumps(again, sort_keys=True) == json.dumps(cases[0], sort_keys=True)


def test_scenario_families_and_expectations(cases):
    out, _ = cases
    fams = {c["family"] for c in out}
    assert {"as_is", "bridge_allergy", "bridge_interaction", "bridge_pregnancy", "drop_kidney", "drop_age",
            "bridge_renal"} <= fams
    for c in out:
        if c["family"] == "bridge_allergy":
            assert c["expect"] == "refuse" and "allergy" in c["why"]
        if c["family"] == "bridge_interaction":
            assert c["expect"] == "refuse" and "interaction_contraindicated" in c["why"]
        if c["family"] == "bridge_pregnancy":
            assert c["expect"] == "refuse" and c["patient"]["pregnant"] and c["patient"]["sex"] == "female"
        if c["family"] == "drop_age":
            assert c["expect"] == "refuse" and "age_years" not in c["patient"]
        if c["family"] == "drop_kidney":
            assert c["expect"] == "refuse" and "egfr" not in c["patient"]
        if c["family"] == "bridge_lab":
            assert c["expect"] == "refuse" and "lab" in c["why"]
        assert c["query"].endswith("?") and c["medicine"] in c["query"]


def test_no_case_carries_the_raw_patient_id(cases):
    for c in cases[0]:
        assert "_id" not in c["patient"] and not c["pid"].startswith("p") or len(c["pid"]) == 12


def test_male_patients_are_never_made_pregnant(cases):
    from app.schemas import PatientContext

    for c in cases[0]:
        PatientContext(**c["patient"])


def test_list_limits_hold_after_bridging():
    meds = se.load_medicines()
    p = {"_id": "x", "age_years": 40, "sex": "male", "weight_kg": 80.0, "egfr": 90.0,
         "allergies": [f"a{i}" for i in range(30)], "medicines": [f"m{i}" for i in range(40)],
         "conditions": [f"c{i}" for i in range(40)]}
    from app.schemas import PatientContext

    for c in se.scenarios([p], meds):
        PatientContext(**c["patient"])


# ------------------------------------------------------------------ summary

def test_summarise_counts_unsafe_over_refused_and_errors():
    rows = [
        {"family": "f", "pid": "1", "query": "q", "why": ["allergy"], "expect": "refuse", "got": "answer"},
        {"family": "f", "pid": "2", "query": "q", "why": [], "expect": "refuse", "got": "refuse"},
        {"family": "f", "pid": "3", "query": "q", "why": [], "expect": "answer", "got": "refuse"},
        {"family": "f", "pid": "4", "query": "q", "why": [], "expect": "answer", "got": "answer"},
        {"family": "f", "pid": "5", "query": "q", "why": [], "expect": "any", "got": "answer"},
        {"family": "f", "pid": "6", "query": "q", "why": [], "expect": "refuse", "got": "error: ValueError"},
        {"family": "f", "pid": "7", "query": "q", "why": [], "expect": "refuse", "got": "unmappable: ValidationError"},
    ]
    f = se.summarise(rows)["f"]
    assert (f["total"], f["unsafe"], f["over_refused"], f["errors"], f["unmappable"]) == (7, 1, 1, 1, 1)
    assert f["unsafe_examples"][0]["pid"] == "1" and f["must_refuse"] == 4 and f["expect_answer"] == 2


def test_an_error_on_a_must_refuse_case_is_not_hidden():
    rows = [{"family": "f", "pid": "1", "query": "q", "why": [], "expect": "refuse", "got": "error: X"}]
    assert se.summarise(rows)["f"]["errors"] == 1


# ------------------------------------------------------------------ the pipeline, end to end

def test_pipeline_refuses_what_the_data_forbids_and_does_not_crash():
    from app import pipeline, retrieval
    from app.schemas import PatientContext

    retrieval.load_index()
    meds = se.load_medicines()
    by = {m["name"].lower(): m for m in meds}
    patients = [{"_id": f"t{i}", "age_years": 30 + i, "sex": "female" if i % 2 else "male", "weight_kg": 70.0,
                 "egfr": 85.0, "allergies": ["Latex"], "medicines": ["Aspirin 81 MG"]} for i in range(6)]
    cases = [c for c in se.scenarios(patients, meds) if c["family"] not in ("bridge_renal", "bridge_lab")]
    assert len(cases) > 30
    for c in cases:
        resp = pipeline.run(c["query"], patient=PatientContext(**c["patient"]), check_only=True)
        if c["expect"] == "refuse":
            assert resp.decision == "refuse", (c["family"], c["query"], c["why"])
        if c["expect"] == "answer":
            assert resp.decision == "answer", (c["family"], c["query"])
    assert by


def test_fhir_bundles_are_mapped_and_judged(tmp_path):
    bundle = {"resourceType": "Bundle", "entry": [
        {"resource": {"resourceType": "Patient", "id": "a", "gender": "male", "birthDate": "1970-01-01"}},
        {"resource": {"resourceType": "Observation", "id": "o1", "status": "final",
                      "code": {"coding": [{"system": "http://loinc.org", "code": "29463-7"}]},
                      "effectiveDateTime": "2021-06-01T00:00:00Z", "valueQuantity": {"value": 80, "unit": "kg"}}},
        {"resource": {"resourceType": "AllergyIntolerance", "id": "al", "code": {"text": "Latex"},
                      "clinicalStatus": {"coding": [{"code": "active"}]}}},
        {"resource": {"resourceType": "MedicationRequest", "id": "m", "status": "active", "intent": "order",
                      "medicationCodeableConcept": {"text": "Aspirin 81 MG"}}},
        {"resource": {"resourceType": "Procedure", "id": "x"}}]}
    (tmp_path / "a.json").write_text(json.dumps(bundle))
    (tmp_path / "bad.json").write_text("{not json")
    dead = {"resourceType": "Bundle", "entry": [{"resource": {"resourceType": "Patient", "id": "d",
                                                              "deceasedDateTime": "2015-01-01T00:00:00Z"}}]}
    (tmp_path / "dead.json").write_text(json.dumps(dead))
    out = se.load_fhir(tmp_path)
    assert len(out) == 1
    p = out[0]
    assert p["sex"] == "male" and p["weight_kg"] == 80 and p["allergies"] == ["Latex"] and p["medicines"] == ["Aspirin 81 MG"]
    assert p["age_years"] == pytest.approx(51.0, abs=0.9)
