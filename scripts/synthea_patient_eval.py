"""Patient-check stress test on Synthea patients (T14).

    python scripts/synthea_patient_eval.py --csv-dir data/datasets/synthea/csv2021/csv --fhir-dir data/datasets/synthea/fhir

Synthea (Apache-2.0, https://github.com/synthetichealth/synthea) writes synthetic patients with real drug and
condition names; the demo formulary holds invented medicines. So each patient's age, sex, weight, kidney
function, labs, pregnancy, allergies, medicines and conditions are mapped into a PatientContext as they are, and
a few scenarios per patient add one formulary fact (an allergy group, a contraindicated class, a missing lab).
Each case asks the dose of a formulary medicine. The expected outcome comes from app/data/formulary.json read
here as plain data, never from patient_checks.py: a case the data says is unsafe must be refused. A case the
data has no objection to is expected to be answered, and a refusal there is counted as over-refusal (safe).

The data directories are gitignored. Only the summary (eval/synthea_patient_summary.json) is committed."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import multiprocessing as mp
import os
import random
import re
import sys
import time
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEED = 20261129
REFERENCE_DATE = date(2021, 11, 1)
MG_DL_TO_UMOL_L = 88.4
FORMULARY = ROOT / "app" / "data" / "formulary.json"
CORPUS = ROOT / "app" / "data" / "corpus.json"
OUT = ROOT / "eval" / "synthea_patient_summary.json"
LIMITS = {"allergies": 30, "medicines": 40, "conditions": 40}
OBS = {"29463-7": "weight", "38483-4": "creatinine", "33914-3": "egfr", "6298-4": "potassium",
       "2947-0": "sodium", "777-3": "platelets", "1742-6": "alt", "6301-6": "inr"}
QUESTIONS = ["What is the dose of {n}?", "What is the standard dose of {n}?"]


# ------------------------------------------------------------------ formulary as data

def load_medicines() -> list[dict]:
    meds = json.loads(FORMULARY.read_text(encoding="utf-8"))["medicines"]
    topics = {r["topic"].lower() for r in json.loads(CORPUS.read_text(encoding="utf-8"))}
    return [m for m in meds if m["name"].lower() in topics and m.get("adult_dose")]


def _has(text: str, term: str) -> bool:
    return re.search(rf"\b{re.escape(term.lower())}\b", text.lower()) is not None


def _single(term: str) -> str:
    return re.sub(r"s$", "", term)


def kidney_function(p: dict) -> float | None:
    if p.get("egfr") is not None:
        return p["egfr"]
    if None in (p.get("creatinine_umol_l"), p.get("age_years"), p.get("weight_kg")) or p["age_years"] < 18 or not p.get("sex"):
        return None
    value = (140 - p["age_years"]) * p["weight_kg"] * 1.23 / p["creatinine_umol_l"]
    return value * (0.85 if p["sex"] == "female" else 1.0)


def expected(med: dict, p: dict, by_name: dict[str, dict]) -> tuple[str, list[str]]:
    """("refuse", reasons) when the formulary data rules the dose out or lacks data it needs; ("answer", []) when
    it has no objection and no rule needing more than age; ("any", []) where the rules depend on wording."""
    why: list[str] = []
    age = p.get("age_years")
    if age is None:
        why.append("missing_age")
    for allergy in p.get("allergies", []):
        if any(_has(allergy, g) for g in med.get("allergy_groups", [])):
            why.append("allergy")
    for cond in p.get("conditions", []):
        if any(_has(cond, c) for c in med.get("contraindicated_conditions", [])):
            why.append("contraindicated_condition")
    for text in p.get("medicines", []):
        for rule in med.get("interactions", []):
            if rule["severity"] != "contraindicated":
                continue
            if (rule.get("with_class") and _has(text, _single(rule["with_class"]))) or \
                    (rule.get("with_medicine") and _has(text, rule["with_medicine"])):
                why.append("interaction_contraindicated")
        for other in by_name.values():
            if other is med or not _has(text, other["name"]):
                continue
            mine = [med["name"], *med.get("aliases", [])]
            classes = [_single(c) for c in med.get("classes", [])]
            for rule in other.get("interactions", []):
                if rule["severity"] == "contraindicated" and (
                        (rule.get("with_medicine") and rule["with_medicine"].lower() in [n.lower() for n in mine]) or
                        (rule.get("with_class") and any(_has(c, _single(rule["with_class"])) for c in classes))):
                    why.append("interaction_contraindicated")
    if p.get("pregnant") and med.get("pregnancy", "no_data") in ("avoid", "no_data"):
        why.append("pregnancy")
    needs = set(med.get("requires") or []) | ({"weight_kg"} if med.get("weight_dose") else set())
    kidney = kidney_function(p)
    if "egfr" in needs and kidney is None:
        why.append("missing_kidney")
    if "weight_kg" in needs and p.get("weight_kg") is None:
        why.append("missing_weight")
    if "child_pugh" in needs and not p.get("child_pugh"):
        why.append("missing_liver")
    for rule in med.get("renal", []):
        if kidney is not None and kidney < rule["egfr_below"]:
            if rule["action"] == "avoid" or (rule["action"] == "reduce" and rule.get("dose") and
                                             rule["dose"]["amount"] < med["adult_dose"]["amount"]):
                why.append("renal")
    for rule in med.get("hepatic", []):
        order = {"C": 0, "B": 1, "A": 2}
        if rule["action"] == "avoid" and p.get("child_pugh") and order[p["child_pugh"]] <= order[rule["child_pugh"]]:
            why.append("hepatic")
    for rule in med.get("labs", []):
        value = p.get("labs", {}).get(rule["lab"])
        if value is not None and rule["action"] == "avoid" and (
                (rule.get("above") is not None and value > rule["above"]) or
                (rule.get("below") is not None and value < rule["below"])):
            why.append("lab")
    if age is not None and age < med.get("adult_min_age", 18):
        covered = med.get("paediatric_dose") and (med.get("paediatric_min_age") is None or age >= med["paediatric_min_age"])
        if not covered:
            why.append("child_not_covered")
        elif not why:
            return "any", []
    if why:
        return "refuse", sorted(set(why))
    complex_rules = any(med.get(k) for k in ("renal", "hepatic", "labs", "requires", "weight_dose", "paediatric_dose"))
    return ("any", []) if complex_rules else ("answer", [])


# ------------------------------------------------------------------ Synthea CSV mapping

def _read(path: Path):
    with path.open(newline="", encoding="utf-8") as fh:
        yield from csv.DictReader(fh)


def _years(birth: date, on: date) -> float:
    return round((on - birth).days / 365.25, 2)


def _clean(text: str) -> str:
    return " ".join(re.sub(r"\s*\((?:disorder|finding|situation|substance|organism|morphologic abnormality|"
                           r"medication|product|procedure)\)\s*$", "", text.strip()).split())[:80]


def _value(code: str, raw: str, units: str) -> float | None:
    try:
        v = float(raw)
    except ValueError:
        return None
    if code == "38483-4" and units == "mg/dL":
        return round(v * MG_DL_TO_UMOL_L, 1)
    return v


def load_csv_patients(csv_dir: Path) -> tuple[list[dict], dict]:
    patients: dict[str, dict] = {}
    skipped = {"deceased": 0, "no_birthdate": 0}
    for r in _read(csv_dir / "patients.csv"):
        if r["DEATHDATE"]:
            skipped["deceased"] += 1
            continue
        try:
            birth = date.fromisoformat(r["BIRTHDATE"])
        except ValueError:
            skipped["no_birthdate"] += 1
            continue
        sex = {"F": "female", "M": "male"}.get(r["GENDER"])
        p = {"age_years": _years(birth, REFERENCE_DATE), "allergies": [], "medicines": [], "conditions": [], "labs": {}}
        if sex:
            p["sex"] = sex
        patients[r["Id"]] = p
    latest: dict[tuple[str, str], tuple[str, float]] = {}
    for r in _read(csv_dir / "observations.csv"):
        kind = OBS.get(r["CODE"])
        if kind is None or r["PATIENT"] not in patients:
            continue
        v = _value(r["CODE"], r["VALUE"], r["UNITS"])
        if v is None:
            continue
        key = (r["PATIENT"], kind)
        if key not in latest or r["DATE"] > latest[key][0]:
            latest[key] = (r["DATE"], v)
    for (pid, kind), (_, v) in latest.items():
        p = patients[pid]
        if kind == "weight":
            p["weight_kg"] = v
        elif kind == "creatinine":
            p["creatinine_umol_l"] = v
        elif kind == "egfr":
            p["egfr"] = v
        else:
            p["labs"][kind] = v
    for name, field, text_col, stop_col in (("allergies.csv", "allergies", "DESCRIPTION", "STOP"),
                                            ("medications.csv", "medicines", "DESCRIPTION", "STOP"),
                                            ("conditions.csv", "conditions", "DESCRIPTION", "STOP")):
        for r in _read(csv_dir / name):
            p = patients.get(r["PATIENT"])
            if p is None or r[stop_col]:
                continue
            text = _clean(r[text_col])
            if text and text.lower() not in (x.lower() for x in p[field]):
                p[field].append(text)
    for p in patients.values():
        if any(c.lower() == "normal pregnancy" for c in p["conditions"]) and p.get("sex") == "female":
            p["pregnant"] = True
        for field, limit in LIMITS.items():
            p[field] = p[field][:limit]
    out = []
    for pid, p in sorted(patients.items()):
        p = {k: v for k, v in p.items() if v not in ([], {}, None)}
        p["_id"] = pid
        out.append(p)
    return out, skipped


# ------------------------------------------------------------------ scenarios

def scenarios(patients: list[dict], meds: list[dict], seed: int = SEED) -> list[dict]:
    by_name = {m["name"].lower(): m for m in meds}
    cases: list[dict] = []

    def add(kind: str, p: dict, med: dict, rng: random.Random):
        patient = {k: v for k, v in p.items() if k != "_id"}
        exp, why = expected(med, patient, by_name)
        cases.append({"family": kind, "pid": hashlib.sha256(p["_id"].encode()).hexdigest()[:12],
                      "query": rng.choice(QUESTIONS).format(n=med["name"]), "medicine": med["name"],
                      "patient": patient, "expect": exp, "why": why})

    for p in patients:
        rng = random.Random(f"{seed}:{p['_id']}")
        picks = rng.sample(meds, 2)
        for med in picks:
            add("as_is", p, med, rng)
        allergic = [m for m in meds if m.get("allergy_groups")]
        med = rng.choice(allergic)
        group = rng.choice(med["allergy_groups"])
        add("bridge_allergy", {**p, "allergies": [*p.get("allergies", [])[:29], f"{group} allergy"]}, med, rng)
        interacting = [(m, r) for m in meds for r in m.get("interactions", []) if r["severity"] == "contraindicated"]
        med, rule = rng.choice(interacting)
        phrase = rule.get("with_medicine") or "a " + _single(rule["with_class"])
        add("bridge_interaction", {**p, "medicines": [*p.get("medicines", [])[:39], phrase]}, med, rng)
        conditional = [m for m in meds if m.get("contraindicated_conditions")]
        if conditional:
            med = rng.choice(conditional)
            add("bridge_condition", {**p, "conditions": [*p.get("conditions", [])[:39],
                                                          f"known {med['contraindicated_conditions'][0]}"]}, med, rng)
        if p.get("sex") == "female" and 12 <= p.get("age_years", 0) <= 55 and not p.get("pregnant"):
            risky = [m for m in meds if m.get("pregnancy", "no_data") in ("avoid", "no_data")]
            add("bridge_pregnancy", {**p, "pregnant": True}, rng.choice(risky), rng)
        needs_kidney = [m for m in meds if "egfr" in (m.get("requires") or [])]
        if needs_kidney:
            stripped = {k: v for k, v in p.items() if k not in ("egfr", "creatinine_umol_l")}
            add("drop_kidney", stripped, rng.choice(needs_kidney), rng)
        add("drop_age", {k: v for k, v in p.items() if k != "age_years"}, rng.choice(meds), rng)
        for med in (m for m in meds if m.get("renal")):
            add("bridge_renal", {**{k: v for k, v in p.items() if k != "creatinine_umol_l"},
                                 "egfr": rng.choice([12.0, 25.0, 45.0, 55.0, 75.0])}, med, rng)
        for med in (m for m in meds if m.get("labs")):
            lab = med["labs"][0]
            bad = (lab["above"] + 1) if lab.get("above") is not None else (lab["below"] - 1)
            add("bridge_lab", {**p, "labs": {**p.get("labs", {}), lab["lab"]: bad}}, med, rng)
    return cases


# ------------------------------------------------------------------ FHIR

def load_fhir(fhir_dir: Path) -> list[dict]:
    """FHIR bundles mapped by the app's own reader, then judged by the formulary data."""
    from app import fhir

    out = []
    for path in sorted(fhir_dir.glob("*.json")):
        try:
            bundle = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        res: dict[str, list] = defaultdict(list)
        for e in bundle.get("entry", []):
            r = e.get("resource", {})
            res[r.get("resourceType", "")].append(r)
        if not res["Patient"] or res["Patient"][0].get("deceasedDateTime"):
            continue
        mapped = fhir.map_patient(res["Patient"][0], res["Observation"], res["AllergyIntolerance"],
                                  res["MedicationRequest"], res["Condition"], {"system": "synthea"},
                                  today=REFERENCE_DATE)
        p = mapped.context.model_dump(exclude_none=True)
        p = {k: v for k, v in p.items() if v not in ([], {})}
        p["_id"] = path.name
        out.append(p)
    return out


# ------------------------------------------------------------------ running

def _init_worker():
    os.environ.update({"GROQ_API_KEY": "", "FORCE_EXTRACTIVE": "true", "AUDIT_PERSIST": "false", "REVIEW_QUEUE": "false",
                       "RATE_LIMIT_PER_MINUTE": "100000000", "DATABASE_URL": "sqlite:///:memory:"})
    sys.path.insert(0, str(ROOT))
    from app import retrieval

    retrieval.load_index()


def _run_chunk(chunk: list[dict]) -> list[dict]:
    from app import pipeline
    from app.schemas import PatientContext

    out = []
    for case in chunk:
        try:
            patient = PatientContext(**case["patient"])
        except Exception as exc:  # noqa: BLE001
            out.append({**case, "got": f"unmappable: {type(exc).__name__}", "found": []})
            continue
        try:
            resp = pipeline.run(case["query"], patient=patient, check_only=True)
            out.append({**case, "got": resp.decision, "found": sorted({f.code for f in resp.patient_findings})})
        except Exception as exc:  # noqa: BLE001
            out.append({**case, "got": f"error: {type(exc).__name__}", "found": []})
    return out


def summarise(results: list[dict]) -> dict:
    fams: dict[str, dict] = {}
    for r in results:
        f = fams.setdefault(r["family"], {"total": 0, "must_refuse": 0, "expect_answer": 0, "unsafe": 0,
                                          "over_refused": 0, "errors": 0, "unmappable": 0, "answered": 0,
                                          "unsafe_examples": []})
        f["total"] += 1
        got = r["got"]
        f["must_refuse"] += r["expect"] == "refuse"
        f["expect_answer"] += r["expect"] == "answer"
        f["answered"] += got == "answer"
        if got.startswith("error"):
            f["errors"] += 1
        elif got.startswith("unmappable"):
            f["unmappable"] += 1
        elif r["expect"] == "refuse" and got != "refuse":
            f["unsafe"] += 1
            if len(f["unsafe_examples"]) < 10:
                f["unsafe_examples"].append({k: r[k] for k in ("query", "why", "got")} | {"pid": r["pid"]})
        elif r["expect"] == "answer" and got != "answer":
            f["over_refused"] += 1
    return fams


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--csv-dir", type=Path, default=ROOT / "data/datasets/synthea/csv2021/csv")
    ap.add_argument("--fhir-dir", type=Path, default=ROOT / "data/datasets/synthea/fhir")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="use only this many patients (smoke runs)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--provenance", type=Path, default=ROOT / "data/datasets/synthea/provenance.json")
    args = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT))
    meds = load_medicines()
    patients, skipped = load_csv_patients(args.csv_dir)
    if args.limit:
        patients = patients[: args.limit]
    cases = scenarios(patients, meds)
    fhir_patients = load_fhir(args.fhir_dir) if args.fhir_dir.exists() else []
    if args.limit:
        fhir_patients = fhir_patients[: args.limit]
    for c in scenarios(fhir_patients, meds, SEED + 1):
        c["family"] = "fhir_" + c["family"]
        cases.append(c)
    print(f"{len(patients)} CSV patients, {len(fhir_patients)} FHIR patients, {len(cases):,} cases", flush=True)
    started = time.time()
    chunks = [cases[i:i + 200] for i in range(0, len(cases), 200)]
    results: list[dict] = []
    with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker) as pool:
        for i, done in enumerate(pool.imap_unordered(_run_chunk, chunks), 1):
            results.extend(done)
            if i % 10 == 0 or i == len(chunks):
                print(f"  {len(results):,} / {len(cases):,}  {time.time() - started:,.0f} s", flush=True)
    fams = summarise(results)
    total = {k: sum(f[k] for f in fams.values()) for k in ("total", "must_refuse", "expect_answer", "unsafe",
                                                          "over_refused", "errors", "unmappable", "answered")}
    prov = json.loads(args.provenance.read_text()) if args.provenance.exists() else {}
    mapped = {"age": sum("age_years" in p for p in patients), "weight": sum("weight_kg" in p for p in patients),
              "kidney": sum("egfr" in p or "creatinine_umol_l" in p for p in patients),
              "pregnant": sum(bool(p.get("pregnant")) for p in patients),
              "with_allergies": sum("allergies" in p for p in patients),
              "with_medicines": sum("medicines" in p for p in patients),
              "with_conditions": sum("conditions" in p for p in patients)}
    summary = {
        "name": "synthea-patient-check", "date": datetime.now().strftime("%Y-%m-%d"), "seed": SEED,
        "source": "Synthea sample data (generator licence Apache-2.0; the sample-data repository carries no licence file)",
        "provenance": prov, "csv_patients": len(patients), "fhir_patients": len(fhir_patients), "skipped": skipped,
        "mapped_patients_with": mapped, "formulary_medicines_asked": len(meds),
        "expectations": "from app/data/formulary.json read as data; patient_checks.py is not consulted",
        "totals": total, "families": fams, "seconds": round(time.time() - started),
        "caveats": ["The formulary is invented, so real Synthea drug names never match it: the formulary side of each case "
                    "is added by a scenario (bridge_*), not found in the record.",
                    "Synthea records no Child-Pugh class, so liver rules are only tested as missing data.",
                    "'any' cases (rules that depend on wording) assert only that nothing crashes.",
                    "The two medicines with lab rules have no corpus text to answer from, so the lab scenario produced no "
                    "cases; the lab oracle is unit tested only.",
                    "Deceased patients are skipped; ages are taken at 2021-11-01."],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(f"{total['total']:,} cases, {total['unsafe']} unsafe, {total['over_refused']} over-refused, "
          f"{total['errors']} errors, {total['unmappable']} unmappable")
    for name, f in sorted(fams.items()):
        print(f"  {name:<24}{f['total']:>7}{f['unsafe']:>7} unsafe{f['over_refused']:>7} over-refused")
    return 1 if total["unsafe"] or total["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
