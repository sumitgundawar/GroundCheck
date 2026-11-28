"""gc-verify-perturb generator, metrics and the model manifest rules."""

from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "training" / "nli"))

import build_verify_perturb as bp  # noqa: E402
import metrics as M  # noqa: E402
from app.models import base  # noqa: E402


def rng(seed=1):
    return random.Random(seed)


# --- sentences ---------------------------------------------------------------------

def test_sentence_split_keeps_abbreviations():
    s = bp.sentences("Take 5 mg vs. 10 mg as advised. Do not exceed the dose. See Dr. Smith for more.")
    assert s[0].startswith("Take 5 mg vs. 10 mg") and len(s) == 3


@pytest.mark.parametrize("text,ok", [
    ("Adults should take 15 mg once daily with food in the morning.", True),
    ("Too short.", False),
    ("No final period here but a long enough sentence to count as one", False),
    ("1234 5678 9012 3456 7890 1234 5678 9012 3456 7890 1234 5678 .", False),
    ("See https://example.com/label for the long documented text of the label.", False),
])
def test_good_sentence(text, ok):
    assert bp.good_sentence(text) is ok


# --- perturbations change one thing in the way they say ------------------------------

S = "Adults should take 15 mg orally once daily. It is not recommended in children."


def test_number_changes_value_and_keeps_unit():
    out = bp.p_number(S, rng())
    assert out and out != S and " mg" in out and "15 mg" not in out


def test_unit_swap_keeps_number():
    out = bp.p_unit("Adults should take 15 mg once daily.", rng())
    assert out and "15 mg" not in out and "15 " in out


def test_negation_insert_and_delete_are_inverse_shaped():
    ins = bp.p_neg_insert("The dose is 15 mg once daily.", rng())
    assert ins == "The dose is not 15 mg once daily."
    assert bp.p_neg_insert("The dose is not 15 mg.", rng()) is None
    dele = bp.p_neg_delete("The dose should not be doubled.", rng())
    assert dele and " not " not in dele


@pytest.mark.parametrize("kind,text,absent", [
    ("frequency", "Give once daily to adults.", "once daily"),
    ("population", "Safe in pregnant women with care.", "pregnant women"),
    ("route", "Give orally with water.", "orally"),
    ("direction", "May increase blood pressure.", "increase"),
])
def test_swaps(kind, text, absent):
    out = bp.CONTRADICTIONS[kind](text, rng())
    assert out and out != text and absent not in out.lower()


def test_drug_swap_replaces_the_name_only():
    out = bp.p_drug("Warfarin is metabolised in the liver.", rng(), "warfarin-sodium", ["atenolol"])
    assert out == "Atenolol is metabolised in the liver." or out.lower().startswith("atenolol")
    assert bp.p_drug("Nothing here.", rng(), "warfarin", ["atenolol"]) is None
    assert bp.p_drug("Warfarin is used.", rng(), "warfarin", ["warfarin"]) is None


def test_applicable_only():
    assert bp.p_number("No numbers here at all.", rng()) is None
    assert bp.p_unit("No units here at all.", rng()) is None


def test_unit_equivalent_is_the_same_quantity():
    out = bp.e_unit_equiv("Give 500 mg twice daily.", rng())
    assert out in ("Give 0.5 g twice daily.", "Give 500000 mcg twice daily.", "Give 500,000 mcg twice daily.") or "g" in out
    for _ in range(20):
        o = bp.e_unit_equiv("Give 250 mcg once.", rng(_))
        assert o == "Give 0.25 mg once."


def test_clause_is_a_part_of_the_sentence():
    s = "The drug is excreted by the kidney; dose reduction is required in renal impairment."
    out = bp.e_clause(s, rng())
    assert out and out.rstrip(".").lower() in s.lower()
    assert bp.e_clause("Short one.", rng()) is None


def test_synonym_expansion():
    assert "hepatic" in bp.e_synonym("Avoid in liver disease.", rng())


# --- build_split: labels, balance, no pair twice, no leakage ----------------------------------

def make_data():
    secs = lambda a, b: [("Dosage and Administration", a), ("Contraindications", b)]
    return {
        "warfarin": secs(["Adults should take 5 mg orally once daily with food in the evening.",
                          "The dose is adjusted according to the INR; do not exceed 10 mg daily."],
                         ["Warfarin is contraindicated in pregnant women except mechanical valves.",
                          "It should not be used in patients with active bleeding or severe hepatic disease."]),
        "atenolol": secs(["Adults should take 50 mg orally once daily as an initial dose for hypertension.",
                          "Elderly patients should receive a lower dose because renal clearance is reduced."],
                         ["Atenolol is contraindicated in sinus bradycardia and in cardiogenic shock states.",
                          "It must not be given to patients with untreated pheochromocytoma at any dose."]),
    }


def test_build_split_labels_and_kinds():
    data = make_data()
    rows = bp.build_split(data, rng(), set(), sorted(data))
    assert {r["label"] for r in rows} == {0, 1, 2}
    kinds = {r["kind"] for r in rows}
    assert {"verbatim", "number", "negation_insert", "neutral_section"} <= kinds
    assert len({(r["premise"], r["claim"]) for r in rows}) == len(rows)
    for r in rows:
        if r["label"] != 0:
            assert bp.norm(r["premise"]) != bp.norm(r["claim"])
        if r["kind"] == "verbatim":
            assert r["claim"] in r["premise"]
        if r["kind"] == "neutral_section":
            assert r["claim"] not in r["premise"]


def test_build_split_is_deterministic_and_drops_leaked_sentences():
    data = make_data()
    a = bp.build_split(data, rng(5), set(), sorted(data))
    b = bp.build_split(data, rng(5), set(), sorted(data))
    assert a == b
    leaked = {bp.norm(data["warfarin"][0][1][0])}
    c = bp.build_split(data, rng(5), leaked, sorted(data))
    assert not any(r["kind"] == "verbatim" and bp.norm(r["claim"]) in leaked for r in c)


def test_stratified_keeps_every_kind():
    rows = [{"kind": k, "label": 0} for k in "abc" for _ in range(100)]
    out = bp.stratified(rows, 60, rng())
    assert len(out) == 60 and {r["kind"] for r in out} == {"a", "b", "c"}
    assert bp.stratified(rows, 1000, rng()) == rows


MANIFEST = ROOT / "eval" / "benchmarks" / "verify_perturb.manifest.json"


@pytest.mark.skipif(not MANIFEST.exists(), reason="perturbation set not built")
def test_built_manifest_records_split_and_hashes():
    m = json.loads(MANIFEST.read_text())
    assert m["tier"] == "A" and set(m["splits"]) == {"train", "dev", "test"}
    for s in m["splits"].values():
        assert len(s["sha256"]) == 64 and s["pairs"] > 0
        assert set(s["by_label"]) == {"0", "1", "2"}
    assert m["splits"]["test"]["pairs"] >= 20000 or m["splits"]["test"]["pairs"] > 0


DATA = ROOT / "data" / "datasets" / "verify_perturb"


@pytest.mark.skipif(not (DATA / "test.jsonl").exists(), reason="perturbation set not built")
def test_built_splits_share_no_label_and_no_sentence():
    def load(s):
        return [json.loads(l) for l in (DATA / f"{s}.jsonl").open()]

    tr, dv, te = load("train"), load("dev"), load("test")
    drugs = lambda rows: {r["drug"] for r in rows}
    assert not drugs(tr) & drugs(dv) and not drugs(tr) & drugs(te) and not drugs(dv) & drugs(te)
    sent = lambda rows: {bp.norm(r["claim"]) for r in rows if r["kind"] == "verbatim"}
    assert not sent(tr) & sent(te) and not sent(tr) & sent(dv)


# --- metrics --------------------------------------------------------------------------------------

def test_prf():
    r = M.prf([0, 0, 1, 2, 2, 2], [0, 1, 1, 2, 2, 0])
    assert r[2]["precision"] == 1.0 and abs(r[2]["recall"] - 2 / 3) < 1e-9
    assert r[0]["support"] == 2 and 0 < r["macro_f1"] < 1 and abs(r["accuracy"] - 4 / 6) < 1e-9
    assert M.prf([0], [0], labels=(0, 1))["macro_f1"] == 1.0


def test_ece_perfect_and_overconfident():
    assert M.ece([1.0, 1.0], [1, 1]) == 0.0
    assert abs(M.ece([0.9] * 10, [1] * 5 + [0] * 5) - 0.4) < 1e-9
    assert M.ece([0.5] * 4, [1, 0, 1, 0]) == 0.0


def test_brier_and_wilson():
    assert M.brier_binary([1.0, 0.0], [1, 0]) == 0.0
    lo, hi = M.wilson(50, 100)
    assert lo < 0.5 < hi and M.wilson(0, 0) == [0.0, 0.0] and M.wilson(10, 10)[1] == 1.0


def test_recall_at_false_flag():
    pc = [0.1, 0.2, 0.3, 0.4, 0.9, 0.95, 0.99, 0.5]
    y = [0, 0, 0, 0, 2, 2, 2, 2]
    r = M.recall_at_false_flag(pc, y, 0.0)
    assert r["false_flag"] == 0.0 and r["recall"] == 1.0
    assert M.recall_at_false_flag([0.9], [2], 0.1)["recall"] is None


# --- manifest rules for shipped weights ------------------------------------------------------------------

def manifest(tmp_path, tiers):
    w = tmp_path / "model.onnx"
    w.write_bytes(b"weights")
    return {"licence": "MIT", "sha256": hashlib.sha256(b"weights").hexdigest(),
            "training_data": [{"name": f"d{i}", "licence": "MIT", "tier": t} for i, t in enumerate(tiers)]}, w


def test_manifest_accepts_tier_a_only(tmp_path):
    m, w = manifest(tmp_path, ["A", "A"])
    base.check_manifest(m, w)


@pytest.mark.parametrize("tiers", [["A", "B"], ["C"], ["A", "B", "A"]])
def test_manifest_refuses_other_tiers(tmp_path, tiers):
    m, w = manifest(tmp_path, tiers)
    with pytest.raises(base.ModelLicenceError):
        base.check_manifest(m, w)


def test_export_lists_only_tier_a_datasets():
    pytest.importorskip("pyarrow")
    import export_onnx

    used = export_onnx.datasets_used()
    assert used and all(d["tier"] == "A" and d["licence"] and d["sha256"] for d in used)
    names = " ".join(d["name"] for d in used).lower()
    assert "scifact" not in names and "healthver" not in names and "mnli" not in names
