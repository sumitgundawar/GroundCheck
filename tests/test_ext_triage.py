"""Fixes found by triaging the external real-label benchmark on its train and dev labels: a medicine that is
only mentioned in other medicines' passages is not in the corpus, salts and forms are not medicine names, a
label's own passages are searched for a missing term, and label sections have intents."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

os.environ["GROQ_API_KEY"] = ""
os.environ["FORCE_EXTRACTIVE"] = "true"
os.environ["RATE_LIMIT_PER_MINUTE"] = "1000000"
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app import guards_output, llm, pipeline, retrieval  # noqa: E402
from app.schemas import Settings  # noqa: E402

import build_ext_labels_qa as qa  # noqa: E402
import build_label_corpus as blc  # noqa: E402
import import_spl as spl  # noqa: E402


def rec(rid, title, text, section="Interactions", topic=None):
    return {"id": rid, "title": title, "topic": topic or title.lower(), "section": section, "text": text}


FLU = rec("F-1", "Fluconazole Tablets", "Fluconazole is given once daily. Avoid bosentan with fluconazole. Use of tolvaptan is not advised.")


@pytest.fixture
def subjects(monkeypatch):
    monkeypatch.setattr(retrieval, "subject_names", lambda: frozenset({"fluconazole", "tablets"}))


# --- a medicine only mentioned in other passages ----------------------------------------------------------

def test_a_medicine_named_only_in_other_passages_is_not_covered(subjects):
    report = guards_output.coverage_report("What is bosentan used for?", [FLU])
    assert report["unnamed_subject"] and "bosentan" in report["uncovered"]
    covered, detail, code = guards_output.coverage_verdict("What is bosentan used for?", [FLU], report)
    assert not covered and code == "term_not_covered" and "other medicines" in detail


def test_a_question_that_names_a_corpus_subject_is_unchanged(subjects):
    for q in ("What is the usual dose of fluconazole?", "Does bosentan interact with fluconazole?",
              "Can tolvaptan be combined with Fluconazole tablets?"):
        report = guards_output.coverage_report(q, [FLU])
        assert not report["unnamed_subject"] and "bosentan" not in report["uncovered"], q


def test_a_subject_given_in_a_title_of_a_passed_source_counts(monkeypatch):
    monkeypatch.setattr(retrieval, "subject_names", lambda: frozenset({"other"}))
    report = guards_output.coverage_report("What is the dose of fluconazole?", [FLU])
    assert not report["unnamed_subject"]


def test_a_section_word_in_a_passage_title_is_not_a_subject(subjects):
    over = rec("F-2", "Fluconazole Tablets: Overdosage", "Overdosage may cause nausea.", section="Overdosage",
              topic="fluconazole tablets")
    report = guards_output.coverage_report("What are the signs of bosentan overdosage?", [over, FLU])
    assert report["unnamed_subject"] and report["uncovered"][0] == "bosentan"


def test_a_misspelt_name_is_still_refused_by_the_old_check(subjects):
    report = guards_output.coverage_report("What is the dose of flukonazole?", [FLU])
    assert "flukonazole" in report["uncovered"] and not report["unnamed_subject"]


def test_subject_names_are_titles_topics_and_what_the_product_information_says_it_contains(monkeypatch):
    records = [rec("A-1", "Zestril Tablets: Drug Interactions", "Interacts with lithium.", topic="zestril tablets"),
               rec("A-2", "Zestril Tablets", "Zestril contains lisinopril. Dosage form: tablet. Maker: Acme.",
                   section="Product Information"),
               rec("A-4", "Zestril Tablets", "Zestril is the L-isomer of the racemate, ofloxacin, and is related to ramipril.",
                   section="Description"),
               rec("A-3", "Ref", "Reference words", section="Description") | {"kind": "reference"}]
    monkeypatch.setattr(retrieval, "_view", lambda: SimpleNamespace(metadata=records, cache={}))
    names = retrieval.subject_names()
    assert {"zestril", "tablets", "lisinopril"} <= names
    assert "lithium" not in names and "ramipril" not in names and "ofloxacin" not in names
    assert "reference" not in names and "acme" not in names and "interactions" not in names


def test_a_salt_word_shared_with_another_medicine_does_not_name_the_subject(monkeypatch):
    monkeypatch.setattr(retrieval, "subject_names", lambda: frozenset({"tenofovir", "fumarate", "tablets"}))
    text = "Tenofovir disoproxil fumarate is used. Avoid dimethyl compounds."
    tdf = rec("T-1", "Tenofovir disoproxil fumarate tablets", text, topic="tenofovir disoproxil fumarate tablets")
    report = guards_output.coverage_report("What is dimethyl fumarate used for?", [tdf])
    assert report["unnamed_subject"] and "dimethyl" in report["uncovered"]
    assert not guards_output.coverage_report("What is tenofovir disoproxil fumarate used for?", [tdf])["unnamed_subject"]


def test_forms_and_qualifiers_are_not_medicine_names():
    for w in ("tablets", "oral", "children", "overdose", "gram", "fumarate", "hydrochloride"):
        assert not guards_output._name_like(w)
    assert guards_output._name_like("bosentan")


# --- salt and form words are not names in the source-conflict check ----------------------------------------

def _doses(monkeypatch, records):
    monkeypatch.setattr(retrieval, "_view", lambda: SimpleNamespace(metadata=records, cache={}))


def test_a_shared_salt_word_is_not_a_source_conflict(monkeypatch):
    _doses(monkeypatch, [rec("1", "Amlodipine hydrochloride tablets", "Give 5 mg daily."),
                         rec("2", "Verapamil hydrochloride tablets", "Give 80 mg three times daily.")])
    assert pipeline._source_conflict("What is hydrochloride?") is None
    assert pipeline._source_conflict("What is the dose of Verapamil hydrochloride?") is None


def test_two_documents_of_one_medicine_with_different_doses_still_conflict(monkeypatch):
    _doses(monkeypatch, [rec("1", "Caloradine tablets", "Give 5 mg daily."), rec("2", "Caloradine syrup", "Give 40 mg daily.")])
    assert pipeline._source_conflict("What is the dose of Caloradine?") == "caloradine"


# --- wording ----------------------------------------------------------------------------------------------

@pytest.mark.parametrize("term,vocab", [("breastfeeding", {"nursing"}), ("overdose", {"overdosage"}),
                                        ("metabolised", {"metabolized"}), ("undesirable", {"adverse"}),
                                        ("geriatric", {"elderly"}), ("storage", {"stored"})])
def test_clinical_wording_is_covered_by_the_label_wording(term, vocab):
    assert guards_output._covered(term, vocab)


def test_names_are_never_covered_by_wording_groups():
    assert not guards_output._covered("bosentan", {"nursing", "overdosage"})
    assert not guards_output._covered("overdose", {"dose"})


# --- the topic's own passages are searched for a missing term ----------------------------------------------

def test_recover_finds_the_topics_passage_that_has_the_term(monkeypatch):
    topic = "glucagon kit"
    shown = rec("G-1", "Glucagon kit", "Glucagon for injection is indicated for hypoglycaemia.", topic=topic)
    overdose = rec("G-2", "Glucagon kit", "If overdosage occurs, nausea may result.", topic=topic, section="Overdosage")
    other = rec("X-1", "Other drug", "Overdosage of another drug.", topic="other drug")
    monkeypatch.setattr(retrieval, "document_frequency", lambda t: 3)
    monkeypatch.setattr(retrieval, "topics_mentioned", lambda q: {"glucagon": topic})
    monkeypatch.setattr(retrieval, "search", lambda q, k=None: [(other, 0.6)])
    monkeypatch.setattr(retrieval, "topic_records", lambda topics: [shown, overdose])
    monkeypatch.setattr(retrieval, "passage_scores", lambda q, ids: {"G-2": 0.55})
    added = pipeline._recover("Tell me about overdosage with glucagon", {"uncovered": ["overdosage"]},
                              [(shown, 0.7)], Settings())
    assert [(r["id"], s) for r, s in added] == [("G-2", 0.55)]


def test_recover_adds_nothing_without_a_named_topic(monkeypatch):
    monkeypatch.setattr(retrieval, "document_frequency", lambda t: 3)
    monkeypatch.setattr(retrieval, "topics_mentioned", lambda q: {})
    assert pipeline._recover("Tell me about overdosage", {"uncovered": ["overdosage"]}, [], Settings()) == []


# --- label sections ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("q,expected", [
    ("What does the boxed warning say about Leflunomide?", {"Boxed Warning"}),
    ("What are the dosage forms and strengths of celecoxib?", {"Dosage Forms and Strengths"}),
    ("What happens in an overdose of Sulfasalazine?", {"Overdosage"}),
    ("How should Rifampin be stored?", {"How Supplied"}),
    ("What is the usual dose of tolvaptan?", {"Dosage and Administration"}),
])
def test_label_section_intents(q, expected):
    assert llm.classify_intent(q) == expected


def test_a_corpus_of_conditions_keeps_its_intents():
    assert llm.classify_intent("What are the symptoms of Graver dysregulation?") == {"Symptoms"}
    assert llm.classify_intent("How is it treated?") == {"Treatment"}


# --- harness ----------------------------------------------------------------------------------------------

def _label(title, product, generic):
    return spl.Label(set_id="s", title=title, product=product, generic=generic, organization="Acme", forms=["tablet"],
                     sections=[], strengths=[], effective="", version="1") if False else SimpleNamespace(
        title=title, product=product, generic=generic, organization="Acme", forms=["tablet"])


def test_a_generic_name_misspelt_in_the_label_metadata_is_not_asked_about():
    label = _label("CIPROFLOXACIN TABLET [ACME]", "Ciprofloxacin", "Ciprofolxacin")
    assert qa.drug_names(label) == ["Ciprofloxacin"]
    label = _label("Zestril tablets", "Zestril", "lisinopril")
    assert qa.drug_names(label) == ["Zestril"] or qa.drug_names(label)[0] == "Zestril"


def test_a_title_without_the_drug_name_falls_back_to_the_product_title():
    label = _label("Rx only", "Nifedipine", "Nifedipine")
    assert blc.display_title(label).startswith("NIFEDIPINE")
    label = _label("Nifedipine Extended-release Tablets", "Nifedipine", "Nifedipine")
    assert blc.display_title(label) == "Nifedipine Extended-release Tablets"


def _sections(*items):
    return SimpleNamespace(sections=[spl.LabelSection("42229-5", h, ps, h) for h, ps in items])


def test_a_paragraph_opening_with_the_section_name_is_the_label_stating_it():
    label = _sections(("Precautions", ["Pregnancy - Gemfibrozil has been shown to produce adverse effects in rats.",
                                       "Mothers who nurse should be careful."]),
                      ("Clinical Pharmacology", ["Absorption is rapid."]))
    assert qa.group_text(label, "pregnancy").startswith("Pregnancy - Gemfibrozil")
    assert "nurse" not in qa.group_text(label, "pregnancy") and qa.group_text(label, "boxed") == ""
    assert qa.group_text(_sections(("Precautions", ["Pregnancy status must be known."])), "pregnancy") == ""


@pytest.mark.parametrize("q,expected", [
    ("Describe the boxed warning of Loratadine.", {"Boxed Warning"}),
    ("What is the boxed warning for Bethanechol Chloride?", {"Boxed Warning"}),
    ("How do you treat Primidone poisoning?", {"Overdosage"}),
    ("Which doses of Adenosine are manufactured?", {"Dosage Forms and Strengths"}),
    ("What are the warnings and precautions for Rifampin?", {"Warnings and Precautions", "Warnings", "Precautions"}),
])
def test_a_question_for_one_label_section_is_not_also_a_question_for_others(q, expected):
    assert llm.classify_intent(q) == expected


def test_a_sentence_about_a_population_must_come_from_a_passage_about_people_not_an_overdose():
    passes = llm._label_section_filter("Can I give Gemfibrozil to a child?")
    assert passes("Safety in pediatric patients has not been established.", "Precautions")
    assert not passes("A 7-year-old child recovered after ingesting 9 grams.", "Overdosage")
    assert not passes("Gemfibrozil is taken once daily.", "Precautions")
    assert llm._label_section_filter("What is the usual dose of X?") is None
