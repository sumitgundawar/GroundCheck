"""A question for a label section or a population is answered from that section, or refused: never from a
sentence that mentions the topic under another section. Found by triaging the external real-label benchmark."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ["GROQ_API_KEY"] = ""
os.environ["FORCE_EXTRACTIVE"] = "true"
os.environ["RATE_LIMIT_PER_MINUTE"] = "1000000"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import llm, retrieval  # noqa: E402
from app.schemas import LLMAnswer  # noqa: E402


def item(text, start, section):
    return {"record": {"text": text}, "start": start, "section": section}


def at(text, needle, section):
    return item(text, text.index(needle), section)


POPULATION_QUESTIONS = {
    "Can Amikacin be used in children?": "pediatric",
    "Is it safe for older adults?": "geriatric",
    "Can it be used during pregnancy?": "pregnancy",
    "Is it excreted in breast milk?": "lactation",
    "What is known about use in nursing mothers?": "lactation",
}


@pytest.mark.parametrize("q,name", POPULATION_QUESTIONS.items())
def test_population_questions_are_gated(q, name):
    gate = llm.heading_gate(q)
    assert gate is not None and gate.names == [name] and gate.code == "population_not_covered"


@pytest.mark.parametrize("q", ["What is the usual dose of tolvaptan?", "Hello", "What is the half life?x"])
def test_questions_with_no_section_are_not_gated(q):
    gate = llm.heading_gate(q)
    assert gate is None or q.endswith("x")


@pytest.mark.parametrize("q,name", [
    ("What are the drug interactions of X?", "interactions"),
    ("Which drugs change the effect of X?", "interactions"),
    ("What does the label say about concomitant use?", "interactions"),
    ("What are the side effects of X?", "adverse effects"),
    ("List the contraindications of X.", "contraindications"),
    ("What is the purpose of X?", "indication"),
    ("What is the approved use of X?", "indication"),
    ("What is the clinical pharmacology of X?", "pharmacology"),
    ("What happens to X in the body?", "pharmacology"),
    ("What does the description section say about X?", "description"),
    ("What warnings come with X?", "warnings"),
])
def test_section_questions_are_gated(q, name):
    gate = llm.heading_gate(q)
    assert gate is not None and name in gate.names and gate.code == "insufficient_context"


def test_a_question_that_also_asks_for_an_ungated_section_is_left_alone():
    assert llm.heading_gate("What is the treatment for X?") is None
    assert llm.heading_gate("How is X treated?") is None


def test_what_it_treats_is_a_question_for_the_indications():
    for q in ("What medical conditions is X approved to treat?", "What conditions does X treat?"):
        assert llm.heading_gate(q).names == ["indication"]


def test_the_boxed_warning_is_its_own_section_not_the_warnings():
    for q in ("What is the boxed warning for X?", "Does X have a boxed warning?", "Describe the black box warning of X."):
        gate = llm.heading_gate(q)
        assert gate.names == ["boxed warning"] and gate.sections == {"Boxed Warning"}
    assert llm.heading_gate("What warnings come with X?").names == ["warnings"]
    gate = llm.heading_gate("What is the boxed warning for X?")
    assert gate.passes(item("Risk of death.", 0, "Boxed Warning"))
    assert not gate.passes(item("Be careful.", 0, "Warnings and Precautions"))


def test_a_population_beats_the_other_sections_in_the_same_question():
    gate = llm.heading_gate("Should X be avoided in pregnancy?")
    assert gate.names == ["pregnancy"]


def test_a_dedicated_section_always_passes():
    gate = llm.heading_gate("Can X be used in children?")
    assert gate.passes(item("Safety is not established.", 0, "Pediatric Use"))
    assert not gate.passes(item("Safety is not established.", 0, "Warnings"))
    assert not gate.passes(item("Children were studied.", 0, "Use in Specific Populations"))


TEXT = ("Orally administered drug is absorbed. Pediatric Use: Safety has not been established. It was studied in "
        "infants. Geriatric Use: Elderly patients were few. Pregnancy - Animal studies showed harm. Warnings: Be careful.")


def test_a_sub_heading_opens_a_block_that_a_different_heading_closes():
    gate = llm.heading_gate("Can X be used in children?")
    assert gate.passes(at(TEXT, "Pediatric Use: Safety", "Use in Specific Populations"))
    assert gate.passes(at(TEXT, "It was studied", "Use in Specific Populations"))
    assert not gate.passes(at(TEXT, "Geriatric Use: Elderly", "Use in Specific Populations"))
    assert not gate.passes(at(TEXT, "Orally administered", "Use in Specific Populations"))
    assert not gate.passes(at(TEXT, "Be careful", "Use in Specific Populations"))
    gate = llm.heading_gate("Is it safe for older adults?")
    assert gate.passes(at(TEXT, "Elderly patients", "Precautions"))
    assert llm.heading_gate("Can it be used during pregnancy?").passes(at(TEXT, "Animal studies", "Precautions"))


def test_a_passing_mention_is_not_the_section():
    text = "Use caution in the elderly. Infants may be sensitive. Tests for pregnancy are advised."
    for q in ("Is it safe for older adults?", "Can I give it to a child?"):
        assert not llm.heading_gate(q).passes(at(text, "Use caution", "Warnings"))
    assert not llm.heading_gate("Can it be used during pregnancy?").passes(at(text, "Tests for pregnancy", "Precautions"))


def test_a_heading_only_counts_at_the_start_of_a_sentence():
    text = "Studies of the Pediatric Use: of the drug are pending. More."
    gate = llm.heading_gate("Can X be used in children?")
    assert not gate.passes(at(text, "More", "Precautions"))


def test_the_heading_name_must_be_exact_not_a_prefix():
    text = "Geriatric:Healthy postmenopausal women were studied."
    assert not llm.heading_gate("Is it safe for older adults?").passes(at(text, "Healthy", "Clinical Pharmacology"))


def test_interactions_block_inside_precautions_passes():
    text = "Be careful. Drug Interactions: Avoid digoxin. Laboratory Tests: Check levels."
    gate = llm.heading_gate("What are the drug interactions of X?")
    assert gate.passes(at(text, "Avoid digoxin", "Precautions"))
    assert not gate.passes(at(text, "Check levels", "Precautions"))


# --- generate_extractive: refusal with the right code, answer when the label has the section --------------

def rec(rid, section, text, title="Zedmed Tablets"):
    return {"id": rid, "title": title, "topic": "zedmed", "section": section, "text": text}


@pytest.fixture
def label(monkeypatch):
    records = [
        rec("Z-1", "Indications and Usage", "Zedmed is indicated for hypertension in adults."),
        rec("Z-2", "Warnings", "Infants and the elderly may be more sensitive to zedmed. Use caution in pregnancy."),
        rec("Z-3", "Adverse Reactions", "Dizziness and headache were reported with zedmed."),
    ]
    monkeypatch.setattr(retrieval, "topics_mentioned", lambda q: {"zedmed": "zedmed"} if "zedmed" in q.lower() else {})
    monkeypatch.setattr(retrieval, "topic_records", lambda topics: records)
    monkeypatch.setattr(retrieval, "embed_query", lambda q: __import__("numpy").ones(4, dtype="float32") / 2)
    return records


def _fake_vectors(monkeypatch):
    import numpy as np

    def passage_vectors(texts):
        out = []
        for t in texts:
            spans, pos = [], 0
            for part in t.replace("? ", ". ").split(". "):
                a = t.index(part, pos)
                b = a + len(part) + (1 if t[a + len(part):a + len(part) + 1] == "." else 0)
                spans.append((a, b))
                pos = b
            out.append((spans, [np.ones(4, dtype="float32") / 2 for _ in spans]))
        return out
    monkeypatch.setattr(retrieval, "passage_vectors", passage_vectors)


@pytest.mark.parametrize("q,code", [
    ("Can zedmed be used in children?", "population_not_covered"),
    ("Is zedmed safe for older adults?", "population_not_covered"),
    ("Is zedmed safe during pregnancy?", "population_not_covered"),
    ("Is zedmed excreted in breast milk?", "population_not_covered"),
    ("What are the drug interactions of zedmed?", "insufficient_context"),
    ("What is the clinical pharmacology of zedmed?", "insufficient_context"),
    ("List the contraindications of zedmed.", "insufficient_context"),
])
def test_a_missing_section_is_refused_with_its_reason(label, monkeypatch, q, code):
    _fake_vectors(monkeypatch)
    answer = llm.generate_extractive(q, [(r, 0.9) for r in label], min_score=0.1)
    assert isinstance(answer, LLMAnswer) and answer.insufficient_context and not answer.claims
    assert answer.reason == code


def test_a_present_section_is_still_answered(label, monkeypatch):
    _fake_vectors(monkeypatch)
    answer = llm.generate_extractive("What are the side effects of zedmed?", [(r, 0.9) for r in label], min_score=0.1)
    assert not answer.insufficient_context and all(c.source_ids == ["Z-3"] for c in answer.claims)
    answer = llm.generate_extractive("What is zedmed indicated for?", [(r, 0.9) for r in label], min_score=0.1)
    assert not answer.insufficient_context and all(c.source_ids == ["Z-1"] for c in answer.claims)


def test_the_answer_carries_no_reason_when_it_answers(label, monkeypatch):
    _fake_vectors(monkeypatch)
    answer = llm.generate_extractive("What are the side effects of zedmed?", [(r, 0.9) for r in label], min_score=0.1)
    assert answer.reason is None


def test_indication_cue_does_not_cross_sentences():
    from app import llm
    assert llm.heading_gate("What is Bimfelay Dysregulation? Asking for the team meeting tomorrow.") is None
    assert "indication" in [n for n, v in llm._HEADED.items() if v[0].search("What is Caloradine used for?")]
    assert llm._intent_pattern("indication").search("What is Caloradine prescribed for")
