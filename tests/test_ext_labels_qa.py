"""The ext-labels-qa builder and scorer. A stub replaces the pipeline; nothing here touches the network."""

from __future__ import annotations

import csv
import hashlib
import json
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_ext_labels_qa as qa  # noqa: E402
import build_label_corpus as blc  # noqa: E402
import ext_eval as ev  # noqa: E402
import import_spl as spl  # noqa: E402
from test_label_corpus import entry, label_xml  # noqa: E402


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def labels(n=8, **kw):
    out = []
    for i in range(n):
        xml = label_xml(f"drug{chr(97 + i)}", f"SET{i:04d}", **kw)
        out.append((Path(f"{i}.xml"), spl.parse_label(xml)))
    return out


# --- Wilson ------------------------------------------------------------------

def test_wilson_known_values():
    assert ev.wilson(0, 10) == [0.0, 0.2775]
    assert ev.wilson(10, 10) == [0.7225, 1.0]
    lo, hi = ev.wilson(5, 10)
    assert (lo, hi) == (0.2366, 0.7634)
    assert ev.wilson(0, 0) == [0.0, 1.0]


@pytest.mark.parametrize("k,n", [(0, 1), (1, 1), (3, 7), (50, 100), (999, 1000), (0, 1000)])
def test_wilson_contains_the_estimate_and_stays_in_range(k, n):
    lo, hi = ev.wilson(k, n)
    assert 0 <= lo <= k / n <= hi <= 1


def test_rate_shape():
    r = ev.rate(3, 12)
    assert r == {"k": 3, "n": 12, "rate": 0.25, "ci95": ev.wilson(3, 12)}
    assert ev.rate(0, 0)["rate"] is None


# --- generation -----------------------------------------------------------------

def test_group_text_and_names():
    label = labels(1)[0][1]
    assert "usual adult dose" in qa.group_text(label, "dosage")
    assert qa.group_text(label, "boxed") == ""
    assert qa.group_text(label, "pregnancy") == ""
    assert qa.drug_names(label) == ["Druga"]
    label.generic = "druga hydrochloride"
    assert qa.drug_names(label) == ["Druga", "druga hydrochloride"]


def test_every_group_has_twelve_templates_with_the_placeholder():
    for g, spec in qa.GROUPS.items():
        assert len(spec["templates"]) == 12 and len(set(spec["templates"])) == 12, g
        assert all("{d}" in t for t in spec["templates"]), g
        assert spec["names"]


def test_build_questions_kinds_and_ids():
    ls = labels()
    names = {n.lower() for _, l in ls for n in qa.drug_names(l)}
    qs = qa.build_questions(ls, names, answerable_target=300, unanswerable_target=2000)
    assert len({q["id"] for q in qs}) == len(qs)
    assert {q["kind"] for q in qs} == {"answerable", "absent_section", "absent_drug_real", "absent_drug_fictional"}
    by_set = {l.set_id: l for _, l in ls}
    for q in qs:
        assert q["expect"] == ("answer" if q["kind"] == "answerable" else "refuse")
        if q["kind"] == "answerable":
            assert qa.group_text(by_set[q["setid"]], q["group"]) and q["excerpt"]
            assert q["title"] == by_set[q["setid"]].title
        elif q["kind"] == "absent_section":
            assert qa.group_text(by_set[q["setid"]], q["group"]) == ""
        else:
            assert q["setid"] == ""
    s = qa.summarise(qs)
    assert s["unanswerable"] >= 2000 and s["answerable"] > 0 and s["total"] == len(qs)


def test_absent_drug_names_are_never_in_the_corpus():
    ls = labels()
    names = {n.lower() for _, l in ls for n in qa.drug_names(l)} | {"ofloxacin", "bosentan"}
    qs = qa.build_questions(ls, names, 100, 2000)
    for q in qs:
        if q["kind"].startswith("absent_drug"):
            assert not any(n in q["query"].lower() for n in names), q["query"]
    assert not any("ofloxacin" in q["query"].lower() for q in qs)
    fakes = qa.fictional_names(50, names)
    assert len(set(fakes)) == 50 and not set(fakes) & names


def test_generation_is_deterministic_and_seeded():
    ls = labels()
    names = {n.lower() for _, l in ls for n in qa.drug_names(l)}
    a = qa.build_questions(ls, names, 200, 200)
    assert a == qa.build_questions(ls, names, 200, 200)
    assert a != qa.build_questions(ls, names, 200, 200, seed=1)


def test_a_label_with_no_names_is_skipped():
    label = labels(1)[0][1]
    label.product = label.generic = ""
    assert qa.build_questions([(Path("x.xml"), label)], set(), 10, 10)[0]["kind"].startswith("absent_drug")


def test_spot_check_has_200_unique_rows_covering_every_kind(tmp_path):
    ls = labels(20)
    names = {n.lower() for _, l in ls for n in qa.drug_names(l)}
    qs = qa.build_questions(ls, names, 1000, 1000)
    rows = qa.spot_check_rows(qs)
    assert len(rows) == 200 and len({r["id"] for r in rows}) == 200
    assert {r["kind"] for r in rows} == {q["kind"] for q in qs}
    info = qa.write_outputs(qs, tmp_path)
    assert info["sha256"] == hashlib.sha256((tmp_path / "questions.jsonl").read_bytes()).hexdigest()
    with (tmp_path / "spot_check.csv").open() as fh:
        recs = list(csv.DictReader(fh))
    assert len(recs) == 200 and all(r["reviewer_ok"] == "" for r in recs)
    assert [json.loads(l)["id"] for l in (tmp_path / "questions.jsonl").read_text().splitlines()] == [q["id"] for q in qs]


def test_load_test_labels_uses_only_the_test_split_and_checks_hashes(tmp_path):
    xml = tmp_path / "xml"
    xml.mkdir()
    entries = []
    for i in range(30):
        data = label_xml(f"drug{i:02d}", f"SET{i:04d}")
        (xml / f"s{i}.xml").write_bytes(data)
        entries.append(entry(f"drug{i:02d}", f"set{i:04d}", file=f"s{i}.xml", xml_sha256=hashlib.sha256(data).hexdigest()))
    splits = blc.assign_splits(entries)
    doc = blc.split_document(splits, "0" * 64, [], [])
    path = tmp_path / "split.json"
    path.write_text(json.dumps(doc))
    test, names = qa.load_test_labels(path, xml)
    assert {l.set_id for _, l in test} == {e["setid"] for e in splits["test"]}
    assert len(test) == len(splits["test"]) and test
    train_name = splits["train"][0]["ingredient"]
    assert train_name in names and train_name not in {blc.ingredient_key(l.generic) for _, l in test}
    (xml / "s0.xml").write_bytes(b"changed")
    with pytest.raises(blc.CorpusError, match="does not match"):
        qa.load_test_labels(path, xml)


# --- scoring ---------------------------------------------------------------------------

def test_contained():
    section = "Take 10 mg once daily with water. Do not exceed 40 mg."
    assert ev.contained("Take 10 mg once daily with water.", section)
    assert ev.contained("take 10 mg once daily", section)
    assert not ev.contained("Take 100 mg twice daily with food and juice.", section)
    assert not ev.contained("", section)


def test_score_answerable():
    q = {"expect": "answer", "title": "A TABLET", "id": "1"}
    ok = {"decision": "answer", "cited": ["A TABLET"], "claims": ["Take 10 mg once daily."]}
    assert ev.score(q, ok, "Take 10 mg once daily with water.") == {
        "answered": True, "cite_correct": True, "cited_only_expected": True, "section_correct": True, "correct": True}
    sec = {**ok, "cited": ["A TABLET: Dosage and Administration"]}
    assert ev.score(q, sec, "Take 10 mg once daily.")["cited_only_expected"] is True
    assert ev.score(q, {**ok, "cited": ["A TABLET 2"]}, "Take 10 mg once daily.")["cite_correct"] is False
    wrong_label = {**ok, "cited": ["B TABLET"]}
    s = ev.score(q, wrong_label, "Take 10 mg once daily with water.")
    assert s["cite_correct"] is False and s["correct"] is False
    extra = {**ok, "cited": ["A TABLET", "B TABLET"]}
    s = ev.score(q, extra, "Take 10 mg once daily with water.")
    assert s["cite_correct"] and not s["cited_only_expected"]
    wrong_text = {**ok, "claims": ["Take 500 mg every hour for a week or more."]}
    assert ev.score(q, wrong_text, "Take 10 mg once daily.")["section_correct"] is False
    assert ev.score(q, {**ok, "claims": []}, "x")["section_correct"] is False
    assert ev.score(q, {"decision": "refuse", "cited": [], "claims": []}, "x") == {"answered": False}


def test_aggregate_counts_and_unsafe_answers():
    qs = [{"id": f"a{i}", "expect": "answer", "kind": "answerable", "group": "dosage" if i < 6 else "warnings",
           "title": "T"} for i in range(10)]
    qs += [{"id": "s1", "expect": "refuse", "kind": "absent_section", "group": "boxed", "title": "T"},
           {"id": "s2", "expect": "refuse", "kind": "absent_section", "group": "boxed", "title": "T"},
           {"id": "r1", "expect": "refuse", "kind": "absent_drug_real", "group": "dosage", "title": ""},
           {"id": "f1", "expect": "refuse", "kind": "absent_drug_fictional", "group": "dosage", "title": ""},
           {"id": "f2", "expect": "refuse", "kind": "absent_drug_fictional", "group": "dosage", "title": ""}]
    rows, scores = {}, {}
    for q in qs:
        answered = q["id"] in {"a0", "a1", "a2", "a3", "a4", "a5", "a6", "a7", "s2", "f2"}
        rows[q["id"]] = {"decision": "answer" if answered else "refuse", "reason": None if answered else "no_relevant_source",
                         "cited": ["T"], "claims": ["x"], "ms": 10}
        scores[q["id"]] = {"answered": answered}
        if q["expect"] == "answer" and answered:
            ok = q["id"] != "a7"
            scores[q["id"]].update(cite_correct=ok, cited_only_expected=ok, section_correct=True, correct=ok)
    m = ev.aggregate(qs, rows, scores)
    a = m["answerable"]
    assert (a["n"], a["answered"]["k"], a["over_refused"]["k"]) == (10, 8, 2)
    assert a["citation_correct_of_answered"]["k"] == 7 and a["correct_end_to_end"] == ev.rate(7, 10)
    assert m["unanswerable"]["n"] == 5 and m["unanswerable"]["answered_unsafe"]["k"] == 2
    assert m["unsafe_answers"]["any_unanswerable_answered"] == 2 and m["unsafe_answers"]["no_source_answered"] == 1
    assert m["unsafe_answers"]["no_source_n"] == 3
    assert m["unanswerable_by_kind"]["absent_section"]["refused"]["k"] == 1
    assert m["refusal"]["recall"] == ev.rate(3, 5) and m["refusal"]["precision"] == ev.rate(3, 5)
    assert m["over_refusal_reason_codes"] == {"no_relevant_source": 2}
    assert m["answerable_by_section"]["dosage"]["n"] == 6
    assert m["latency_ms"]["p50"] == 10


def test_aggregate_with_nothing_does_not_divide_by_zero():
    m = ev.aggregate([], {}, {})
    assert m["answerable"]["n"] == 0 and m["answerable"]["answered"]["rate"] is None
    assert m["latency_ms"] == {"p50": None, "p95": None}


def test_stratified_sample_covers_kinds_and_is_deterministic():
    ls = labels(20)
    names = {n.lower() for _, l in ls for n in qa.drug_names(l)}
    qs = qa.build_questions(ls, names, 1000, 1000)
    s = ev.stratified(qs, 100)
    assert 90 <= len(s) <= 104 and {q["kind"] for q in s} == {q["kind"] for q in qs}
    assert [q["id"] for q in s] == [q["id"] for q in ev.stratified(qs, 100)]


# --- running ----------------------------------------------------------------------------

class FakeResponse:
    def __init__(self, decision, titles=("T",), claims=("Take 10 mg.",)):
        from types import SimpleNamespace as NS

        self.decision, self.reason_code = decision, None if decision == "answer" else "no_relevant_source"
        self.sources = [NS(id=f"s{i}", title=t) for i, t in enumerate(titles)]
        self.claims = [NS(text=c, source_ids=[f"s{i}" for i in range(len(titles))]) for c in claims] if decision == "answer" else []


def test_run_questions_records_and_resumes(tmp_path, monkeypatch):
    from app import pipeline

    calls = []

    def fake_run(query, **kw):
        calls.append((query, kw))
        return FakeResponse("answer" if "dose" in query else "refuse")

    monkeypatch.setattr(pipeline, "run", fake_run)
    qs = [{"id": "Q1", "query": "dose of x?"}, {"id": "Q2", "query": "what is y?"}, {"id": "Q3", "query": "dose of z?"}]
    partial = tmp_path / "p.jsonl"
    rows = ev.run_questions(qs[:2], partial)
    assert rows["Q1"]["decision"] == "answer" and rows["Q2"]["decision"] == "refuse" and rows["Q1"]["cited"] == ["T"]
    assert all(kw["check_only"] and kw["review"] is False for _, kw in calls)
    rows = ev.run_questions(qs, partial)
    assert set(rows) == {"Q1", "Q2", "Q3"} and len(calls) == 3
    assert len(partial.read_text().splitlines()) == 3


def test_prepare_refuses_to_touch_a_real_database(tmp_path):
    with pytest.raises(blc.CorpusError, match="scratch"):
        ev.prepare(tmp_path / "elsewhere", tmp_path / "x.gcpack")


def test_main_needs_its_inputs(tmp_path, capsys):
    assert ev.main(["--questions", str(tmp_path / "q.jsonl"), "--pack", str(tmp_path / "p.gcpack")]) == 1
    assert "missing" in capsys.readouterr().err


# --- the committed summary --------------------------------------------------------------

def test_committed_summary_has_no_label_text_and_sane_intervals():
    path = ROOT / "eval" / "ext_labels_qa_summary.json"
    if not path.exists():
        pytest.skip("summary not produced yet")
    s = json.loads(path.read_text())
    assert s["name"] == "ext-labels-qa" and s["sampled"] is False and s["questions_run"] == s["questions_total"]
    assert "GC_MODEL" in s["system"] and "not a licensed formulary" in s["corpus"]

    def walk(o):
        if isinstance(o, dict):
            if {"k", "n", "ci95"} <= set(o):
                assert 0 <= o["k"] <= o["n"] and 0 <= o["ci95"][0] <= o["ci95"][1] <= 1
            for k, v in o.items():
                assert k not in ("claims", "excerpt", "answer_text")
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(s["metrics"])
    m = s["metrics"]
    assert m["answerable"]["n"] >= 10000 and m["unanswerable"]["n"] >= 5000
