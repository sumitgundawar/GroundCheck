"""EU corpus builder and EU external question set: selection, product-level split, fetching, manifest, questions."""

from __future__ import annotations

import json
import sys
import urllib.error
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_eu_corpus as bec  # noqa: E402
import build_ext_eu_qa as eqa  # noqa: E402
import build_ext_labels_qa as qa  # noqa: E402
import fetch_datasets as fd  # noqa: E402
import import_ema_smpc as ema  # noqa: E402

SMPC = (ROOT / "tests" / "fixtures" / "ema" / "zorvane-epar-product-information_en.txt").read_text(encoding="utf-8")


def med(name, substance=None, status="Authorised", category="Human", url=True):
    return ema.Medicine(name, substance or name.lower(), substance or name.lower(), status, f"EMEA/H/C/{name}", "Holder", "",
                        f"https://www.ema.europa.eu/en/medicines/human/EPAR/{name.lower()}" if url else "", category)


MEDS = [med(f"Prod{i}") for i in range(60)]


# --- Selection and split ----------------------------------------------------------------------

def test_choose_is_deterministic_and_distinct_substances():
    a, b = bec.choose(MEDS, 20), bec.choose(list(reversed(MEDS)), 20)
    assert [m.name for m in a] == [m.name for m in b] and len(a) == 20
    assert len({bec.substance_key(m) for m in a}) == 20


def test_choose_skips_unwanted():
    pool = [med("Vet", category="Veterinary"), med("Old", status="Withdrawn"), med("NoUrl", url=False),
            med("Dup1", "same"), med("Dup2", "same"), med("Good")]
    names = {m.name for m in bec.choose(pool, 10)}
    assert not names & {"Vet", "Old", "NoUrl"} and len(names & {"Dup1", "Dup2"}) == 1 and "Good" in names


def test_substance_key_drops_salts():
    assert bec.substance_key(med("A", "Zorvane hydrochloride")) == bec.substance_key(med("B", "zorvane sodium")) == "zorvane"


def test_split_buckets_follow_the_rule():
    counts = {s: 0 for s in bec.SPLITS}
    for i in range(2000):
        counts[bec.split_of(f"sub{i}")] += 1
    assert 1000 < counts["train"] < 1400 and 300 < counts["dev"] < 500 and 300 < counts["test"] < 500


def test_split_is_stable():
    assert [bec.split_of(k) for k in ("zorvane", "quellamine", "semaglutide")] == [bec.split_of(k) for k in ("zorvane", "quellamine", "semaglutide")]


def test_assign_splits_disjoint_by_substance():
    entries = [{"slug": f"s{i}", "substance": f"sub{i % 30}", "product": f"p{i}"} for i in range(90)]
    out = bec.assign_splits(entries)
    seen = {}
    for s, items in out.items():
        for e in items:
            assert seen.setdefault(e["substance"], s) == s
    assert sum(len(v) for v in out.values()) == 90


def test_split_salt_differs_from_us_split():
    import build_label_corpus as blc

    assert bec.SPLIT_SALT != blc.SPLIT_SALT


def test_url_slug():
    assert bec.url_slug(med("Zorvane")) == "zorvane"
    assert bec.url_slug(ema.Medicine("Odd Name", "s", "s", "Authorised", "n", "h", "", "https://x/EPAR/odd-name/")) == "odd-name"
    assert bec.url_slug(ema.Medicine("Odd Name", "s", "s", "Authorised", "n", "h", "", "")) == "odd-name"


# --- Fetching ---------------------------------------------------------------------------------------

def fake_pdf_text(monkeypatch):
    monkeypatch.setattr(ema, "read_pdf_text", lambda p: SMPC)


def test_fetch_all_writes_files_and_entries(tmp_path, monkeypatch):
    fake_pdf_text(monkeypatch)
    asked = []

    def get(url):
        asked.append(url)
        return b"%PDF-1.4 " + url.encode()

    entries, skipped = bec.fetch_all(MEDS[:3], 3, tmp_path, pause=0, get=get)
    assert len(entries) == 3 and not skipped
    assert asked[0] == bec.PDF_URL.format(slug="prod0") and asked[0].startswith("https://www.ema.europa.eu/")
    assert (tmp_path / "pdf" / "prod0.pdf").exists() and (tmp_path / "txt" / "prod0.txt").exists()
    assert len(entries[0]["pdf_sha256"]) == 64


def test_fetch_all_is_resumable(tmp_path, monkeypatch):
    fake_pdf_text(monkeypatch)
    bec.fetch_all(MEDS[:2], 2, tmp_path, pause=0, get=lambda u: b"%PDF-x")
    entries, _ = bec.fetch_all(MEDS[:2], 2, tmp_path, pause=0, get=lambda u: (_ for _ in ()).throw(AssertionError("refetched")))
    assert len(entries) == 2


def test_fetch_all_skips_failures_and_non_pdf(tmp_path, monkeypatch):
    fake_pdf_text(monkeypatch)

    def get(url):
        if "prod0" in url:
            raise bec.CorpusError("HTTP 404")
        if "prod1" in url:
            return b"<html>not a pdf"
        return b"%PDF-ok"

    entries, skipped = bec.fetch_all(MEDS[:4], 4, tmp_path, pause=0, get=get)
    assert [e["product"] for e in entries] == ["Prod2", "Prod3"] and len(skipped) == 2


def test_fetch_all_skips_smpc_without_core_sections(tmp_path, monkeypatch):
    monkeypatch.setattr(ema, "read_pdf_text", lambda p: "SUMMARY OF PRODUCT CHARACTERISTICS\n\n4.1     Therapeutic indications\n\nx.\n")
    entries, skipped = bec.fetch_all(MEDS[:1], 1, tmp_path, pause=0, get=lambda u: b"%PDF-ok")
    assert entries == [] and "4.2" in skipped[0]


def test_fetch_all_stops_at_want(tmp_path, monkeypatch):
    fake_pdf_text(monkeypatch)
    entries, _ = bec.fetch_all(MEDS[:10], 2, tmp_path, pause=0, get=lambda u: b"%PDF-ok")
    assert len(entries) == 2


class Resp:
    def __init__(self, data):
        self.data = data

    def read(self, n=-1):
        return self.data[:n] if n >= 0 else self.data

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_http_get_retries_429_then_succeeds(monkeypatch):
    calls = []

    def opener(req, timeout=0):
        calls.append(req.headers.get("User-agent"))
        if len(calls) < 3:
            raise urllib.error.HTTPError(req.full_url, 429, "slow", {}, None)
        return Resp(b"ok")

    monkeypatch.setattr(bec.urllib.request, "urlopen", opener)
    monkeypatch.setattr(bec.time, "sleep", lambda s: None)
    assert bec.http_get("https://x.example/a") == b"ok" and len(calls) == 3
    assert calls[0] == "groundcheck-research/0.1"


def test_http_get_gives_up_and_does_not_retry_404(monkeypatch):
    monkeypatch.setattr(bec.time, "sleep", lambda s: None)
    n = []

    def nf(req, timeout=0):
        n.append(1)
        raise urllib.error.HTTPError(req.full_url, 404, "no", {}, None)

    monkeypatch.setattr(bec.urllib.request, "urlopen", nf)
    with pytest.raises(bec.CorpusError):
        bec.http_get("https://x.example/a")
    assert len(n) == 1
    n.clear()

    def boom(req, timeout=0):
        n.append(1)
        raise urllib.error.URLError("down")

    monkeypatch.setattr(bec.urllib.request, "urlopen", boom)
    with pytest.raises(bec.CorpusError):
        bec.http_get("https://x.example/a", retries=3)
    assert len(n) == 3


def test_http_get_size_cap(monkeypatch):
    monkeypatch.setattr(bec.urllib.request, "urlopen", lambda req, timeout=0: Resp(b"x" * 50))
    with pytest.raises(bec.CorpusError):
        bec.http_get("https://x.example/a", limit=10)


def test_only_ema_urls_are_built():
    assert bec.MEDICINES_URL.startswith("https://www.ema.europa.eu/") and bec.PDF_URL.startswith("https://www.ema.europa.eu/")


# --- Committed split and manifest -------------------------------------------------------------------

def test_committed_split_is_consistent_if_present():
    if not bec.SPLIT_FILE.exists():
        pytest.skip("corpus not built")
    doc = json.loads(bec.SPLIT_FILE.read_text())
    seen = {}
    for s in bec.SPLITS:
        for e in doc["splits"][s]:
            assert bec.split_of(e["substance"]) == s
            assert seen.setdefault(e["substance"], s) == s
    assert all("text" not in e for s in bec.SPLITS for e in doc["splits"][s])


def test_committed_manifest_is_valid_tier_a_with_licence_wording_if_present():
    if not bec.MANIFEST.exists():
        pytest.skip("corpus not built")
    m = json.loads(bec.MANIFEST.read_text())
    assert fd.validate_manifest(m) == [] and m["tier"] == "A"
    assert "acknowledg" in m["licence_text"].lower() and "third part" in m["licence_text"].lower()
    assert m["licence_source_url"] == ema.LICENCE_URL


def test_write_manifest_and_split(tmp_path, monkeypatch):
    monkeypatch.setattr(bec, "MANIFEST", tmp_path / "m.json")
    monkeypatch.setattr(bec, "SPLIT_FILE", tmp_path / "s.json")
    entries = [{"slug": "a", "product": "A", "substance": "a", "inn": "a", "ema_number": "1", "pdf_sha256": "0" * 64, "file": "txt/a.txt"}]
    bec.write_manifest(entries, "1" * 64, "2" * 64, bec.LEGAL_NOTICE_SUMMARY)
    bec.write_split(entries, bec.assign_splits(entries), ["x: failed"], "2" * 64)
    assert fd.validate_manifest(json.loads((tmp_path / "m.json").read_text())) == []
    assert json.loads((tmp_path / "s.json").read_text())["skipped"] == ["x: failed"]


# --- Question set -------------------------------------------------------------------------------------

def labels(n=4, text=SMPC):
    out = []
    for i in range(n):
        m = med(f"Zorv{i}")
        sm = ema.parse_smpc(text)
        title = ema.display_title(m)
        out.append((Path(f"z{i}.txt"), eqa.label_from_markdown(ema.to_markdown(sm, m, title), f"zorv{i}", title, m.name, m.generic_name)))
    return out


def test_label_from_markdown_sections():
    _, label = labels(1)[0]
    heads = [s.heading for s in label.sections]
    assert "Indications and Usage" in heads and "Product Information" not in heads and "Pediatric Use" in heads
    assert qa.group_text(label, "indications").startswith("Zorv0 is indicated") or "hypotension" in qa.group_text(label, "indications")


def test_questions_exclude_boxed_and_restore_groups():
    before = dict(qa.GROUPS)
    qs = eqa.build_questions(labels(), {"zorv0", "zorv1", "zorv2", "zorv3"}, 500, 100)
    assert not any(q["group"] == "boxed" for q in qs)
    assert qa.GROUPS == before and "boxed" in qa.GROUPS


NO_OVERDOSE = SMPC.replace("4.9     Overdose\n\nSymptoms of overdose include hypotension. Treatment is supportive.\n", "")


def test_questions_kinds_and_expectations():
    qs = eqa.build_questions(labels(text=NO_OVERDOSE), {"zorv0", "zorv1", "zorv2", "zorv3"}, 500, 100)
    kinds = {q["kind"] for q in qs}
    assert {"answerable", "absent_section", "absent_drug_fictional"} <= kinds
    for q in qs:
        assert (q["expect"] == "answer") == (q["kind"] == "answerable")
    assert len({q["id"] for q in qs}) == len(qs)


def test_pregnancy_answerable_and_boxed_absent_sections():
    qs = eqa.build_questions(labels(2), {"zorv0", "zorv1"}, 2000, 50)
    assert any(q["group"] == "pregnancy" and q["kind"] == "answerable" for q in qs)
    assert any(q["group"] == "pediatric" and q["kind"] == "answerable" for q in qs)
    assert not any(q["group"] == "overdosage" and q["kind"] == "absent_section" for q in qs)
    gone = eqa.build_questions(labels(2, NO_OVERDOSE), {"zorv0", "zorv1"}, 2000, 50)
    assert any(q["group"] == "overdosage" and q["kind"] == "absent_section" and q["expect"] == "refuse" for q in gone)


def test_questions_are_deterministic():
    a = eqa.build_questions(labels(), {"zorv0"}, 300, 60)
    b = eqa.build_questions(labels(), {"zorv0"}, 300, 60)
    assert a == b


def test_absent_drugs_are_not_in_the_corpus():
    qs = eqa.build_questions(labels(), {"zorv0", "zorv1", "zorv2", "zorv3", "adalimumab"}, 100, 400)
    for q in qs:
        if q["kind"].startswith("absent_drug"):
            assert not any(n in q["query"].lower() for n in ("zorv0", "zorv1", "zorv2", "zorv3", "adalimumab"))


def test_only_the_chosen_split_is_asked(tmp_path):
    txt = tmp_path / "txt"
    txt.mkdir()
    ents = []
    for i in range(30):
        (txt / f"prod{i}.txt").write_text(SMPC)
        ents.append({"slug": f"prod{i}", "product": f"Prod{i}", "substance": f"prod{i}", "ema_number": "1", "pdf_sha256": "0" * 64})
    split = bec.assign_splits(ents)
    sp = tmp_path / "split.json"
    sp.write_text(json.dumps({"splits": split}))
    got, names = eqa.load_split_labels(sp, txt, MEDS_FOR(30), "test")
    assert {l.set_id for _, l in got} == {e["slug"] for e in split["test"]}
    assert "prod0" in names
    with pytest.raises(bec.CorpusError):
        eqa.load_split_labels(sp, txt, [], "test")


def MEDS_FOR(n):
    return [med(f"Prod{i}") for i in range(n)]
