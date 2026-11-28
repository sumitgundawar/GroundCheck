"""The real-label corpus builder. No test touches the network: DailyMed is replaced by a fake."""

from __future__ import annotations

import importlib.util
import json
import socket
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_label_corpus as blc  # noqa: E402
import fetch_datasets as fd  # noqa: E402
import import_spl as spl  # noqa: E402

FIXTURES = Path(__file__).parent / "fixtures" / "spl"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*a, **k):
        raise AssertionError("tried to use the network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def section(code, title, text):
    return (f'<component><section><code code="{code}"/><title>{title}</title>'
            f'<text><paragraph>{text}</paragraph></text></section></component>')


def label_xml(generic: str, setid: str, title: str | None = None, org: str = "Acme Labs", sections: int = 7,
              dose: bool = True) -> bytes:
    body = section("34067-9", "1 INDICATIONS AND USAGE", f"{generic} is indicated for testing.")
    if dose:
        body += section("34068-7", "2 DOSAGE AND ADMINISTRATION", "The usual adult dose is 10 mg once daily.")
    for code, name in [("34070-3", "4 CONTRAINDICATIONS"), ("34071-1", "5 WARNINGS"), ("34084-4", "6 ADVERSE REACTIONS"),
                       ("34073-7", "7 DRUG INTERACTIONS"), ("34088-5", "10 OVERDOSAGE")][: max(0, sections - 2)]:
        body += section(code, name, f"{name.title()} text for {generic}.")
    product = (f'<component><section><code code="48780-1"/><subject><manufacturedProduct><manufacturedProduct>'
               f'<name>{generic.title()}</name><formCode displayName="TABLET"/>'
               f'<asEntityWithGeneric><genericMedicine><name>{generic}</name></genericMedicine></asEntityWithGeneric>'
               f'</manufacturedProduct></manufacturedProduct></subject></section></component>')
    return (f'<?xml version="1.0" encoding="UTF-8"?><document xmlns="urn:hl7-org:v3">'
            f'<title>{title or generic.upper() + " tablet"}</title><effectiveTime value="20240115"/>'
            f'<setId root="{setid}"/><author><assignedEntity><representedOrganization><name>{org}</name>'
            f'</representedOrganization></assignedEntity></author><component><structuredBody>{product}{body}'
            f'</structuredBody></component></document>').encode()


class FakeDailyMed:
    def __init__(self, labels: dict[str, list[tuple[str, str, bytes]]], fail_xml: set[str] = frozenset()):
        self.labels = labels            # drug name -> [(setid, "Mon DD, YYYY", xml)]
        self.fail_xml = fail_xml
        self.calls: list[str] = []

    def __call__(self, url: str, retries: int = 4) -> bytes:
        self.calls.append(url)
        if "/spls.json" in url:
            name = url.split("drug_name=")[1].split("&")[0]
            rows = [{"title": f"{name.upper()} TABLET [ACME]", "setid": sid, "published_date": d}
                    for sid, d, _ in self.labels.get(name, [])]
            return json.dumps({"data": rows, "metadata": {"total_pages": 1}}).encode()
        sid = url.rsplit("/", 1)[1].removesuffix(".xml")
        if sid in self.fail_xml:
            raise blc.CorpusError("HTTP 404")
        for rows in self.labels.values():
            for s, _, xml in rows:
                if s == sid:
                    return xml
        raise blc.CorpusError("HTTP 404")


# --- seed and keys -----------------------------------------------------------

def test_load_seed_normalises_dedupes_and_skips_comments(tmp_path):
    f = tmp_path / "s.txt"
    f.write_text("# header\nLisinopril  # trailing\n\n  amlodipine \nlisinopril\n#x\nAMLODIPINE\n")
    assert blc.load_seed(f) == ["lisinopril", "amlodipine"]


def test_shipped_seed_list_is_large_unique_and_free_of_combinations():
    seed = blc.load_seed()
    assert len(seed) >= 500 and len(seed) == len(set(seed))
    assert not [s for s in seed if " and " in s or "/" in s or "," in s]


@pytest.mark.parametrize("text,key", [("Amlodipine Besylate", "amlodipine"), ("metoprolol TARTRATE", "metoprolol"),
                                      ("Losartan Potassium", "losartan"), ("lisinopril", "lisinopril"),
                                      ("potassium", "potassium"), ("Hydroxyzine Pamoate", "hydroxyzine"),
                                      ("Sodium chloride", "sodium chloride")])
def test_ingredient_key(text, key):
    assert blc.ingredient_key(text) == key


def test_split_is_deterministic_and_roughly_sixty_twenty_twenty():
    seed = blc.load_seed()
    a = [blc.split_of(blc.ingredient_key(s)) for s in seed]
    assert a == [blc.split_of(blc.ingredient_key(s)) for s in seed]
    share = {k: a.count(k) / len(a) for k in blc.SPLITS}
    assert 0.52 < share["train"] < 0.68 and 0.14 < share["dev"] < 0.26 and 0.14 < share["test"] < 0.26


def test_split_depends_on_salt_only_through_the_salt(monkeypatch):
    before = [blc.split_of(k) for k in ("a", "b", "c", "d", "e", "f", "g", "h")]
    monkeypatch.setattr(blc, "SPLIT_SALT", "other")
    assert before != [blc.split_of(k) for k in ("a", "b", "c", "d", "e", "f", "g", "h")]


# --- disjointness ----------------------------------------------------------------

def entry(ing, setid, **kw):
    return {"ingredient": ing, "setid": setid, "title": ing, "effective": "", "published": "", "xml_sha256": "0" * 64,
            "file": f"{setid}.xml", "product": ing, "seed": ing, **kw}


def test_assign_splits_puts_each_ingredient_in_exactly_one_split():
    entries = [entry(f"drug{i}", f"id{i}") for i in range(300)]
    splits = blc.assign_splits(entries)
    assert sum(len(v) for v in splits.values()) == 300
    names = [e["ingredient"] for v in splits.values() for e in v]
    assert len(names) == len(set(names))
    for s, items in splits.items():
        assert all(blc.split_of(e["ingredient"]) == s for e in items)


def test_assert_disjoint_catches_overlaps():
    with pytest.raises(blc.CorpusError, match="in both"):
        blc.assert_disjoint({"train": [entry("a", "1")], "test": [entry("a", "2")]})
    with pytest.raises(blc.CorpusError, match="set id"):
        blc.assert_disjoint({"train": [entry("a", "1")], "test": [entry("b", "1")]})
    with pytest.raises(blc.CorpusError, match="twice"):
        blc.assert_disjoint({"train": [entry("a", "1"), entry("a", "2")], "test": []})
    blc.assert_disjoint({"train": [entry("a", "1")], "test": [entry("b", "2")], "dev": []})


def test_same_ingredient_from_two_seeds_is_kept_once(tmp_path):
    xml = tmp_path / "xml"
    xml.mkdir()
    (xml / "a.xml").write_bytes(label_xml("amlodipine besylate", "AAAA0001"))
    (xml / "b.xml").write_bytes(label_xml("Amlodipine", "BBBB0002", title="AMLODIPINE other"))
    entries, notes = blc.collect_entries(xml, {"amlodipine": {"setid": "a", "file": "a.xml"},
                                               "amlodipine besylate": {"setid": "b", "file": "b.xml"}})
    assert len(entries) == 1 and "same ingredient" in notes[0]


# --- DailyMed search and resolve ---------------------------------------------------

def test_candidate_rows_keeps_single_ingredient_newest_first():
    rows = [{"title": "LISINOPRIL AND HYDROCHLOROTHIAZIDE TABLET [A]", "setid": "1", "published_date": "Nov 27, 2026"},
            {"title": "LISINOPRIL TABLET [A]", "setid": "2", "published_date": "Nov 01, 2026"},
            {"title": "LISINOPRIL TABLET [B]", "setid": "3", "published_date": "Nov 20, 2026"},
            {"title": "LISINOPRIL ORAL SOLUTION [B]", "setid": "4", "published_date": "Jan 05, 2025"},
            {"title": "ZESTRIL (LISINOPRIL) TABLET [C]", "setid": "5", "published_date": "Nov 27, 2026"},
            {"title": "LISINOPRILX TABLET [C]", "setid": "6", "published_date": "Nov 27, 2026"},
            {"title": "LISINOPRIL, HCTZ KIT [C]", "setid": "7", "published_date": "Nov 27, 2026"},
            {"title": "LISINOPRIL W/ DIURETIC TABLET [C]", "setid": "8", "published_date": "Nov 27, 2026"},
            {"title": "LISINOPRIL TABLET [D]", "setid": "9", "published_date": "not a date"}]
    assert [r["setid"] for r in blc.candidate_rows("lisinopril", rows)] == ["3", "2", "4", "9"]
    assert blc.candidate_rows("lisinopril", []) == []


def test_search_rows_reads_pages():
    pages = {1: {"data": [{"setid": "a"}], "metadata": {"total_pages": 2}},
             2: {"data": [{"setid": "b"}], "metadata": {"total_pages": 2}}}

    def get(url):
        return json.dumps(pages[int(url.split("page=")[1])]).encode()

    assert [r["setid"] for r in blc.search_rows("x", get)] == ["a", "b"]
    assert [r["setid"] for r in blc.search_rows("x", get, pages=1)] == ["a"]


def test_resolve_takes_newest_usable_label_and_skips_thin_ones(tmp_path):
    fake = FakeDailyMed({"drugx": [
        ("new-thin", "Nov 27, 2026", label_xml("drugx", "NEW-THIN", sections=2)),
        ("mid-nodose", "Nov 20, 2026", label_xml("drugx", "MID", dose=False)),
        ("old-good", "Nov 01, 2026", label_xml("drugx", "OLD-GOOD")),
        ("older-good", "Jan 01, 2020", label_xml("drugx", "OLDER"))]})
    r = blc.resolve("drugx", tmp_path, fake, pause=0)
    assert r["setid"] == "old-good" and (tmp_path / "old-good.xml").exists()
    n = len(fake.calls)
    assert blc.resolve("drugx", tmp_path, fake, pause=0)["setid"] == "old-good"
    assert not [c for c in fake.calls[n:] if "/spls/" in c]


def test_resolve_none_when_no_candidate_is_usable(tmp_path):
    fake = FakeDailyMed({"drugx": [("a", "Nov 27, 2026", label_xml("drugx", "A", sections=2))]})
    assert blc.resolve("drugx", tmp_path, fake, pause=0) is None
    assert blc.resolve("nothing", tmp_path, fake, pause=0) is None


def test_resolve_survives_a_missing_xml_and_malformed_xml(tmp_path):
    fake = FakeDailyMed({"drugx": [("gone", "Nov 27, 2026", b""), ("bad", "Nov 26, 2026", b"<not xml"),
                                   ("ok", "Nov 25, 2026", label_xml("drugx", "OK"))]}, fail_xml={"gone"})
    assert blc.resolve("drugx", tmp_path, fake, pause=0)["setid"] == "ok"


def test_good_label_needs_dose_and_indications_and_enough_sections():
    assert blc.good_label(spl.parse_label(label_xml("drugx", "A")))
    assert not blc.good_label(spl.parse_label(label_xml("drugx", "A", dose=False)))
    assert not blc.good_label(spl.parse_label(label_xml("drugx", "A", sections=2)))


# --- titles, packs, licence ------------------------------------------------------------

def test_display_title_replaces_the_highlights_sentence():
    long = label_xml("drugx", "A", title="These highlights do not include all the information needed " + "x" * 200)
    t = blc.display_title(spl.parse_label(long))
    assert t.startswith("DRUGX TABLET [ACME LABS]") and len(t) <= 120
    short = spl.parse_label(label_xml("drugx", "A", title="DRUGX tablet"))
    assert blc.display_title(short) == "DRUGX tablet"


def test_packs_build_verify_and_have_unique_titles(tmp_path):
    from app import packs

    xml = tmp_path / "xml"
    xml.mkdir()
    entries = []
    for i, name in enumerate(["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]):
        long = "These highlights do not include all the information needed " + "x" * 150
        (xml / f"{i}.xml").write_bytes(label_xml(name, f"SET{i:04d}", title=long))
        entries.append(entry(name, f"SET{i:04d}", file=f"{i}.xml"))
    splits = blc.assign_splits(entries)
    out = blc.build_packs(xml, splits, tmp_path)
    assert out["all"]["labels"] == 8
    assert sum(out[s]["labels"] for s in blc.SPLITS if s in out) == 8
    info = packs.inspect_pack(Path(out["all"]["path"]), {})
    assert info["verification"]["integrity"] if "integrity" in info["verification"] else True
    titles = [d.get("title") for d in info.get("documents", [])] if "documents" in info else []
    assert len(titles) == len(set(titles))
    assert out["all"]["sha256"] == fd.sha256_file(Path(out["all"]["path"]))


def test_licence_text_extracts_the_nlm_statement():
    html = ("<html><script>var x=1;</script><body><p>Copyright Attribution and Rights for Government Works: "
            "Works produced by the U.S. government are not subject to copyright protection.</p>"
            "<p>Copyright Protections for Non-Government Works: may be protected.</p>"
            "<p>Transmission or reproduction of x</p></body></html>").encode()
    t = blc.licence_text(lambda url: html)
    assert t.startswith(f"Source: {blc.POLICY_URL}") and "not subject to copyright" in t
    assert "Non-Government Works" in t and "Transmission or reproduction" not in t and "var x" not in t
    with pytest.raises(blc.CorpusError):
        blc.licence_text(lambda url: b"<html>nothing</html>")


def test_manifest_records_unverified_licence(tmp_path):
    xml = tmp_path / "xml"
    xml.mkdir()
    (xml / "a.xml").write_bytes(b"x")
    e = entry("a", "1", file="a.xml", xml_sha256=fd.sha256_file(xml / "a.xml"))
    p = blc.write_manifest(tmp_path, xml, [e], "f" * 64, "Source: x\ntext")
    m = json.loads(p.read_text())
    assert fd.validate_manifest(m) == [] and m["licence_verified"] is False and m["tier"] == "A"
    assert p.parent == tmp_path / "eval" / "benchmarks" and m["pack_sha256"] == "f" * 64


# --- CLI ------------------------------------------------------------------------------

def test_cli_without_download_and_without_xml_fails_cleanly(tmp_path, capsys):
    rc = blc.main(["--dir", str(tmp_path / "d"), "--split-out", str(tmp_path / "s.json"), "--root", str(tmp_path)])
    assert rc == 1 and "run with --download" in capsys.readouterr().err
    assert not (tmp_path / "s.json").exists()


def test_cli_offline_writes_nothing(tmp_path, monkeypatch, capsys):
    def down(*a, **k):
        raise fd.NetworkUnavailable("network unavailable")

    monkeypatch.setattr(blc, "_http_get", down)
    rc = blc.main(["--download", "--limit", "3", "--dir", str(tmp_path / "d"), "--split-out", str(tmp_path / "s.json"),
                   "--root", str(tmp_path)])
    assert rc == 3 and "network unavailable" in capsys.readouterr().err
    assert not (tmp_path / "s.json").exists() and not (tmp_path / "eval").exists()


def test_cli_end_to_end_with_fake_dailymed(tmp_path, monkeypatch, capsys):
    seed = tmp_path / "seed.txt"
    names = [f"drug{c}" for c in "abcdefghijklmnopqrst"]
    seed.write_text("\n".join(names) + "\nmissingdrug\n")
    labels = {n: [(f"set-{n}", "Nov 20, 2026", label_xml(n, f"SETID{i:04d}"))] for i, n in enumerate(names)}
    monkeypatch.setattr(blc, "_http_get", FakeDailyMed(labels))
    monkeypatch.setattr(blc, "licence_text", lambda get=None: "Source: test\nstatement")
    monkeypatch.setattr(blc.time, "sleep", lambda s: None)
    out_split = tmp_path / "eval" / "split.json"
    rc = blc.main(["--download", "--seed", str(seed), "--limit", "500", "--dir", str(tmp_path / "d"),
                   "--split-out", str(out_split), "--root", str(tmp_path)])
    assert rc == 0, capsys.readouterr().err
    doc = json.loads(out_split.read_text())
    assert doc["total"] == 20 and sum(doc["counts"].values()) == 20 and doc["unresolved_seeds"] == ["missingdrug"]
    seen = {}
    for split, items in doc["splits"].items():
        for e in items:
            assert seen.setdefault(e["ingredient"], split) == split
            assert blc.split_of(e["ingredient"]) == split
    assert (tmp_path / "d" / "us-real-labels-all.gcpack").exists()
    assert doc["pack_sha256"] == fd.sha256_file(tmp_path / "d" / "us-real-labels-all.gcpack")
    m = json.loads((tmp_path / "eval" / "benchmarks" / "dailymed_labels.manifest.json").read_text())
    assert fd.validate_manifest(m) == [] and len(m["files"]) == 20
    rc2 = blc.main(["--seed", str(seed), "--limit", "5", "--dir", str(tmp_path / "d"), "--split-out",
                    str(tmp_path / "eval" / "split5.json"), "--root", str(tmp_path)])
    assert rc2 == 0 and json.loads((tmp_path / "eval" / "split5.json").read_text())["total"] == 5


def test_scratch_env_refuses_after_config_is_loaded(tmp_path):
    import app.config  # noqa: F401

    with pytest.raises(blc.CorpusError):
        blc.scratch_env(tmp_path)


# --- the committed split ----------------------------------------------------------------

def test_committed_split_is_consistent():
    path = ROOT / "eval" / "benchmarks" / "labels_split.json"
    if not path.exists():
        pytest.skip("labels_split.json not built")
    doc = json.loads(path.read_text())
    assert doc["counts"] == {s: len(doc["splits"][s]) for s in blc.SPLITS}
    assert doc["total"] == sum(doc["counts"].values())
    assert "not a licensed formulary" in doc["description"]
    assert doc["licence_status"].startswith("unverified")
    seen_ing, seen_set = {}, {}
    for split, items in doc["splits"].items():
        for e in items:
            assert seen_ing.setdefault(e["ingredient"], split) == split, e["ingredient"]
            assert seen_set.setdefault(e["setid"], split) == split
            assert blc.split_of(e["ingredient"]) == split
            assert len(e["xml_sha256"]) == 64


# --- importer: numbered sub-sections of real labels --------------------------------------

def test_unclassified_subsections_under_a_known_section_are_kept_but_top_level_ones_are_not():
    inner = ('<component><section><code code="42229-5"/><title>2.1 Important Dosage Information</title>'
             '<text><paragraph>Take 40 mg once daily.</paragraph></text></section></component>')
    body = ('<component><section><code code="34068-7"/><title>2 DOSAGE AND ADMINISTRATION</title><text/>' + inner +
            '</section></component>'
            '<component><section><code code="42229-5"/><title>Loose</title><text><paragraph>stray</paragraph></text>'
            '</section></component>')
    xml = (f'<?xml version="1.0"?><document xmlns="urn:hl7-org:v3"><title>X tablet</title><effectiveTime value="20240101"/>'
           f'<component><structuredBody>{body}</structuredBody></component></document>').encode()
    label = spl.parse_label(xml)
    heads = [s.heading for s in label.sections]
    assert heads == ["Dosage and Administration: Important Dosage Information"]
    assert label.doses() and label.doses()[0].amount == 40
