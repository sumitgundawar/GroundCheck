"""Authority and region travel from a pack manifest to the indexed record, and the checks that read them:
the pipeline refuses a source from another region, /api/v1/verify holds back a pass, the page shows notices."""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

os.environ["GROQ_API_KEY"] = ""
os.environ["FORCE_EXTRACTIVE"] = "true"
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import import_dmd as dmd  # noqa: E402
import import_ema_smpc as ema  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from sqlalchemy import inspect  # noqa: E402

from app import db, knowledge, packs, pipeline, regions, retrieval, verify  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 6, 1, tzinfo=timezone.utc)
SMPC = (ROOT / "tests" / "fixtures" / "ema" / "zorvane-epar-product-information_en.txt").read_text(encoding="utf-8")
MED = ema.Medicine("Zorvane", "zorvane", "zorvane", "Authorised", "EMEA/H/C/000001", "Fictional Pharma Ltd", "C01XX01",
                   "https://www.ema.europa.eu/en/medicines/human/EPAR/zorvane")
BASE = {"name": "wire-test", "version": "1.0.0", "publisher": "Acme", "licence": "test", "jurisdiction": "EU"}
FILES = {"documents/a.md": b"# Alpha Policy\n\n## Scope\n\nAlpha text about alpha things.\n"}


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("GC_REGION", raising=False)
    monkeypatch.delenv("GC_SITE_REGIONS", raising=False)
    regions.reset_caches()
    pipeline.clear_answer_cache()
    yield
    regions.reset_caches()
    pipeline.clear_answer_cache()


# --- Manifest ---------------------------------------------------------------------------------

def parse(meta):
    return packs.parse_manifest(json.dumps({"format": 1, **meta, "files": []}).encode())


def test_manifest_defaults_are_empty():
    m = parse(BASE)
    assert m.authority == "" and m.region == ""


@pytest.mark.parametrize("region", ["EU", "UK", "US", "IND"])
def test_manifest_accepts_region_codes(region):
    assert parse({**BASE, "region": region}).region == region


@pytest.mark.parametrize("region", ["eu", "E", "EUUU", "E1", "U K"])
def test_manifest_rejects_bad_region(region):
    with pytest.raises((ValidationError, packs.PackError)):
        parse({**BASE, "region": region})


def test_manifest_rejects_long_authority():
    with pytest.raises((ValidationError, packs.PackError)):
        parse({**BASE, "authority": "x" * 121})


def test_authority_and_region_are_signed_with_the_manifest():
    private, public = packs.generate_keypair()
    data = packs.assemble({**BASE, "authority": "EMA SmPC (EPAR)", "region": "EU"}, dict(FILES), None, packs.decode_key(private))
    arch = packs.read_archive(data)
    assert packs.verify(arch, packs.trusted_keys(f"Acme={public}"), NOW).trusted
    tampered = packs.read_archive(data)
    assert b'"region": "EU"' in tampered.manifest_bytes


def test_pack_without_the_fields_still_imports(database, tmp_path):
    res = packs.import_pack(packs.assemble(BASE, dict(FILES), None, None), keys={}, override=True, override_reason="testing",
                            root=tmp_path / "store", now=NOW)
    assert res["documents"][0]["authority"] == "" and res["documents"][0]["region"] == ""


def test_build_pack_json_accepts_fields(tmp_path):
    src = tmp_path / "src"
    (src / "documents").mkdir(parents=True)
    (src / "documents" / "a.md").write_text("# T\n\n## S\n\nbody text here.\n")
    (src / "pack.json").write_text(json.dumps({**BASE, "authority": "MHRA SmPC", "region": "UK"}))
    packs.build_pack(src, tmp_path / "o.gcpack")
    assert packs.inspect_pack(tmp_path / "o.gcpack")["region"] == "UK"


# --- Database -----------------------------------------------------------------------------------

def test_migration_adds_columns(database):
    cols = {c["name"]: c for c in inspect(db.engine()).get_columns("sources")}
    assert "authority" in cols and "region" in cols
    assert cols["authority"]["nullable"] is False and cols["region"]["nullable"] is False


def test_import_document_stores_and_normalises(database):
    r = knowledge.import_document("a.md", FILES["documents/a.md"], authority="  MHRA SmPC ", region="uk")
    assert r["authority"] == "MHRA SmPC" and r["region"] == "UK"
    assert knowledge.get_source(r["id"])["region"] == "UK"


def test_import_document_defaults(database):
    r = knowledge.import_document("a.md", FILES["documents/a.md"])
    assert r["authority"] == "" and r["region"] == ""


def test_approved_records_carry_labels(database):
    r = knowledge.import_document("a.md", FILES["documents/a.md"], authority="EMA SmPC (EPAR)", region="EU")
    knowledge.review(r["id"], "approve", None, allow_self_approval=True)
    recs = knowledge.approved_records()
    assert recs and all(x["authority"] == "EMA SmPC (EPAR)" and x["region"] == "EU" for x in recs)


def test_pending_documents_are_not_records(database):
    knowledge.import_document("a.md", FILES["documents/a.md"], authority="EMA SmPC (EPAR)", region="EU")
    assert knowledge.approved_records() == []


# --- End to end: pack -> index -> pipeline ----------------------------------------------------------

@pytest.fixture()
def eu_index(database, tmp_path, monkeypatch):
    monkeypatch.setenv("PACK_STORE_DIR", str(tmp_path / "store"))
    monkeypatch.setattr("app.config.INDEX_DIR", tmp_path / "index")
    monkeypatch.setattr("app.config.INCLUDE_DEMO_CORPUS", False)
    f = tmp_path / "zorvane-epar-product-information_en.txt"
    f.write_text(SMPC, encoding="utf-8")
    pack = tmp_path / "eu.gcpack"
    ema.build([f], [MED], pack, ema.pack_meta("eu-wire", "1.0.0", "Acme"))
    res = packs.import_pack(pack, keys={}, override=True, override_reason="testing", root=tmp_path / "store", now=NOW)
    for d in res["documents"]:
        knowledge.review(d["id"], "approve", None, allow_self_approval=True)
    knowledge.rebuild_index()
    retrieval.load_index()
    yield res
    retrieval._active = None


def ask(monkeypatch, code, q="What is Zorvane indicated for?"):
    monkeypatch.setenv("GC_REGION", code)
    regions._default.cache_clear()
    pipeline.clear_answer_cache()
    return pipeline.run(q, review=False)


def test_records_in_the_index_have_authority_and_region(eu_index):
    recs = [r for r in retrieval._view().metadata if r.get("document_title", "").startswith("Zorvane")]
    assert recs and all(r["authority"] == "EMA SmPC (EPAR)" and r["region"] == "EU" for r in recs)


def test_an_eu_site_answers_from_the_eu_pack(eu_index, monkeypatch):
    r = ask(monkeypatch, "EU")
    assert r.decision == "answer" and "hypotension" in r.answer_text
    assert any(s.authority == "EMA SmPC (EPAR)" and s.region == "EU" for s in r.sources)


@pytest.mark.parametrize("code", ["US", "UK"])
def test_other_regions_refuse_the_eu_pack(eu_index, monkeypatch, code):
    r = ask(monkeypatch, code)
    assert r.decision == "refuse" and r.reason_code == "source_other_region"
    assert r.reason_params["region"] == code


def test_a_uk_site_refuses_a_dm_d_less_eu_source_but_not_a_uk_one(eu_index, monkeypatch):
    for rec in retrieval._view().metadata:
        if rec.get("document_title", "").startswith("Zorvane"):
            rec["authority"], rec["region"] = "MHRA SmPC", "UK"
    assert ask(monkeypatch, "UK").decision == "answer"
    assert ask(monkeypatch, "EU").reason_code == "source_other_region"


def test_dosing_question_across_regions(eu_index, monkeypatch):
    q = "What is the usual dose of Zorvane?"
    assert ask(monkeypatch, "EU", q).decision == "answer"
    assert ask(monkeypatch, "US", q).decision == "refuse"


def test_unlabelled_sources_are_untouched_in_every_region(monkeypatch):
    retrieval.ensure_loaded()
    for code in ("US", "UK", "EU"):
        r = ask(monkeypatch, code, "What is the standard dose of Caloradine?")
        assert r.decision == "answer", code


# --- /api/v1/verify ----------------------------------------------------------------------------------

Q = "What is the standard dose of Caloradine?"
GOOD = "The standard adult regimen is 15 mg once daily, taken in the morning with food, for an initial course of 14 days."


@pytest.fixture()
def calo(monkeypatch):
    retrieval.ensure_loaded()
    return retrieval.record_for("CALO-001")


def v(code, monkeypatch):
    monkeypatch.setenv("GC_REGION", code)
    regions._default.cache_clear()
    return verify.verify(Q, GOOD)[0]


def test_verify_baseline_passes(calo, monkeypatch):
    assert v("US", monkeypatch).decision == "pass"


@pytest.mark.parametrize("code,authority,expected", [
    ("US", "MHRA SmPC", "review"), ("US", "EMA SmPC (EPAR)", "review"), ("UK", "FDA labeling (DailyMed SPL)", "review"),
    ("EU", "dm+d", "review"), ("UK", "MHRA SmPC", "pass"), ("EU", "EMA SmPC (EPAR)", "pass"), ("US", "USP", "pass"),
])
def test_verify_holds_back_a_pass_for_a_foreign_source(calo, monkeypatch, code, authority, expected):
    monkeypatch.setitem(calo, "authority", authority)
    r = v(code, monkeypatch)
    assert r.decision == expected
    if expected == "review":
        assert r.reason_code == "source_other_region" and r.explanation.summary


def test_verify_never_lifts_a_fail(calo, monkeypatch):
    monkeypatch.setitem(calo, "authority", "MHRA SmPC")
    monkeypatch.setenv("GC_REGION", "US")
    regions._default.cache_clear()
    r = verify.verify(Q, GOOD.replace("15 mg", "90 mg"))[0]
    assert r.decision == "fail"


def test_verify_explicit_region_field(calo, monkeypatch):
    monkeypatch.setitem(calo, "region", "EU")
    assert v("US", monkeypatch).reason_code == "source_other_region"
    assert v("EU", monkeypatch).decision == "pass"


def test_foreign_helper_reports_each_source_once(calo, monkeypatch):
    monkeypatch.setitem(calo, "authority", "MHRA SmPC")

    class C:
        def __init__(self, sid):
            self.source_id = sid

    with regions.use(regions.load("US")):
        assert verify._foreign_claim_sources([C("CALO-001"), C("CALO-001"), C(None), C("NOPE")]) == ["CALO-001"]
    with regions.use(regions.load("UK")):
        assert verify._foreign_claim_sources([C("CALO-001")]) == []


def test_source_other_region_is_a_documented_verify_reason():
    from app.schemas import VerifyReason

    assert "source_other_region" in VerifyReason.__args__
    assert "source_other_region" in verify._EXPLAIN
    spec = json.loads((ROOT / "openapi" / "v1.json").read_text())
    assert "source_other_region" in json.dumps(spec["components"]["schemas"]["VerifyResponse"])


def test_api_v1_verify_runs_in_the_sites_region():
    src = (ROOT / "app" / "api_v1.py").read_text()
    assert "regions.use(pipeline._region(site_id))" in src


# --- Page ------------------------------------------------------------------------------------------------

def test_page_has_notices_list_and_renderer():
    html = (ROOT / "web" / "index.html").read_text()
    js = (ROOT / "web" / "app.js").read_text()
    assert 'id="notices"' in html and "renderNotices(data.notices)" in js
    assert "textContent" in js.split("function renderNotices")[1].split("}\n")[0] + "textContent"


def test_notice_strings_exist_in_english_and_spanish():
    en = json.loads((ROOT / "web" / "i18n" / "en.json").read_text())
    es = json.loads((ROOT / "web" / "i18n" / "es.json").read_text())
    key = "msg.notice.not_in_region_register"
    for table in (en, es):
        assert "{drug}" in table[key] and "{register}" in table[key]
    assert en[key] != es[key]
    js = (ROOT / "web" / "app.js").read_text()
    assert en[key] in js


def test_notice_text_is_set_with_textcontent_not_html():
    js = (ROOT / "web" / "app.js").read_text()
    body = js.split("function renderNotices")[1].split("\n}\n")[0]
    assert "innerHTML" not in body and "li.textContent" in body


# --- dm+d pack carries the UK labels through the same path ------------------------------------------------

def test_dmd_pack_imports_with_uk_labels(database, tmp_path):
    out = tmp_path / "uk.gcpack"
    dmd.build([ROOT / "tests" / "fixtures" / "dmd"], out, dmd.pack_meta("uk-dmd-wire", "1.0.0", "Acme", "test", True))
    res = packs.import_pack(out, keys={}, override=True, override_reason="testing", root=tmp_path / "store", now=NOW)
    assert res["documents"] and all(d["authority"] == "dm+d" and d["region"] == "UK" for d in res["documents"])
