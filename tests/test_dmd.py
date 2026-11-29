"""dm+d importer, tested on a small synthetic release of the published file shape (no real release was read)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import import_dmd as dmd  # noqa: E402

from app import packs, regions  # noqa: E402

FIX = ROOT / "tests" / "fixtures" / "dmd"


@pytest.fixture()
def release(tmp_path):
    out = tmp_path / "rel"
    out.mkdir()
    for f in FIX.glob("*.xml"):
        (out / f.name).write_bytes(f.read_bytes())
    return out


def test_classify_by_file_prefix():
    found = dmd.classify([FIX])
    assert set(found) == {"vtm", "vmp", "amp", "ingredient", "lookup"}


def test_names_strengths_forms_routes():
    d = dmd.parse_dmd([FIX])
    assert set(d.vtms.values()) == {"Zorvane", "Quellamine"}
    v = d.vmps["7003"]
    assert dmd.strength_text(v) == "Quellamine hydrochloride: 10 mg per ml"
    assert v.form == "Solution for injection" and v.routes == ["Intravenous"]
    assert dmd.strength_text(d.vmps["7001"]) == "Zorvane: 250 mg"


def test_invalid_records_are_skipped():
    d = dmd.parse_dmd([FIX])
    assert "5003" not in d.vtms and "7004" not in d.vmps


def test_missing_required_files(tmp_path):
    with pytest.raises(dmd.DmdError):
        dmd.parse_dmd([tmp_path])
    only_vtm = tmp_path / "f_vtm2_1.xml"
    only_vtm.write_text("<VIRTUAL_THERAPEUTIC_MOIETIES/>")
    with pytest.raises(dmd.DmdError):
        dmd.parse_dmd([only_vtm])


def test_no_valid_vtm(release):
    (release / "f_vtm2_3000100.xml").write_text("<VIRTUAL_THERAPEUTIC_MOIETIES><VTM><VTMID>1</VTMID><NM>X</NM><INVALID>1</INVALID></VTM></VIRTUAL_THERAPEUTIC_MOIETIES>")
    with pytest.raises(dmd.DmdError):
        dmd.parse_dmd([release])


def test_bad_strength_is_reported_not_guessed(release):
    p = release / "f_vmp2_3000100.xml"
    p.write_text(p.read_text().replace("<STRNT_NMRTR_VAL>250</STRNT_NMRTR_VAL>", "<STRNT_NMRTR_VAL>abc</STRNT_NMRTR_VAL>"))
    d = dmd.parse_dmd([release])
    assert any("not a number" in w for w in d.problems)
    assert dmd.strength_text(d.vmps["7001"]) == ""


def test_negative_strength_is_not_a_number(release):
    p = release / "f_vmp2_3000100.xml"
    p.write_text(p.read_text().replace("<STRNT_NMRTR_VAL>250</STRNT_NMRTR_VAL>", "<STRNT_NMRTR_VAL>-5</STRNT_NMRTR_VAL>"))
    assert dmd.strength_text(dmd.parse_dmd([release]).vmps["7001"]) == ""


def test_nameless_records_reported(release):
    p = release / "f_vtm2_3000100.xml"
    p.write_text(p.read_text().replace("<VTM><VTMID>5001</VTMID><NM>Zorvane</NM></VTM>", "<VTM><VTMID>5001</VTMID></VTM>"))
    d = dmd.parse_dmd([release])
    assert any("VTM without" in w for w in d.problems) and "5001" not in d.vtms


def test_doctype_and_entities_refused(release):
    evil = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "boom">]><VIRTUAL_THERAPEUTIC_MOIETIES><VTM><VTMID>1</VTMID><NM>&a;</NM></VTM></VIRTUAL_THERAPEUTIC_MOIETIES>'
    (release / "f_vtm2_3000100.xml").write_text(evil)
    with pytest.raises(dmd.DmdError):
        dmd.parse_dmd([release])


def test_malformed_and_empty_xml(release):
    (release / "f_vtm2_3000100.xml").write_text("<a><b></a>")
    with pytest.raises(dmd.DmdError):
        dmd.parse_dmd([release])
    (release / "f_vtm2_3000100.xml").write_text("")
    with pytest.raises(dmd.DmdError):
        dmd.parse_dmd([release])


def test_documents_one_per_ingredient():
    docs = dmd.documents(dmd.parse_dmd([FIX]))
    assert sorted(t for t, _ in docs.values()) == ["Quellamine (dm+d)", "Zorvane (dm+d)"]


def test_markdown_says_it_is_not_dosing_advice_and_has_no_codes():
    docs = dmd.documents(dmd.parse_dmd([FIX]))
    for _, md in docs.values():
        assert "not dosing advice" in md and "## Dosage and Administration" not in md
        assert "## Dosage Forms and Strengths" in md
        assert not re.search(r"\b(?:50\d\d|70\d\d|90\d\d|258684004)\b", md)


def test_brands_have_strength_stripped():
    assert dmd.brand_of("Zorvex 250mg tablets (Fictional Pharma Ltd)") == "Zorvex"
    assert dmd.brand_of("Co-amoxiclav 500/125 tablets") == "Co-amoxiclav"
    assert dmd.brand_of("500mg tablets") == "500mg tablets"


def test_register_contents_and_status(tmp_path, monkeypatch):
    reg = dmd.build_register(dmd.parse_dmd([FIX]), "1.0.0")
    assert {"Zorvane", "Quellamine", "Zorvex", "Quellamine hydrochloride"} <= set(reg["names"])
    assert "Withdrawnium" not in reg["names"]
    assert reg["register"] == regions.load("UK").approval_register
    (tmp_path / "uk.json").write_text(json.dumps(reg))
    monkeypatch.setenv("GC_REGISTER_DIR", str(tmp_path))
    regions.reset_caches()
    try:
        uk = regions.load("UK")
        assert uk.register_status("zorvane") == "registered" and uk.register_status("Madeupium") == "not_registered"
    finally:
        regions.reset_caches()


def test_pack_meta_authority_and_region():
    m = dmd.pack_meta("uk-dmd", "1.0.0", "Pub", "OGL v3 (unconfirmed)")
    assert regions.authority_region(m["authority"]) == "UK" and m["region"] == "UK" and m["licence"] == "OGL v3 (unconfirmed)"


def test_build_pack_and_register(tmp_path):
    out = tmp_path / "uk.gcpack"
    reg = tmp_path / "uk.json"
    res = dmd.build([FIX], out, dmd.pack_meta("uk-dmd-test", "1.0.0", "Pub", "test licence", True), None, reg)
    assert res["documents"] == 2 and res["vmps"] == 3 and reg.exists()
    info = packs.inspect_pack(out)
    assert info["authority"] == "dm+d" and info["region"] == "UK" and info["synthetic"] is True
    evalcases = json.loads(packs.read_archive(out).files["eval.json"])
    assert any(c["expect"] == "refuse" for c in evalcases)


def test_cli(tmp_path, capsys):
    rc = dmd.main([str(FIX), "--out", str(tmp_path / "o.gcpack"), "--name", "uk-dmd-cli", "--version", "1.0.0", "--publisher", "Pub",
                   "--licence", "test", "--register-out", str(tmp_path / "uk.json")])
    assert rc == 0 and "Confirm the licence" in capsys.readouterr().out
    assert dmd.main([str(tmp_path / "nothing"), "--out", str(tmp_path / "x.gcpack"), "--name", "uk-x", "--version", "1.0.0",
                     "--publisher", "Pub", "--licence", "t"]) == 1


def test_no_download_code_in_importers():
    for name in ("import_dmd.py", "import_ema_smpc.py"):
        src = (ROOT / "scripts" / name).read_text()
        assert "urllib" not in src and "requests" not in src and "http.client" not in src
