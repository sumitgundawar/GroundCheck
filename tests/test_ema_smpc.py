"""EMA SmPC importer: section reading by number, mapping to GroundCheck headings, pack metadata and licence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import import_ema_smpc as ema  # noqa: E402

from app import packs, regions  # noqa: E402

F = ROOT / "tests" / "fixtures" / "ema"
EN = (F / "zorvane-epar-product-information_en.txt").read_text(encoding="utf-8")
ES = (F / "zorvane-epar-product-information_es.txt").read_text(encoding="utf-8")
BARE = (F / "bare_numbers.txt").read_text(encoding="utf-8")

MED = ema.Medicine("Zorvane", "zorvane", "zorvane", "Authorised", "EMEA/H/C/000001", "Fictional Pharma Ltd", "C01XX01",
                   "https://www.ema.europa.eu/en/medicines/human/EPAR/zorvane")


def headings(md):
    return [ln[3:] for ln in md.splitlines() if ln.startswith("## ")]


def test_sections_are_read_by_number():
    sm = ema.parse_smpc(EN)
    for n in ("1", "2", "3", "4.1", "4.2", "4.3", "4.4", "4.5", "4.6", "4.7", "4.8", "4.9", "5.1", "5.2", "5.3", "6.1", "6.3", "7"):
        assert sm.has(n), n
    assert "fictional mild hypotension" in sm.text("4.1")
    assert sm.warnings == []


def test_annex_two_is_not_read():
    sm = ema.parse_smpc(EN)
    assert "must not be read" not in " ".join(sm.text(n) for n in sm.sections)
    assert "MANUFACTURER" not in " ".join(sm.text(n) for n in sm.sections)


def test_page_numbers_are_dropped():
    sm = ema.parse_smpc(EN)
    assert not any(p.strip().isdigit() for n in sm.sections for _, p in sm.sections[n])


def test_bullets_become_separate_paragraphs():
    paras = [p for _, p in ema.parse_smpc(EN).sections["4.3"]]
    assert paras == ["Hypersensitivity to the active substance.", "Severe hepatic impairment", "Concomitant use of quellamine"]


def test_table_rows_are_joined_with_bars():
    assert "Medicine | Effect | Advice" in ema.parse_smpc(EN).text("4.5")


def test_subheadings_in_posology():
    subs = [s for s, _ in ema.parse_smpc(EN).sections["4.2"]]
    assert subs == ["Posology", "Elderly", "Renal impairment", "Paediatric population", "Method of administration"]


def test_bare_number_headings():
    sm = ema.parse_smpc(BARE)
    assert sm.text("4.1").startswith("Barex is indicated") and sm.text("4.3") == "None known."


def test_page_number_alone_is_not_a_heading():
    assert "3" not in ema.parse_smpc(BARE).sections


def test_numbered_list_item_inside_text_is_not_a_heading():
    text = EN.replace("Monitor blood pressure during the first month.",
                      "Monitor blood pressure.\n\n2.   Check the pulse\n\nMore text.")
    sm = ema.parse_smpc(text)
    assert "Check the pulse" in sm.text("4.4") and "2" not in {k for k in sm.sections if k == "2" and "Check" in sm.text(k)}


def test_headings_must_increase():
    text = EN + "\n4.1     Therapeutic indications\n\nLate duplicate.\n"
    assert "Late duplicate" not in ema.parse_smpc(text).text("4.1")


def test_missing_sections_warn():
    sm = ema.parse_smpc("SUMMARY OF PRODUCT CHARACTERISTICS\n\n4.1     Therapeutic indications\n\nFor something.\n")
    assert sm.warnings == ["no section 4.2", "no section 4.3"]


@pytest.mark.parametrize("bad", ["", "   \n", "no heading here\n1.   NAME\n\nx", "SUMMARY OF PRODUCT CHARACTERISTICS\n\nonly prose\n"])
def test_unreadable_text_raises(bad):
    with pytest.raises(ema.SmpcError):
        ema.parse_smpc(bad)


def test_non_string_raises():
    with pytest.raises(ema.SmpcError):
        ema.parse_smpc(None)


def test_control_characters_removed():
    sm = ema.parse_smpc(EN.replace("Monitor blood", "Monitor\x00\x07 blood\x0c"))
    assert "\x00" not in sm.text("4.4") and "\x0c" not in sm.text("4.4")


def test_too_many_lines_refused(monkeypatch):
    monkeypatch.setattr(ema, "MAX_LINES", 10)
    with pytest.raises(ema.SmpcError):
        ema.parse_smpc(EN)


# --- Markdown -------------------------------------------------------------------------------------

def test_mapping_to_headings():
    md = ema.to_markdown(ema.parse_smpc(EN), MED)
    h = headings(md)
    for want in ("Indications and Usage", "Dosage and Administration", "Contraindications", "Warnings and Precautions",
                 "Drug Interactions", "Pregnancy", "Lactation", "Adverse Reactions", "Overdosage", "Clinical Pharmacology",
                 "Pediatric Use", "Geriatric Use", "How Supplied", "Description", "Dosage Forms and Strengths"):
        assert want in h, want
    assert "Boxed Warning" not in h


def test_pediatric_and_geriatric_come_from_subheadings():
    md = ema.to_markdown(ema.parse_smpc(EN), MED)
    ped = md.split("## Pediatric Use")[1].split("##")[0]
    ger = md.split("## Geriatric Use")[1].split("##")[0]
    assert "children below 12" in ped and "125 mg" not in ped
    assert "elderly" in ger.lower() and "children" not in ger


def test_pregnancy_and_lactation_split():
    md = ema.to_markdown(ema.parse_smpc(EN), MED)
    assert "pregnant women" in md.split("## Pregnancy")[1].split("##")[0]
    assert "human milk" in md.split("## Lactation")[1].split("##")[0]
    assert "fertility" in md.split("## Fertility")[1].split("##")[0].lower()


def test_unsplit_pregnancy_section_is_kept_for_both():
    text = EN.replace("Pregnancy\nThere are no data", "There are no data").replace(
        "\nBreast-feeding\nIt is not known", "\nIt is not known").replace("\nFertility\nNo effect", "\nNo effect")
    md = ema.to_markdown(ema.parse_smpc(text), MED)
    assert "## Pregnancy" in md and "## Lactation" in md


def test_no_pregnancy_text_no_heading():
    text = EN.split("4.6")[0] + "4.6     Fertility, pregnancy and lactation\n\nNothing relevant.\n\n4.7     Effects\n\nx\n"
    assert "## Pregnancy" not in ema.to_markdown(ema.parse_smpc(text), MED)


def test_dose_numbers_survive_unchanged():
    md = ema.to_markdown(ema.parse_smpc(EN), MED)
    assert "250 mg once daily" in md and "500 mg once daily after two weeks" in md


def test_title_and_acknowledgement():
    md = ema.to_markdown(ema.parse_smpc(EN), MED, "Zorvane (zorvane)")
    assert md.startswith("# Zorvane (zorvane)")
    assert ema.ACKNOWLEDGEMENT in md


def test_no_markdown_heading_injection():
    text = EN.replace("Zorvane may cause dizziness.", "# Injected heading")
    md = ema.to_markdown(ema.parse_smpc(text), MED)
    assert "# Injected heading" not in md and "Injected heading" in md


def test_spanish_is_read_by_number():
    sm = ema.parse_smpc(ES)
    md = ema.to_markdown(sm, MED)
    assert sm.has("4.1") and sm.has("4.6")
    assert "Pediatric Use" in headings(md) and "Geriatric Use" in headings(md)
    assert "Pregnancy" in headings(md) and "Lactation" in headings(md)
    assert "hipotensión" in md


def test_display_title():
    assert ema.display_title(MED) == "Zorvane"
    other = ema.Medicine("Ozempic", "semaglutide", "semaglutide", "Authorised", "n", "h", "", "")
    assert ema.display_title(other) == "Ozempic (semaglutide)"
    same = ema.Medicine("Zorvane", "Zorvane", "", "Authorised", "n", "h", "", "")
    assert ema.display_title(same) == "Zorvane"


# --- Medicines data --------------------------------------------------------------------------------

ROW = {"category": "Human", "name_of_medicine": "Zorvane", "ema_product_number": "EMEA/H/C/000001", "medicine_status": "Authorised",
       "international_non_proprietary_name_common_name": "zorvane", "active_substance": "zorvane hydrochloride",
       "atc_code_human": "C01XX01", "marketing_authorisation_developer_applicant_holder": "Fictional Pharma Ltd",
       "medicine_url": "https://www.ema.europa.eu/en/medicines/human/EPAR/zorvane"}


def test_parse_medicines_json():
    meds = ema.parse_medicines(json.dumps({"data": [ROW, {"name_of_medicine": ""}, "x"]}))
    assert len(meds) == 1 and meds[0].authorised and meds[0].generic_name == "zorvane" and meds[0].holder == "Fictional Pharma Ltd"


def test_parse_medicines_bytes_with_bom():
    assert ema.parse_medicines(b"\xef\xbb\xbf" + json.dumps({"data": [ROW]}).encode())[0].name == "Zorvane"


def test_parse_medicines_list_form():
    assert ema.parse_medicines(json.dumps([ROW]))[0].number == "EMEA/H/C/000001"


def test_parse_medicines_csv():
    csv_text = "Name of medicine,Medicine status,Active substance\nZorvane,Authorised,zorvane\n"
    meds = ema.parse_medicines(csv_text, "csv")
    assert meds[0].name == "Zorvane" and meds[0].substance == "zorvane"


@pytest.mark.parametrize("bad", ["{", '{"data": 3}', '{"data": []}', "[]"])
def test_parse_medicines_errors(bad):
    with pytest.raises(ema.SmpcError):
        ema.parse_medicines(bad)


def test_find_medicine_prefers_authorised_and_matches_url_slug():
    withdrawn = ema.Medicine("Zorvane", "z", "z", "Withdrawn", "A", "h", "", "")
    assert ema.find_medicine("zorvane-epar-product-information_en", [withdrawn, MED]) is MED
    assert ema.find_medicine("zorvane", [MED]) is MED
    assert ema.find_medicine("other", [MED]) is None
    odd = ema.Medicine("Odd Name!", "z", "z", "Authorised", "B", "h", "", "https://x.example/EPAR/zorvane-xr")
    assert ema.find_medicine("zorvane-xr", [odd]) is odd


# --- Register ------------------------------------------------------------------------------------------

def test_register_has_names_inn_and_substance_of_authorised_human_only():
    vet = ema.Medicine("Vetpill", "vetsub", "vetsub", "Authorised", "V", "h", "", "", "Veterinary")
    gone = ema.Medicine("Gonex", "gonesub", "", "Withdrawn", "G", "h", "", "")
    reg = ema.build_register([MED, vet, gone], "1.0.0")
    assert {"Zorvane", "zorvane"} <= set(reg["names"])
    assert "Vetpill" not in reg["names"] and "Gonex" not in reg["names"]
    assert reg["register"] == regions.load("EU").approval_register


def test_register_round_trips_through_regions(tmp_path, monkeypatch):
    reg = ema.build_register([MED], "1.0.0")
    (tmp_path / "eu.json").write_text(json.dumps(reg))
    monkeypatch.setenv("GC_REGISTER_DIR", str(tmp_path))
    regions.reset_caches()
    try:
        eu = regions.load("EU")
        assert eu.register_status("Zorvane") == "registered"
        assert eu.register_status("Madeupium") == "not_registered"
    finally:
        regions.reset_caches()


def test_empty_register_refused():
    with pytest.raises(ema.SmpcError):
        ema.build_register([ema.Medicine("G", "g", "", "Withdrawn", "G", "h", "", "")], "1")


# --- Pack metadata -------------------------------------------------------------------------------------

def test_pack_meta_sets_authority_and_region_the_profile_recognises():
    meta = ema.pack_meta("eu-smpc", "1.0.0", "Pub")
    assert meta["authority"] in regions.load("EU").source_authority
    assert regions.authority_region(meta["authority"]) == "EU" and meta["region"] == "EU"
    assert len(meta["licence"]) <= 200 and "EMA" in meta["licence"] and "acknowledged" in meta["licence"]
    assert ema.ACKNOWLEDGEMENT in meta["description"]


def test_build_pack_and_inspect(tmp_path):
    f = tmp_path / "zorvane-epar-product-information_en.txt"
    f.write_text(EN, encoding="utf-8")
    out = tmp_path / "p.gcpack"
    private, public = packs.generate_keypair()
    res = ema.build([f], [MED], out, ema.pack_meta("eu-smpc-test", "1.0.0", "Pub"), packs.decode_key(private))
    assert res["documents"] == 1 and res["signed"] and res["eval_cases"] >= 3
    info = packs.inspect_pack(out, packs.trusted_keys(f"Pub={public}"))
    assert info["authority"] == "EMA SmPC (EPAR)" and info["region"] == "EU" and info["verification"]["trusted"]
    arch = packs.read_archive(out)
    assert any(e.kind == "document" and "zorvane" in e.path for e in arch.manifest.files)


def test_build_refuses_unknown_medicine_and_skips_on_request(tmp_path):
    f = tmp_path / "mystery-epar-product-information_en.txt"
    f.write_text(EN, encoding="utf-8")
    good = tmp_path / "zorvane-epar-product-information_en.txt"
    good.write_text(EN, encoding="utf-8")
    meta = ema.pack_meta("eu-smpc-test", "1.0.0", "Pub")
    with pytest.raises(ema.SmpcError):
        ema.build([f, good], [MED], tmp_path / "a.gcpack", meta)
    res = ema.build([f, good], [MED], tmp_path / "b.gcpack", meta, skip_errors=True)
    assert res["documents"] == 1 and any("mystery" in w for w in res["warnings"])


def test_build_with_nothing_readable(tmp_path):
    with pytest.raises(ema.SmpcError):
        ema.build([], [MED], tmp_path / "c.gcpack", ema.pack_meta("eu-smpc-test", "1.0.0", "Pub"))


def test_duplicate_titles_refused(tmp_path):
    a = tmp_path / "zorvane-epar-product-information_en.txt"
    a.write_text(EN, encoding="utf-8")
    b = tmp_path / "zorvane-epar-product-information_en.copy.txt"
    b.write_text(EN, encoding="utf-8")
    with pytest.raises(ema.SmpcError):
        ema.build([a, b], [MED], tmp_path / "d.gcpack", ema.pack_meta("eu-smpc-test", "1.0.0", "Pub"))


def test_generated_eval_has_a_refusal_and_answers():
    cases = ema.generate_eval(ema.parse_smpc(EN), MED)
    assert {c["expect"] for c in cases} == {"answer", "refuse"}
    assert any("Quelvarin" in c["query"] for c in cases)


def test_licence_notice_names_source_and_terms():
    n = ema.licence_notice()
    assert "European Medicines Agency" in n and ema.LICENCE_URL in n and "Not endorsed" in n


# --- Reading files -------------------------------------------------------------------------------------

def test_read_input_text_empty_missing_and_large(tmp_path, monkeypatch):
    t = tmp_path / "a.txt"
    t.write_text("hello")
    assert ema.read_input(t) == "hello"
    e = tmp_path / "e.txt"
    e.write_bytes(b"")
    with pytest.raises(ema.SmpcError):
        ema.read_input(e)
    with pytest.raises(ema.SmpcError):
        ema.read_input(tmp_path / "missing.txt")
    monkeypatch.setattr(ema, "MAX_BYTES", 3)
    with pytest.raises(ema.SmpcError):
        ema.read_input(t)


def test_pdf_goes_to_pdftotext(tmp_path, monkeypatch):
    pdf = tmp_path / "a.pdf"
    pdf.write_bytes(b"%PDF-1.4 fake")
    monkeypatch.setattr(ema, "read_pdf_text", lambda p: "from pdf")
    assert ema.read_input(pdf) == "from pdf"


def test_pdftotext_missing_or_failing(tmp_path, monkeypatch):
    monkeypatch.setattr(ema.shutil, "which", lambda _: None)
    with pytest.raises(ema.SmpcError):
        ema.read_pdf_text(tmp_path / "a.pdf")
    monkeypatch.setattr(ema.shutil, "which", lambda _: "/bin/false")
    with pytest.raises(ema.SmpcError):
        ema.read_pdf_text(tmp_path / "a.pdf")


def test_collect(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / "b.pdf").write_bytes(b"x")
    (tmp_path / "c.md").write_text("x")
    assert [p.name for p in ema.collect([tmp_path])] == ["a.txt", "b.pdf"]
    assert ema.collect([tmp_path / "a.txt"]) == [tmp_path / "a.txt"]


def test_cli_writes_pack_and_register(tmp_path, capsys):
    (tmp_path / "zorvane-epar-product-information_en.txt").write_text(EN, encoding="utf-8")
    med = tmp_path / "m.json"
    med.write_text(json.dumps({"data": [ROW]}))
    rc = ema.main([str(tmp_path / "zorvane-epar-product-information_en.txt"), "--medicines", str(med), "--out", str(tmp_path / "o.gcpack"),
                   "--name", "eu-smpc-cli", "--version", "1.0.0", "--publisher", "Pub", "--register-out", str(tmp_path / "eu.json")])
    assert rc == 0 and (tmp_path / "o.gcpack").exists()
    assert json.loads((tmp_path / "eu.json").read_text())["register"]
    assert "Not endorsed" in capsys.readouterr().out


def test_cli_error_exit(tmp_path, capsys):
    med = tmp_path / "m.json"
    med.write_text("{")
    rc = ema.main([str(tmp_path / "x.txt"), "--medicines", str(med), "--out", str(tmp_path / "o.gcpack"), "--name", "eu-x",
                   "--version", "1.0.0", "--publisher", "Pub"])
    assert rc == 1 and "Error" in capsys.readouterr().err
