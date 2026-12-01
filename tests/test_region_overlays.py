"""India, Australia and Canada overlays: profiles, names, units, identifier formats, DPD register builder."""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))

import build_pii_synth as B  # noqa: E402
import import_dpd  # noqa: E402
import region_samples as G  # noqa: E402
from app import deid, regions  # noqa: E402
from app import deid_regions as R  # noqa: E402

NEW = ("in", "au", "ca")
CODES = ("IN", "AU", "CA")
DATA = ROOT / "app" / "data" / "regions"
CATALOG = regions.pii_catalog()["formats"]
NEW_FORMATS = ("au_ihi", "ca_sin", "ca_bc_phn", "ca_ohip")
FORBIDDEN = re.compile(r"complian|certif|approved by|cleared|accredit|endorse|HIPAA|GDPR|PIPEDA", re.IGNORECASE)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for name in ("GC_REGION", "GC_SITE_REGIONS", "GC_REGISTER_DIR"):
        monkeypatch.delenv(name, raising=False)
    regions.reset_caches()
    yield
    regions.reset_caches()


def luhn_digit(base: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(base)):
        n = int(ch) * (2 if i % 2 == 0 else 1)
        total += n - 9 if n > 9 else n
    return str((10 - total % 10) % 10)


def scanned(text: str) -> set[str]:
    return {d for _s, _e, _k, _sc, d in R.scan(text, lambda a, b: set(), frozenset())}


def gone(text: str, ident: str) -> bool:
    out = deid.deidentify(text).text
    return ident not in out and re.sub(r"\D", "", ident)[-5:] not in re.sub(r"\D", "", out) and out != text


# --- Profiles ---------------------------------------------------------------------------------

@pytest.mark.parametrize("code", CODES)
def test_profile_loads_and_supports_region_profiles_only(code):
    p = regions.load(code)
    assert p.code == code and p.claim_wording == f"supports region profiles ({code})"
    assert p.date_order in regions.DATE_ORDERS and p.decimal_separator == "."
    assert p.pii_formats and set(p.pii_formats) <= regions.PII_FORMATS
    assert p.source_authority and p.approval_register and p.synonyms.groups
    assert p.register() is None and p.register_status("paracetamol") == "unknown"


@pytest.mark.parametrize("code", CODES)
def test_data_files_make_no_compliance_claims_and_cite_https_sources(code):
    text = (DATA / f"{code.lower()}.json").read_text(encoding="utf-8")
    assert not FORBIDDEN.search(text)
    raw = json.loads(text)
    src = [s for s in raw["_sources"] if "http" in s]
    assert src and all("https://" in s for s in src)
    assert any("Drug names" in s for s in raw["_sources"]) and any("Date order" in s for s in raw["_sources"])
    assert raw["notes"]


def test_the_date_order_of_each_region():
    assert regions.load("IN").date_order == "DMY"
    assert regions.load("AU").date_order == "DMY"
    assert regions.load("CA").date_order == "YMD"


def test_the_formats_each_profile_lists():
    assert set(regions.load("IN").pii_formats) == {"in_aadhaar", "in_pan"}
    assert set(regions.load("AU").pii_formats) == {"au_medicare", "au_tfn", "au_ihi"}
    assert set(regions.load("CA").pii_formats) == {"ca_sin", "ca_bc_phn", "ca_ohip"}


def test_each_catalogued_format_belongs_to_the_region_that_lists_it():
    for code in CODES:
        for fmt in regions.load(code).pii_formats:
            assert CATALOG[fmt]["regions"] == [code], fmt


def test_lab_units_are_the_ones_read_from_sources():
    assert regions.load("IN").lab_units == {"glucose": "mg/dL", "hba1c": "%"}
    assert regions.load("AU").lab_units == {"glucose": "mmol/L", "hba1c": "mmol/mol"}
    assert regions.load("CA").lab_units == {"glucose": "mmol/L", "hba1c": "%"}


def test_an_analyte_without_a_listed_unit_is_not_displayed():
    for code in CODES:
        assert regions.load(code).display("creatinine", 1.0, "mg/dL") is None
        assert regions.load(code).display("bun", 14, "mg/dL") is None


def test_unit_display_per_region():
    au, ca, inn = (regions.load(c) for c in ("AU", "CA", "IN"))
    v, u = au.display("hba1c", 7.0, "%")
    assert u == "mmol/mol" and v == pytest.approx(53.0, abs=0.1)
    v, u = ca.display("glucose", 90, "mg/dL")
    assert u == "mmol/L" and v == pytest.approx(4.995, abs=0.01)
    v, u = inn.display("glucose", 5.5, "mmol/L")
    assert u == "mg/dL" and v == pytest.approx(99.1, abs=0.5)
    assert ca.display("hba1c", 6.5, "%") == (6.5, "%")
    assert inn.display("glucose", 126, "mg/dL") == (126, "mg/dL")
    assert au.display("glucose", 7.0, "") is None and au.display("glucose", 7.0, "furlongs") is None


# --- Drug names ---------------------------------------------------------------------------------

def test_every_preferred_name_is_a_listed_synonym_pair():
    for code in CODES:
        p = regions.load(code)
        assert p.preferred_names
        for variant, choice in p.preferred_names.items():
            assert p.synonyms.same(variant, choice), (code, variant, choice)
            assert variant != choice


def test_a_preferred_name_is_never_itself_remapped():
    for code in CODES:
        p = regions.load(code)
        assert not set(p.preferred_names) & set(p.preferred_names.values()), code


def test_no_preferred_name_crosses_two_ingredients():
    for code in CODES:
        p = regions.load(code)
        for variant, choice in p.preferred_names.items():
            assert p.synonyms.of(variant) == p.synonyms.of(choice) or choice in p.synonyms.of(variant)


@pytest.mark.parametrize("code,variant,choice", [
    ("AU", "acetaminophen", "paracetamol"), ("AU", "albuterol", "salbutamol"), ("AU", "glyburide", "glibenclamide"),
    ("AU", "epinephrine", "adrenaline"), ("AU", "norepinephrine", "noradrenaline"), ("AU", "frusemide", "furosemide"),
    ("AU", "lignocaine", "lidocaine"), ("AU", "amoxycillin", "amoxicillin"), ("AU", "cephalexin", "cefalexin"),
    ("AU", "cyclosporin", "ciclosporin"), ("AU", "oestradiol", "estradiol"),
    ("CA", "paracetamol", "acetaminophen"), ("CA", "adrenaline", "epinephrine"), ("CA", "albuterol", "salbutamol"),
    ("CA", "frusemide", "furosemide"), ("CA", "lignocaine", "lidocaine"), ("CA", "glibenclamide", "glyburide"),
    ("CA", "rifampicin", "rifampin"), ("CA", "pethidine", "meperidine"), ("CA", "ciclosporin", "cyclosporine"),
    ("IN", "acetaminophen", "paracetamol"), ("IN", "epinephrine", "adrenaline"), ("IN", "albuterol", "salbutamol"),
    ("IN", "lidocaine", "lignocaine"), ("IN", "rifampin", "rifampicin"), ("IN", "acyclovir", "acyclovir"),
    ("IN", "suxamethonium", "succinylcholine"), ("IN", "hydroxycarbamide", "hydroxyurea")])
def test_regional_names(code, variant, choice):
    assert regions.load(code).preferred(variant) == choice


def test_unlisted_names_are_left_as_they_are():
    for code in CODES:
        p = regions.load(code)
        for word in ("caloradine", "Orrin", "metformin", "", "x"):
            assert p.preferred(word) == word.lower()


def test_names_that_differ_between_the_regions_are_the_documented_ones():
    assert regions.load("CA").preferred("paracetamol") == "acetaminophen"
    assert regions.load("AU").preferred("acetaminophen") == "paracetamol"
    assert regions.load("US").preferred("paracetamol") == "acetaminophen"
    assert regions.load("AU").preferred("salbutamol") == "salbutamol"
    assert regions.load("CA").preferred("albuterol") == "salbutamol"


@pytest.mark.parametrize("code,word,added", [("AU", "acetaminophen", "paracetamol"), ("CA", "paracetamol", "acetaminophen"),
                                              ("IN", "epinephrine", "adrenaline"), ("CA", "adrenaline", "epinephrine")])
def test_query_expansion_adds_the_regional_name_first(code, word, added):
    out = regions.load(code).expand_query(f"What is the dose of {word}?")
    assert out.startswith(f"What is the dose of {word}?") and out.split()[-1] == added or added in out.split()


def test_expansion_only_appends_and_never_drops():
    p = regions.load("AU")
    for text in ("", "plain", "Is albuterol, with acetaminophen; and meperidine ok?", "x" * 500):
        assert p.expand_query(text).startswith(text)


def test_different_drugs_are_never_merged_by_the_overlays():
    for code in CODES:
        syn = regions.load(code).synonyms
        for a, b in [("amfetamine", "dexamfetamine"), ("paracetamol", "ibuprofen"), ("adrenaline", "noradrenaline"),
                     ("morphine", "codeine")]:
            assert not syn.same(a, b)


@pytest.mark.parametrize("code", CODES)
@pytest.mark.parametrize("salt", ["hydrochloride", "sodium", "tablets"])
def test_salts_and_forms_have_no_synonyms(code, salt):
    assert regions.load(code).synonyms_of(salt) == frozenset()


# --- Source authority and registers ---------------------------------------------------------------

@pytest.mark.parametrize("label,code", [
    ("CDSCO approved prescribing information", "IN"), ("NLEM 2022 (MoHFW)", "IN"),
    ("TGA Product Information", "AU"), ("PBS Schedule", "AU"),
    ("Health Canada Product Monograph", "CA"), ("Health Canada DPD", "CA"), ("health canada dpd", "CA"),
    ("FDA labeling (DailyMed SPL)", "US"), ("EMA SmPC (EPAR)", "EU")])
def test_authority_names_resolve_to_one_region(label, code):
    assert regions.authority_region(label) == code


def test_no_authority_label_is_shared_by_two_regions():
    seen = {}
    for code in regions.available():
        for label in regions.load(code).source_authority:
            key = regions._norm_name(label)
            assert key not in seen, (label, code, seen.get(key))
            seen[key] = code


@pytest.mark.parametrize("record,foreign", [
    ({"authority": "TGA Product Information"}, {"AU"}), ({"region": "ca"}, {"CA"}),
    ({"authority": "Health Canada DPD", "region": "CA"}, {"CA"}), ({"authority": "CDSCO approved prescribing information"}, {"IN"}),
    ({}, set()), ({"authority": "unknown body"}, set())])
def test_a_us_site_sees_these_sources_as_foreign(record, foreign):
    assert regions.load("US").foreign_regions(record) == foreign


def test_a_source_of_the_sites_own_region_is_not_foreign():
    assert regions.load("CA").foreign_regions({"authority": "Health Canada DPD"}) == frozenset()
    assert regions.load("AU").foreign_regions({"authority": "TGA Product Information", "region": "AU"}) == frozenset()
    assert regions.load("AU").foreign_regions({"authority": "Health Canada DPD"}) == {"CA"}


def test_site_selection_reaches_the_new_profiles(monkeypatch):
    monkeypatch.setenv("GC_SITE_REGIONS", "toronto=CA, sydney=AU, pune=IN")
    regions.reset_caches()
    assert [regions.profile_for(k).code for k in ("toronto", "sydney", "pune", "other")] == ["CA", "AU", "IN", "US"]
    monkeypatch.setenv("GC_REGION", "ca")
    assert regions.default_profile().code == "CA"


def test_with_a_register_the_status_follows_the_regions_names(tmp_path, monkeypatch):
    for code, reg_name, listed, absent in [("CA", "Health Canada DPD", "acetaminophen", "caloradine"),
                                          ("AU", "ARTG", "paracetamol", "caloradine"), ("IN", "CDSCO", "paracetamol", "caloradine")]:
        (tmp_path / f"{code.lower()}.json").write_text(json.dumps(
            {"register": reg_name, "source": "unit-test list", "version": "t1", "names": [listed, "Orrin"]}), encoding="utf-8")
    monkeypatch.setenv("GC_REGISTER_DIR", str(tmp_path))
    regions.reset_caches()
    ca, au, inn = (regions.load(c) for c in CODES[::-1])
    assert ca.register_status("acetaminophen") == "registered" and ca.register_status("paracetamol") == "registered"
    assert ca.register_status("Orrin") == "registered" and ca.register_status("caloradine") == "not_registered"
    assert au.register_status("acetaminophen") == "registered" and inn.register_status("acetaminophen") == "registered"
    assert au.register_status("caloradine") == "not_registered" and au.register_status("") == "unknown"


def test_a_register_with_the_wrong_name_is_ignored(tmp_path, monkeypatch):
    (tmp_path / "ca.json").write_text(json.dumps({"register": "FDA NDC Directory", "source": "s", "version": "v", "names": ["x"]}))
    monkeypatch.setenv("GC_REGISTER_DIR", str(tmp_path))
    regions.reset_caches()
    assert regions.load("CA").register() is None


# --- Check-digit functions ---------------------------------------------------------------------

@pytest.mark.parametrize("value,ok", [
    ("999999998", True), ("999999999", False), ("046454286", False), ("000000000", False), ("800000000", False),
    ("130692544", True), ("193456787", True), ("193456788", False), ("12345678", False), ("1234567890", False),
    ("", False), ("abcdefghi", False), ("9999999 8", False), ("-99999998", False)])
def test_sin(value, ok):
    assert R.sin_ok(value) is ok


def test_sin_example_with_a_leading_zero_passes_luhn_but_is_not_matched():
    assert R.luhn_ok("046454286") and not R.sin_ok("046454286")


@pytest.mark.parametrize("value,ok", [
    ("9698658215", True), ("9698658216", False), ("9698658210", False), ("8698658215", False), ("0698658215", False),
    ("969865821", False), ("96986582155", False), ("", False), ("abcdefghij", False), ("9 98658215", False)])
def test_bc_phn(value, ok):
    assert R.bc_phn_ok(value) is ok


def test_bc_phn_check_of_ten_or_eleven_is_invalid():
    rng = random.Random(5)
    seen = {10: 0, 11: 0}
    for _ in range(4000):
        body = "".join(rng.choice("0123456789") for _ in range(8))
        total = sum(int(d) * w % 11 for d, w in zip(body, (2, 4, 8, 5, 10, 9, 7, 3)))
        check = 11 - total % 11
        if check in seen:
            seen[check] += 1
            assert not any(R.bc_phn_ok("9" + body + str(c)) for c in range(10))
    assert seen[10] > 0 and seen[11] > 0


@pytest.mark.parametrize("value,ok", [
    ("8003608833357361", True), ("8003608833357362", False), ("8003618833357361", False), ("9003608833357361", False),
    ("800360883335736", False), ("80036088333573611", False), ("", False), ("800360883335736a", False)])
def test_ihi(value, ok):
    assert R.ihi_ok(value) is ok


@given(st.text("0123456789", min_size=8, max_size=8).filter(lambda b: b[0] not in "08"))
@settings(max_examples=200, deadline=None)
def test_exactly_one_check_digit_makes_a_sin_valid(base):
    assert sum(R.sin_ok(base + str(c)) for c in range(10)) == 1
    assert R.sin_ok(base + luhn_digit(base))


@given(st.text("0123456789", min_size=9, max_size=9))
@settings(max_examples=200, deadline=None)
def test_exactly_one_check_digit_makes_an_ihi_valid(body):
    assert sum(R.ihi_ok("800360" + body + str(c)) for c in range(10)) == 1


@given(st.text("0123456789", min_size=8, max_size=8))
@settings(max_examples=200, deadline=None)
def test_at_most_one_check_digit_makes_a_phn_valid(body):
    assert sum(R.bc_phn_ok("9" + body + str(c)) for c in range(10)) <= 1


@given(st.integers(0, 7), st.integers(1, 9))
@settings(max_examples=100, deadline=None)
def test_a_single_digit_error_is_always_caught_by_sin_and_ihi(pos, delta):
    sin = G.sin(random.Random(pos * 31 + delta))
    bad = sin[:pos] + str((int(sin[pos]) + delta) % 10) + sin[pos + 1:]
    assert not R.luhn_ok(bad)
    ihi = G.ihi(random.Random(pos * 17 + delta))
    p = 6 + pos
    bad = ihi[:p] + str((int(ihi[p]) + delta) % 10) + ihi[p + 1:]
    assert not R.ihi_ok(bad)


def test_the_independent_generators_agree_with_the_validators():
    rng = random.Random(3)
    for _ in range(500):
        assert R.sin_ok(G.sin(rng)) and R.ihi_ok(G.ihi(rng)) and R.bc_phn_ok(G.bc_phn(rng))


def test_the_synthetic_builder_agrees_with_the_validators():
    rng = random.Random(4)
    for fmt in NEW_FORMATS:
        for _ in range(500):
            v = B.GENERATORS[fmt](rng)
            assert B.VALIDATORS[fmt](v), (fmt, v)
    for _ in range(500):
        assert B.g_sin(rng)[0] not in "08"
        assert B.g_phn(rng)[0] == "9"
        assert B.g_ihi(rng).startswith("800360") and len(B.g_ihi(rng)) == 16
        assert len(B.g_ohip(rng)) == 10 and B.g_ohip(rng)[0] != "0"


def test_published_examples_are_valid_and_found():
    assert R.sin_ok("999999998") and R.bc_phn_ok("9698658215") and R.ihi_ok("8003608833357361")
    assert "region-ca_sin" in scanned("The number 999 999 998 appears.")
    assert "region-ca_bc_phn" in scanned("The number 9698 658 215 appears.")
    assert "region-au_ihi" in scanned("The number 8003 6088 3335 7361 appears.")


def stdnum_or_skip(path):
    pytest.importorskip("stdnum")
    import importlib
    try:
        return importlib.import_module(f"stdnum.{path}")
    except ImportError:
        pytest.skip(f"stdnum.{path} missing")


def test_agrees_with_python_stdnum_when_installed():
    sin = stdnum_or_skip("ca.sin")
    phn = stdnum_or_skip("ca.bc_phn")
    rng = random.Random(8)
    for _ in range(600):
        d = "".join(rng.choice("0123456789") for _ in range(9))
        assert R.sin_ok(d) == sin.is_valid(d)
        p = "9" + "".join(rng.choice("0123456789") for _ in range(9))
        total = sum(int(c) * w % 11 for c, w in zip(p[1:9], (2, 4, 8, 5, 10, 9, 7, 3)))
        if total % 11 == 0 and p[9] == "0":
            assert phn.is_valid(p) and not R.bc_phn_ok(p)      # the BC document calls a result of 11 invalid
            continue
        assert R.bc_phn_ok(p) == phn.is_valid(p)
    for _ in range(300):
        assert sin.is_valid(G.sin(rng)) and phn.is_valid(G.bc_phn(rng))


# --- Detection in text ------------------------------------------------------------------------

SENTENCES = [
    ("999999998", "SIN 999 999 998 on the form"), ("999999998", "Social Insurance Number: 999-999-998."),
    ("999999998", "social insurance no. 999999998 noted"), ("999999998", "ref 999 999 998 filed"),
    ("9698658215", "PHN 9698 658 215 on file"), ("9698658215", "BC PHN 9698658215."), ("9698658215", "personal health number: 9698-658-215"),
    ("8003608833357361", "IHI 8003 6088 3335 7361 noted"), ("8003608833357361", "IHI: 8003608833357361"),
    ("8003608833357361", "individual healthcare identifier 8003-6088-3335-7361."),
    ("1234567890", "OHIP 1234-567-890 on the card"), ("1234567890", "OHIP number 1234567890-AB"),
    ("1234567890", "Health card number: 1234 567 890"), ("1234567890", "health card no 1234567890"),
]


@pytest.mark.parametrize("ident,text", SENTENCES)
def test_identifiers_in_a_sentence_are_removed(ident, text):
    out = deid.deidentify(text).text
    assert not re.search(r"\d{5}", out), out
    assert deid.PLACEHOLDER.search(out), out
    assert deid.deidentify(out).text == out


@pytest.mark.parametrize("code", ["US", "UK", "EU", "IN", "AU", "CA"])
def test_removal_does_not_depend_on_the_active_profile(monkeypatch, code):
    monkeypatch.setenv("GC_REGION", code)
    regions.reset_caches()
    for ident, text in SENTENCES:
        assert gone(text, ident), (code, text)


@pytest.mark.parametrize("fmt", NEW_FORMATS)
def test_generated_values_are_removed_in_every_layout(fmt):
    rng = random.Random(21)
    for _ in range(60):
        ident = G.GENERATORS[fmt](rng)
        layouts = [ident]
        if fmt == "au_ihi":
            layouts.append(f"{ident[:4]} {ident[4:8]} {ident[8:12]} {ident[12:]}")
        if fmt == "ca_sin":
            layouts += [f"{ident[:3]} {ident[3:6]} {ident[6:]}", f"{ident[:3]}-{ident[3:6]}-{ident[6:]}"]
        if fmt == "ca_bc_phn":
            layouts.append(f"{ident[:4]} {ident[4:7]} {ident[7:]}")
        if fmt == "ca_ohip":
            layouts += [f"{ident[:4]}-{ident[4:7]}-{ident[7:]}", f"{ident[:4]} {ident[4:7]} {ident[7:]}"]
        for layout in layouts:
            prefix = "OHIP " if fmt == "ca_ohip" else ""
            text = f"Reference {prefix}{layout} was noted today"
            assert gone(text, layout), (fmt, layout)
            assert deid.deidentify(f"{text}. Caloradine 10 mg twice daily.").text.endswith("Caloradine 10 mg twice daily.")


@pytest.mark.parametrize("fmt,detector", [("au_ihi", "region-au_ihi"), ("ca_sin", "region-ca_sin"), ("ca_bc_phn", "region-ca_bc_phn")])
def test_the_checksum_detector_is_what_fires(fmt, detector):
    assert R.FORMAT_DETECTORS[fmt] == detector
    rng = random.Random(9)
    for _ in range(60):
        assert detector in scanned(f"The number {G.GENERATORS[fmt](rng)} appears.")


def test_ohip_is_removed_only_by_the_label():
    assert R.FORMAT_DETECTORS["ca_ohip"] == "region-labelled"
    assert "region-labelled" in scanned("OHIP 1234567890")
    assert not scanned("The number 1234567890 appears.") & {"region-ca_sin", "region-ca_bc_phn", "region-au_ihi"}


@pytest.mark.parametrize("bad", ["999 999 999", "999 999 997", "046 454 286", "800 000 000", "123 456 789"])
def test_a_sin_shaped_number_with_a_bad_check_or_first_digit_is_not_a_sin(bad):
    assert "region-ca_sin" not in scanned(f"SIN {bad} noted")


def test_a_valid_looking_sin_starting_with_8_or_0_is_not_matched():
    rng = random.Random(6)
    checked = 0
    while checked < 40:
        base = rng.choice("08") + "".join(rng.choice("0123456789") for _ in range(7))
        n = base + luhn_digit(base)
        assert R.luhn_ok(n) and "region-ca_sin" not in scanned(f"SIN {n[:3]} {n[3:6]} {n[6:]}")
        checked += 1


@pytest.mark.parametrize("bad", ["9698 658 216", "9698 658 210", "8698 658 215", "9698 658 21"])
def test_a_phn_shaped_number_with_a_bad_check_is_not_a_phn(bad):
    assert "region-ca_bc_phn" not in scanned(f"PHN {bad} noted")


@pytest.mark.parametrize("bad", ["8003 6088 3335 7362", "8003 6188 3335 7361", "9003 6088 3335 7361", "8003 6088 3335 736"])
def test_an_ihi_shaped_number_with_a_bad_check_is_not_an_ihi(bad):
    assert "region-au_ihi" not in scanned(f"IHI {bad} noted")


@pytest.mark.parametrize("text", [
    "SIN 5 mg", "SIN 12 months", "PHN 3 days", "IHI 2 weeks", "OHIP 100 mg", "health card 2 weeks", "Health card number 12",
    "HCN 5", "social insurance 10 units", "personal health 3 times", "individual healthcare identifier 12",
    "sin 20 mg twice daily", "OHIP 1234"])
def test_a_label_word_before_a_dose_or_short_number_changes_nothing(text):
    assert deid.deidentify(text).text == text


@pytest.mark.parametrize("text", [
    "Take 2 tablets after sin", "He confessed his sin.", "The IHI program started in 2010.", "Phone the OHIP office.",
    "A health card was shown.", "The PHN gave advice."])
def test_the_label_words_alone_change_nothing(text):
    assert deid.deidentify(text).text == text


def test_clinical_numbers_do_not_fire_the_new_detectors():
    """A bare nine-digit number passes the SIN check one time in ten and is then labelled a SIN; the generic
    long-number rule removes it either way, so the detector is only asserted to need a valid check."""
    rng = random.Random(77)
    fired = []
    for _ in range(3000):
        text = rng.choice([
            f"Dose {rng.randint(1, 999)} mg, lot {rng.randint(100000, 999999)}", f"Glucose {rng.uniform(2, 30):.1f} mmol/L",
            f"eGFR {rng.randint(10, 120)} mL/min, creatinine {rng.randint(40, 900)} umol/L",
            f"Batch {rng.randint(10**8, 10**9 - 1)}", f"Order {rng.randint(10**9, 10**10 - 1)}-{rng.randint(1, 99)}",
            f"Seen on {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/{rng.randint(2000, 2026)}",
            f"BP {rng.randint(90, 180)}/{rng.randint(50, 110)} mmHg, pulse {rng.randint(40, 140)}"])
        hits = scanned(text) & {"region-ca_bc_phn", "region-au_ihi"}
        if "region-ca_sin" in scanned(text):
            assert R.sin_ok(re.sub(r"\D", "", text))
        if hits:
            fired.append(text)
    assert not fired, fired[:5]


def test_random_digit_strings_fire_a_new_detector_only_when_the_check_passes():
    rng = random.Random(12)
    for _ in range(6000):
        n = rng.choice([9, 10, 16])
        d = "".join(rng.choice("0123456789") for _ in range(n))
        found = scanned(f"ref {d} end")
        assert ("region-ca_sin" in found) <= (n == 9 and R.sin_ok(d))
        assert ("region-ca_bc_phn" in found) <= (n == 10 and R.bc_phn_ok(d))
        assert ("region-au_ihi" in found) <= (n == 16 and R.ihi_ok(d))


def test_one_note_with_every_overlay_identifier():
    rng = random.Random(99)
    for _ in range(25):
        parts = {"aadhaar": G.aadhaar(rng), "tfn": G.tfn(rng), "ihi": G.ihi(rng), "sin": G.sin(rng), "phn": G.bc_phn(rng),
                 "ohip": G.ohip(rng), "pan": G.pan(rng)}
        label = {"aadhaar": "Aadhaar", "tfn": "TFN", "ihi": "IHI", "sin": "SIN", "phn": "PHN", "ohip": "OHIP", "pan": "PAN"}
        text = "Transfer: " + "; ".join(f"{label[k]} {v}" for k, v in parts.items()) + ". Caloradine 10 mg twice daily."
        out = deid.deidentify(text).text
        for v in parts.values():
            assert v not in out
        assert "Caloradine 10 mg twice daily" in out


# --- Catalogue ---------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", NEW_FORMATS)
def test_new_formats_are_documented(fmt):
    spec = CATALOG[fmt]
    assert spec["sources"] and all(s["url"].startswith("https://") for s in spec["sources"])
    assert spec["regions"] in (["AU"], ["CA"]) and spec["gold_kind"] == "ID"
    assert "cannot be excluded" in spec["basis_note"]


def test_published_examples_in_the_catalogue_are_checked_in_tests_above():
    for fmt in ("au_ihi", "ca_sin", "ca_bc_phn"):
        assert CATALOG[fmt]["basis"] == "published_example"
        assert CATALOG[fmt]["sources"][0]["tier"] == "primary"
    assert CATALOG["ca_ohip"]["needs_label"] is True and CATALOG["ca_ohip"]["checksum"].startswith("none")
    assert "No official check-digit rule" in CATALOG["ca_ohip"]["basis_note"]


def test_the_honest_notes_about_secondary_sources_are_kept():
    assert CATALOG["au_medicare"]["sources"][0]["tier"] == "secondary"
    header = (ROOT / "app" / "deid_regions.py").read_text(encoding="utf-8")
    assert "obtainTFNalgorithm" in header and "no UIDAI page" in header and "Provincial Client Registry" in header


def test_corrupted_synthetic_values_fail_their_check():
    rng = random.Random(5)
    for fmt in ("au_ihi", "ca_sin", "ca_bc_phn"):
        for _ in range(100):
            v = B.GENERATORS[fmt](rng)
            bad = B.corrupt(fmt, v, rng)
            assert bad and bad != v and not B.VALIDATORS[fmt](bad)
    assert B.corrupt("ca_ohip", B.g_ohip(rng), rng) is None


def test_rendered_forms():
    v = "8003608833357361"
    assert B.render("au_ihi", v, "spaced") == "8003 6088 3335 7361"
    assert B.render("ca_sin", "999999998", "spaced") == "999 999 998"
    assert B.render("ca_sin", "999999998", "dashed") == "999-999-998"
    assert B.render("ca_bc_phn", "9698658215", "spaced") == "9698 658 215"
    assert B.render("ca_ohip", "1234567890", "dashed") == "1234-567-890"
    for fmt in NEW_FORMATS:
        assert B.render(fmt, B.GENERATORS[fmt](random.Random(1)), "compact")


def test_the_committed_set_covers_the_new_formats_with_full_coverage():
    cases = json.loads((ROOT / "eval" / "ext_pii_regions.json").read_text(encoding="utf-8"))["cases"]
    count = {f: 0 for f in NEW_FORMATS}
    for c in cases:
        for sp in c["spans"]:
            if sp.get("format") in count:
                count[sp["format"]] += 1
    assert all(n >= 150 for n in count.values()), count
    summary = json.loads((ROOT / "eval" / "ext_pii_regions_summary.json").read_text(encoding="utf-8"))
    assert "ca_sin" in json.dumps(summary)


# --- DPD register builder ---------------------------------------------------------------------

INGREDIENTS = [
    {"drug_code": 1, "ingredient_name": "ACETAMINOPHEN"}, {"drug_code": 2, "ingredient_name": "SALBUTAMOL (SALBUTAMOL SULFATE)"},
    {"drug_code": 3, "ingredient_name": "DIPYRONE"}, {"drug_code": 4, "ingredient_name": "EPINEPHRINE BITARTRATE"},
    {"drug_code": 5, "ingredient_name": "NICOTINAMIDE"}]
PRODUCTS = [
    {"drug_code": 1, "class_name": "Human", "brand_name": "TYLENOL"}, {"drug_code": 2, "class_name": "Human", "brand_name": "VENTOLIN HFA"},
    {"drug_code": 3, "class_name": "Veterinary", "brand_name": "DIPYRONE INJ 50%"}, {"drug_code": 4, "class_name": "Human", "brand_name": ""},
    {"drug_code": 99, "class_name": "Human", "brand_name": "NOINGREDIENT"}]


def test_the_register_lists_only_human_products():
    reg = import_dpd.build_register(INGREDIENTS, PRODUCTS, "2026-12-01")
    names = set(reg["names"])
    assert {"acetaminophen", "tylenol", "salbutamol", "salbutamol (salbutamol sulfate)", "ventolin hfa",
            "epinephrine bitartrate", "noingredient"} <= names
    assert "dipyrone" not in names and "dipyrone inj 50%" not in names and "nicotinamide" not in names
    assert reg["register"] == "Health Canada DPD" and reg["version"] == "2026-12-01"
    assert reg["names"] == sorted(reg["names"]) and "OGL-Canada" in reg["source"]


def test_the_register_loads_in_the_app_and_answers_status(tmp_path, monkeypatch):
    reg = import_dpd.build_register(INGREDIENTS, PRODUCTS, "v1")
    (tmp_path / "ca.json").write_text(json.dumps(reg), encoding="utf-8")
    monkeypatch.setenv("GC_REGISTER_DIR", str(tmp_path))
    regions.reset_caches()
    ca = regions.load("CA")
    assert ca.register_status("acetaminophen") == "registered" and ca.register_status("paracetamol") == "registered"
    assert ca.register_status("salbutamol") == "registered" and ca.register_status("albuterol") == "registered"
    assert ca.register_status("Ventolin HFA") == "registered"
    assert ca.register_status("dipyrone") == "not_registered" and ca.register_status("metamizole") == "not_registered"


def test_a_single_object_is_accepted_and_bad_input_is_refused(tmp_path):
    one = tmp_path / "one.json"
    one.write_text(json.dumps({"drug_code": 1, "ingredient_name": "X"}))
    assert import_dpd._rows(one, ("drug_code",)) == [{"drug_code": 1, "ingredient_name": "X"}]
    for body in ("not json", "[]", "[1]", '[{"drug_code": 1}]', "null"):
        bad = tmp_path / "bad.json"
        bad.write_text(body)
        with pytest.raises(import_dpd.DpdError):
            import_dpd._rows(bad, ("drug_code", "ingredient_name"))
    with pytest.raises(import_dpd.DpdError):
        import_dpd._rows(tmp_path / "missing.json", ())


def test_no_human_product_is_an_error():
    with pytest.raises(import_dpd.DpdError):
        import_dpd.build_register(INGREDIENTS, [{"drug_code": 1, "class_name": "Veterinary"}], "v")


def test_the_command_line_writes_the_file(tmp_path, capsys):
    (tmp_path / "ai.json").write_text(json.dumps(INGREDIENTS))
    (tmp_path / "dp.json").write_text(json.dumps(PRODUCTS))
    out = tmp_path / "ca.json"
    assert import_dpd.main(["--ingredients", str(tmp_path / "ai.json"), "--products", str(tmp_path / "dp.json"),
                            "--version", "9", "--out", str(out)]) == 0
    assert json.loads(out.read_text())["version"] == "9"
    assert import_dpd.main(["--ingredients", str(tmp_path / "nope.json"), "--products", str(tmp_path / "dp.json"),
                            "--version", "9", "--out", str(out)]) == 1
    assert "Error" in capsys.readouterr().err


@given(st.text(min_size=0, max_size=40))
@settings(max_examples=100, deadline=None)
def test_name_cleaning_never_returns_a_name_without_letters(raw):
    assert all(re.search(r"[a-z]", n) for n in import_dpd._names(raw))
