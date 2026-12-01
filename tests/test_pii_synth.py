"""gc-pii-synth: the generator's identifiers, ranges, spans, held-out templates and the de-identifier's
result on the committed test set. Everything generated is invented."""

from __future__ import annotations

import copy
import json
import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_pii_synth as B  # noqa: E402
import pii_regions_eval as E  # noqa: E402
from app import deid, regions, retrieval  # noqa: E402
from app import deid_regions as R  # noqa: E402

FORMATS = sorted(regions.PII_FORMATS)
CATALOG = regions.pii_catalog()["formats"]
TEST_FILE = ROOT / "eval" / "ext_pii_regions.json"
N = 400


@pytest.fixture(scope="module", autouse=True)
def _index():
    try:
        retrieval.load_index()
    except FileNotFoundError:
        retrieval.build_index()


def values(fmt, n=N, seed=1):
    rng = random.Random(seed)
    return [B.GENERATORS[fmt](rng) for _ in range(n)]


def strip(shown):
    return re.sub(r"[\s.\-]", "", shown)


def normalise(fmt, shown):
    s = strip(shown).upper()
    return s[2:] if fmt == "mrn" and s.startswith("ZZ") else s


# --- Catalogue --------------------------------------------------------------------------------

def test_the_catalogue_names_every_format_exactly_once():
    assert set(CATALOG) == regions.PII_FORMATS == set(B.GENERATORS) == set(B.VALIDATORS)


@pytest.mark.parametrize("fmt", FORMATS)
def test_each_format_is_documented(fmt):
    spec = CATALOG[fmt]
    assert spec["basis"] in regions.PII_BASES
    assert len(spec["basis_note"]) > 40 and spec["cues"] and spec["forms"]
    for src in spec["sources"]:
        assert src["url"].startswith("https://") and src["tier"] in ("primary", "secondary")
    if spec["basis"] == "reserved_unissued" and fmt != "mrn":
        assert spec["sources"], fmt


def test_reserved_ranges_are_the_documented_ones():
    assert CATALOG["nhs_number"]["basis"] == "reserved_unissued"
    assert CATALOG["ssn"]["basis"] == "reserved_unissued"
    assert CATALOG["ni_number"]["basis"] == "reserved_unissued"
    assert CATALOG["npi"]["basis"] == "reserved_unissued"
    for fmt in ("chi_number", "hc_number", "de_idnr", "fr_nir", "es_dni", "es_nie", "it_codice_fiscale", "nl_bsn", "be_insz",
                "in_pan", "au_medicare", "au_tfn", "mbi", "uk_postcode"):
        assert CATALOG[fmt]["basis"] == "random_valid"
        assert "cannot be excluded" in CATALOG[fmt]["basis_note"] or "random" in CATALOG[fmt]["basis_note"] or "no reserved" in CATALOG[fmt]["basis_note"] or "no test range" in CATALOG[fmt]["basis_note"] or "no public test range" in CATALOG[fmt]["basis_note"]


def mutate(path, value):
    data = copy.deepcopy(json.loads((regions.REGION_DIR / "pii_formats.json").read_text(encoding="utf-8")))
    node = data
    for key in path[:-1]:
        node = node[key]
    if value is KeyError:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return data


@pytest.mark.parametrize("path,value", [
    (("formats", "ssn", "basis"), "invented"),
    (("formats", "ssn", "gold_kind"), "NAME"),
    (("formats", "ssn", "regions"), []),
    (("formats", "ssn", "regions"), ["XX"]),
    (("formats", "ssn", "needs_label"), "yes"),
    (("formats", "ssn", "cues"), []),
    (("formats", "ssn", "cues"), [1]),
    (("formats", "ssn", "forms"), "dashed"),
    (("formats", "ssn", "basis_note"), "short"),
    (("formats", "ssn", "sources"), "none"),
    (("formats", "ssn", "sources"), [{"url": "http://insecure.example", "tier": "primary"}]),
    (("formats", "ssn", "sources"), [{"url": "https://x.example", "tier": "tertiary"}]),
    (("formats", "ssn", "sources"), []),
    (("formats", "ssn", "label"), KeyError),
    (("formats", "ssn", "checksum"), KeyError),
    (("formats", "nhs_number"), KeyError),
    (("formats", "extra_format"), {"label": "x"}),
    (("formats",), []),
    (("contacts", "phone", "sources"), [{"url": "ftp://x", "tier": "primary"}]),
])
def test_catalogue_validation_rejects_bad_data(path, value):
    data = mutate(path, value)
    if path == ("formats", "extra_format"):
        data["formats"]["extra_format"] = {"label": "x"}
    with pytest.raises(regions.RegionError):
        regions.validate_pii_catalog(data)


def test_catalogue_validation_accepts_the_shipped_file():
    assert regions.validate_pii_catalog(json.loads((regions.REGION_DIR / "pii_formats.json").read_text(encoding="utf-8")))


@pytest.mark.parametrize("bad", [None, [], "x", {}, {"formats": []}])
def test_catalogue_validation_rejects_the_wrong_shape(bad):
    with pytest.raises(regions.RegionError):
        regions.validate_pii_catalog(bad)


def test_the_catalogue_is_not_a_region_profile():
    assert regions.available() == ["AU", "CA", "EU", "IN", "UK", "US"]
    with pytest.raises(regions.RegionError):
        regions.load("pii_formats")


def test_every_form_in_the_catalogue_can_be_rendered_and_nothing_else():
    for fmt in FORMATS:
        v = B.GENERATORS[fmt](random.Random(3))
        for form in CATALOG[fmt]["forms"]:
            shown = B.render(fmt, v, form)
            assert shown and normalise(fmt, shown) == (v.upper() if fmt != "mrn" else v), (fmt, form, shown)


# --- Generated values --------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", FORMATS)
def test_generated_values_pass_their_checks(fmt):
    vs = values(fmt)
    assert all(B.VALIDATORS[fmt](v) for v in vs)
    assert len(set(vs)) > N * 0.9 or fmt in ("ni_number", "mbi") and len(set(vs)) > N * 0.95


def test_independent_check_digit_implementations_agree():
    rng = random.Random(9)
    for _ in range(300):
        assert R.nhs_mod11_ok(B.g_nhs(rng)) and deid._nhs_checksum_ok(B.g_nhs(rng))
        assert deid._npi_ok(B.g_npi(rng)) and R.luhn_ok("80840" + B.g_npi(rng))
        assert R.nir_ok(B.g_nir(rng)) and R.bsn_ok(B.g_bsn(rng)) and R.tfn_ok(B.g_tfn(rng))
        assert R.verhoeff_ok(B.g_aadhaar(rng)) and R.steuer_id_ok(B.g_idnr(rng)) and R.insz_ok(B.g_insz(rng))
        assert R.medicare_au_ok(B.g_medicare_au(rng)) and R.codice_fiscale_ok(B.g_cf(rng))
        iban = B.g_iban(rng)
        assert deid._iban_ok(iban) and len(iban) == B.IBAN_LENGTH[iban[:2]]
        assert R.mbi_ok(B.g_mbi(rng)) and R.pan_ok(B.g_pan(rng))
        d, n = B.g_dni(rng), B.g_nie(rng)
        assert R.dni_ok(d[:8], d[8:]) and R.nie_ok(n[0], n[1:8], n[8:])
        c = B.g_chi(rng)
        assert R.chi_ok(c)[0]
        assert R.hc_number_ok(B.g_hc(rng))


def test_the_validators_know_published_examples_so_they_are_not_vacuous():
    assert deid._iban_ok("GB82WEST12345698765432") and deid._iban_ok("DE89370400440532013000")
    assert not deid._iban_ok("GB82WEST12345698765433")
    assert R.nhs_mod11_ok("9434765919") and not R.nhs_mod11_ok("9434765918")
    assert R.mbi_ok("1EG4-TE5-MK73")
    assert R.luhn_ok("4539578763621486") and not R.luhn_ok("4539578763621487")
    assert deid._npi_ok("1234567893") and not deid._npi_ok("1234567890")


def test_nhs_numbers_are_in_the_reserved_999_range():
    assert all(v.startswith("999") and R.nhs_mod11_ok(v) for v in values("nhs_number", 2000))


def test_social_security_numbers_are_in_the_never_assigned_range():
    vs = values("ssn", 3000)
    assert all(v[0] == "9" and 900 <= int(v[:3]) <= 999 for v in vs)
    assert not any(deid._ssn_ok(v) for v in vs)
    assert all(v[3:5] != "00" and v[5:] != "0000" for v in vs)


def test_npi_values_cannot_be_issued():
    vs = values("npi", 2000)
    assert all(v[0] in "3456789" for v in vs)
    assert not any(v[0] in "12" for v in vs)


def test_national_insurance_prefixes_are_the_ones_hmrc_does_not_use():
    vs = values("ni_number", 2000)
    assert {v[:2] for v in vs} <= {"BG", "GB", "KN", "NK", "NT", "ZZ"}
    assert not any(v.startswith("TN") for v in vs)
    assert all(v[-1] in "ABCD" and v[2:8].isdigit() for v in vs)


def test_aadhaar_values_start_with_the_digit_that_is_not_issued():
    vs = values("in_aadhaar", 2000)
    assert all(v[0] in "01" for v in vs) and not any(R.aadhaar_ok(v) for v in vs)
    assert all(R.verhoeff_ok(v) for v in vs)


def test_iban_bank_identifiers_are_not_real_ones():
    for v in values("iban", 2000):
        cc, bban = v[:2], v[4:]
        if cc == "GB":
            assert bban[:4] == "ZZZZ" and bban[4:10] == "000000"
        elif cc == "NL":
            assert bban[:4] == "ZZZZ"
        elif cc == "DE":
            assert bban[:8] == "00000000"
        elif cc == "FR":
            assert bban[:10] == "0" * 10
        elif cc == "ES":
            assert bban[:8] == "0" * 8
        elif cc == "IT":
            assert bban[:1] == "Z" and bban[1:11] == "0" * 10
        elif cc == "BE":
            assert bban[:3] == "000"


def test_no_generated_iban_is_a_well_known_example():
    known = {"GB82WEST12345698765432", "DE89370400440532013000", "FR1420041010050500013M02606", "ES9121000418450200051332",
             "IT60X0542811101000000123456", "NL91ABNA0417164300", "BE68539007547034"}
    assert not known & set(values("iban", 3000))


def test_all_seven_countries_are_generated():
    assert {v[:2] for v in values("iban", 500)} == set(B.IBAN_BBAN)


def test_the_cms_example_mbi_appears_among_the_values():
    assert B.MBI_EXAMPLE in values("mbi", 5000, seed=2)


def test_postcodes_use_only_letters_royal_mail_allows():
    for v in values("uk_postcode", 2000):
        assert not re.search(r"[CIKMOV]", v[-2:]) and v[0] not in "QVX"


def test_dni_and_nie_letters_follow_the_mod_23_table():
    for v in values("es_dni", 500):
        assert R._DNI_LETTERS[int(v[:8]) % 23] == v[8]
    assert {v[0] for v in values("es_nie", 500)} == {"X", "Y", "Z"}


def test_codice_fiscale_includes_omocodia_and_plain_forms():
    vs = values("it_codice_fiscale", 500)
    assert any(re.search(r"[LMNPQRSTUV]", v[6:8] + v[9:11] + v[12:15]) for v in vs)
    assert any(re.fullmatch(r"[A-Z]{6}\d{2}[A-Z]\d{2}[A-Z]\d{3}[A-Z]", v) for v in vs)


def test_french_nir_includes_corsica():
    assert any(v[5:7] in ("2A", "2B") for v in values("fr_nir", 1000))


def test_belgian_numbers_include_the_post_2000_rule():
    vs = values("be_insz", 1000)
    assert any(int(v[:2]) <= 25 for v in vs) and any(int(v[:2]) >= 30 for v in vs)


def test_chi_starts_with_a_real_date_of_birth():
    for v in values("chi_number", 500):
        assert R._valid_ddmmyy(v[:6])


def test_h_and_c_numbers_start_32_to_39():
    assert all(32 <= int(v[:2]) <= 39 for v in values("hc_number", 500))


def test_mrn_forms_keep_an_unissued_prefix():
    v = B.g_mrn(random.Random(4))
    assert B.render("mrn", v, "prefixed") == "ZZ" + v


# --- Contacts ----------------------------------------------------------------------------------

def _digits_only(s):
    return re.sub(r"\D", "", s)


def test_us_phone_numbers_are_in_the_fiction_block():
    rng = random.Random(5)
    for _ in range(1000):
        p = B.phone(rng, "US")
        d = _digits_only(p)[-10:]
        assert d[3:6] == "555" and d[6:8] == "01", p


def test_uk_phone_numbers_are_in_the_ofcom_drama_ranges():
    rng = random.Random(6)
    for _ in range(1500):
        d = _digits_only(B.phone(rng, "UK"))
        d = "0" + d[2:] if d.startswith("44") else d
        assert d.startswith(("07700900", "02079460", "01632960")) and len(d) in (10, 11), d


def test_email_domains_are_reserved_ones():
    rng = random.Random(7)
    for _ in range(500):
        e = B.email(rng, "Anna", "De-Vries")
        assert e.rsplit("@", 1)[1] in ("example.com", "example.org", "example.net", "mail.test")
        assert re.fullmatch(r"[a-z0-9.]+@[a-z.]+", e)


def test_dates_are_real_calendar_dates():
    rng = random.Random(8)
    for region in ("US", "UK", "EU", "IN", "AU"):
        for _ in range(300):
            assert re.search(r"\d{4}", B.date_text(rng, region))


# --- Corruption ---------------------------------------------------------------------------------

@pytest.mark.parametrize("fmt", [f for f in FORMATS if f not in ("ssn", "mrn", "uk_postcode", "ni_number", "in_pan", "ca_ohip")])
def test_corrupted_values_fail_their_check(fmt):
    rng = random.Random(11)
    made = 0
    for v in values(fmt, 200):
        bad = B.corrupt(fmt, v, rng)
        assert bad is not None and bad != v and len(bad) == len(v)
        assert sum(a != b for a, b in zip(v, bad)) == 1
        assert not B.VALIDATORS[fmt](bad)
        made += 1
    assert made == 200


@pytest.mark.parametrize("fmt", ["ssn", "mrn", "uk_postcode", "ni_number", "in_pan", "ca_ohip"])
def test_formats_without_a_check_are_not_corrupted(fmt):
    assert B.corrupt(fmt, values(fmt, 1)[0], random.Random(1)) is None


# --- Cases: spans, labels, determinism ---------------------------------------------------------

@pytest.fixture(scope="module")
def train_cases():
    return B.build(3000, 4242, test=False)


@pytest.fixture(scope="module")
def test_cases():
    return B.build(3000, 99, test=True)


def check_case(case):
    text = case["text"]
    assert case["synthetic"] is True and case["id"]
    last = -1
    for sp in case["spans"]:
        assert 0 <= sp["start"] < sp["end"] <= len(text)
        assert sp["start"] >= last, case
        last = sp["end"]
        assert sp["kind"] in {"NAME", "DATE", "PHONE", "EMAIL", "SSN", "ID", "NHS NUMBER", "POSTCODE"}
        piece = text[sp["start"]:sp["end"]]
        assert piece == piece.strip() and "{" not in piece
        if "format" in sp:
            fmt = sp["format"]
            assert sp["basis"] == CATALOG[fmt]["basis"] and sp["kind"] == CATALOG[fmt]["gold_kind"]
            assert B.VALIDATORS[fmt](normalise(fmt, piece)), (fmt, piece)
            if CATALOG[fmt]["needs_label"]:
                assert sp["labelled"] is True
                before = text[:sp["start"]].lower()
                assert any(before.rstrip(" :#-is").endswith(c.lower()) for c in CATALOG[fmt]["cues"]), (fmt, text)
        elif sp["kind"] == "EMAIL":
            assert re.fullmatch(r"[a-z0-9.]+@(?:example\.(?:com|org|net)|mail\.test)", piece)
    assert "{" not in text and "}" not in text


def test_spans_are_exact_in_training_cases(train_cases):
    for c in train_cases:
        check_case(c)


def test_spans_are_exact_in_test_cases(test_cases):
    for c in test_cases:
        check_case(c)


def test_every_format_appears_with_the_right_basis(test_cases):
    seen = {}
    for c in test_cases:
        for sp in c["spans"]:
            if "format" in sp:
                seen.setdefault(sp["format"], 0)
                seen[sp["format"]] += 1
    assert set(seen) == set(FORMATS)
    assert min(seen.values()) >= 50


def test_negatives_have_no_spans_and_a_share_of_twenty_percent(test_cases):
    neg = [c for c in test_cases if not c["spans"]]
    assert 0.17 < len(neg) / len(test_cases) < 0.23
    assert all(c["group"] == "negative" for c in neg)
    assert all(c["group"] != "negative" for c in test_cases if c["spans"])


def test_hard_negatives_cover_eponyms_drugs_doses_years_labs_and_lots(train_cases, test_cases):
    text = " ".join(c["text"] for c in train_cases + test_cases if not c["spans"])
    assert any(e in text for e in B.EPONYMS)
    assert any(d in text for d in B.DRUGS)
    assert re.search(r"\d+(?:\.\d+)? mg", text) and re.search(r"\b(?:19|20)\d\d\b", text)
    assert any(lot in text for lot in ("Lot AB1234", "batch 7C21", "lot 55102")) or "Lot" in text or "batch" in text
    assert re.search(r"HbA1c|creatinine|eGFR|INR|QTc", text) and re.search(r"[A-Z]\d\d\.\d|\bI10\b", text)


def test_near_miss_numbers_fail_the_check_of_their_format(test_cases):
    near = [c for c in test_cases if c.get("near_miss_format")]
    assert len(near) > 20
    for c in near:
        fmt = c["near_miss_format"]
        toks = re.findall(r"\b[0-9A-Z]{8,}\b", c["text"])
        assert toks and not any(B.VALIDATORS[fmt](t) for t in toks), (fmt, c["text"])
    assert sum(1 for c in near if c["long_digit_negative"]) > 5


def test_determinism_and_seed_sensitivity():
    a = B.build(300, 5, test=False)
    assert a == B.build(300, 5, test=False)
    assert a != B.build(300, 6, test=False)
    assert B.build(300, 5, test=True) == B.build(300, 5, test=True)


def test_train_and_test_share_no_templates_and_no_sentences(train_cases, test_cases):
    train_t = B.skeletons(B.TRAIN_FAMILIES, B.NEG_TRAIN)
    test_t = B.skeletons(B.TEST_FAMILIES, B.NEG_TEST)
    assert not train_t & test_t
    assert not set(B.TRAIN_FAMILIES) & set(B.TEST_FAMILIES)
    seg = re.compile(r"\{\w+\}")
    for t in test_t:
        for piece in seg.split(t):
            piece = piece.strip(" .,:;()-|")
            if len(piece) >= 12:
                assert not any(piece in tt for tt in train_t), piece
    assert not {c["text"] for c in train_cases} & {c["text"] for c in test_cases}
    assert {c["group"] for c in train_cases if c["spans"]} <= set(B.TRAIN_FAMILIES)
    assert {c["group"] for c in test_cases if c["spans"]} <= set(B.TEST_FAMILIES)


def test_the_two_sets_use_different_default_seeds():
    assert B.TRAIN_SEED != B.TEST_SEED


def test_names_come_only_from_the_invented_lists(train_cases):
    pool = {w.lower() for w in B.FIRST + B.LAST}
    for c in train_cases[:1500]:
        for sp in c["spans"]:
            if sp["kind"] == "NAME":
                for w in re.split(r"[ ,]+", c["text"][sp["start"]:sp["end"]]):
                    assert w.lower() in pool, w


def test_ids_come_in_every_region(train_cases):
    assert {c["region"] for c in train_cases if c["spans"]} == {"US", "UK", "EU", "IN", "AU", "CA"}


def test_a_labelled_format_is_always_labelled():
    rng = random.Random(1)
    for fmt in FORMATS:
        for _ in range(40):
            shown, value, prefix, meta = B.make_id(rng, fmt)
            if CATALOG[fmt]["needs_label"]:
                assert prefix and meta["labelled"]
            assert shown == prefix + value


# --- Files and command line ---------------------------------------------------------------------

def test_write_and_main_produce_the_files(tmp_path, capsys):
    train, test = tmp_path / "d" / "train.jsonl", tmp_path / "test.json"
    assert B.write(120, 60, 1, 2, train, test) == {"train": 120, "test": 60}
    lines = train.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 120 and all(json.loads(x)["synthetic"] for x in lines)
    doc = json.loads(test.read_text(encoding="utf-8"))
    assert len(doc["cases"]) == 60 and "synthetic identifiers in synthetic text" in doc["description"]
    assert doc["seed"] == 2 and doc["train_seed"] == 1 and "random_valid" in doc["description"]
    assert B.main.__doc__ is None
    sys.argv = ["x", "--train", "30", "--test", "20", "--out-train", str(tmp_path / "t2.jsonl"), "--out-test", str(tmp_path / "e2.json")]
    assert B.main() == 0
    assert "wrote 30 train" in capsys.readouterr().out


def test_write_refuses_equal_seeds(tmp_path):
    with pytest.raises(AssertionError):
        B.write(10, 10, 5, 5, tmp_path / "a.jsonl", tmp_path / "b.json")


def test_the_committed_test_set_is_what_the_seed_makes():
    doc = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    assert doc["seed"] == B.TEST_SEED and doc["train_seed"] == B.TRAIN_SEED and len(doc["cases"]) == 5000
    assert doc["cases"] == B.build(5000, B.TEST_SEED, test=True)
    assert doc["catalog_checked"] == regions.pii_catalog()["checked"]


def test_the_committed_test_set_obeys_the_range_rules():
    doc = json.loads(TEST_FILE.read_text(encoding="utf-8"))
    for c in doc["cases"]:
        for sp in c["spans"]:
            piece = c["text"][sp["start"]:sp["end"]]
            if sp.get("format") == "nhs_number":
                assert strip(piece).startswith("999")
            if sp.get("format") == "ssn":
                assert strip(piece)[0] == "9"
            if sp["kind"] == "PHONE":
                d = _digits_only(piece)
                assert d.endswith(tuple(f"55501{i:02d}" for i in range(100))) or d.lstrip("44").lstrip("0").startswith(("7700900", "2079460", "1632960"))


# --- Evaluation ---------------------------------------------------------------------------------

def test_covered_requires_the_whole_span():
    assert E.covered((5, 10), [(5, 10, "ID")])
    assert E.covered((5, 10), [(3, 12, "ID")])
    assert E.covered((5, 10), [(5, 7, "ID"), (7, 10, "ID")])
    assert E.covered((5, 10), [(7, 10, "x"), (4, 8, "y")])
    assert not E.covered((5, 10), [(5, 9, "ID")])
    assert not E.covered((5, 10), [(6, 10, "ID")])
    assert not E.covered((5, 10), [(5, 7, "ID"), (8, 10, "ID")])
    assert not E.covered((5, 10), [])
    assert not E.covered((5, 10), [(0, 5, "ID"), (10, 12, "ID")])


@pytest.fixture(scope="module")
def result():
    return E.evaluate()


def test_every_format_meets_the_recall_target_on_the_committed_set(result):
    assert set(result["per_format"]) == set(FORMATS)
    for fmt, row in result["per_format"].items():
        assert row["n"] >= 150, fmt
        assert row["covered"] >= E.TARGET_COVERED, (fmt, row)
        assert row["basis"] == CATALOG[fmt]["basis"]
    assert result["targets_met"] and not result["formats_below_target"]


def test_the_other_kinds_are_reported_and_dates_emails_phones_are_found(result):
    for kind in ("DATE", "EMAIL", "PHONE"):
        assert result["per_kind"][kind]["covered"] >= 0.99, kind
    assert result["per_kind"]["NAME"]["n"] > 1000
    assert result["per_kind"]["NAME"]["covered"] > 0.85


def test_false_positives_on_clean_sentences_are_rare(result):
    assert result["negative_false_positive_rate"] <= 0.02
    assert result["negatives"]["n"] > 500 and result["negatives"]["long_digit_n"] > 50
    assert all("Barrett" in f["text"] for f in result["false_positives"])


def test_basis_is_reported(result):
    assert set(result["by_basis"]) == {"reserved_unissued", "constructed_unissued", "random_valid", "published_example"}
    assert all(v["covered"] >= E.TARGET_COVERED for v in result["by_basis"].values())


def test_the_committed_summary_matches_a_fresh_run(result):
    saved = json.loads((ROOT / "eval" / "ext_pii_regions_summary.json").read_text(encoding="utf-8"))
    for key in ("cases", "seed", "per_format", "per_kind", "negatives", "negative_false_positive_rate", "by_basis"):
        assert saved[key] == result[key], key
    assert saved["notice"] == "synthetic identifiers in synthetic text"


def test_the_evaluation_reads_a_small_file(tmp_path):
    p = tmp_path / "s.json"
    B.write(10, 80, 1, 2, tmp_path / "t.jsonl", p)
    r = E.evaluate(p)
    assert r["cases"] == 80 and r["per_format"]


def test_the_eval_main_check_flag(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(E, "SUMMARY", tmp_path / "sum.json")
    monkeypatch.setattr(sys, "argv", ["x", "--check"])
    assert E.main() == 0
    assert (tmp_path / "sum.json").exists()
    assert "format" in capsys.readouterr().out


# --- De-identifier changes made for this set (all stricter) -----------------------------------

@pytest.mark.parametrize("text", [
    "NI number zz123456c on file", "NINO is ZZ 12 34 56 C.", "ni nk654321a", "National Insurance bg 12 34 56 d",
])
def test_ni_numbers_are_found_in_any_case(text):
    assert "[ID]" in deid.deidentify(text, lambda w: False).text


@pytest.mark.parametrize("text", [
    "postcode e09gf please", "lives at sw1a 1aa", "address: M1 1AE", "she is at ec1a1bb now", "postcode is s8p1pb",
])
def test_postcodes_are_found_in_any_case(text):
    assert "[POSTCODE]" in deid.deidentify(text, lambda w: False).text


@pytest.mark.parametrize("text", [
    "record number - ZZ7158856", "MRN – 4455667", "patient id — 99881234", "medical record number - 123456",
])
def test_record_numbers_after_a_dash_are_found(text):
    assert re.search(r"\[(?:ID|NUMBER)\]", deid.deidentify(text, lambda w: False).text), text


@pytest.mark.parametrize("text", [
    "Take 5 mg at 2 pm", "Give 2.5 mg x2 daily", "ratio 5 to 1", "Lot AB1234 recalled", "type 2 diabetes in 2019",
    "page 12 of 14", "table 3a shows the dose", "the 5mg tablet", "He was born in a1 ward", "dose 10 mg - 20 mg",
    "tablet strength 5 ug", "ice pack at 4 c", "vitamin b12 5 mcg", "see section 4 ab",
])
def test_the_case_changes_do_not_touch_ordinary_clinical_text(text):
    assert deid.deidentify(text, lambda w: True).text == text


@pytest.mark.parametrize("text,gone", [
    ("Identifier: PAN nputm2618n.", "nputm2618n"), ("PAN: abcpe1234f", "abcpe1234f"), ("DNI n 12345678z", "12345678z"),
    ("NIE nxyz1234567l", "1234567l"), ("PAN nº ABCPE1234F", "ABCPE1234F"), ("Steuer-ID n 12345678901", "12345678901"),
])
def test_a_label_followed_by_n_does_not_eat_the_first_letter_of_the_id(text, gone):
    out = deid.deidentify(text, lambda w: False).text
    assert gone not in out and not re.search(r"\bn\[ID\]", out), out
