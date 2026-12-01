"""Region identifier detectors: every format's valid and invalid cases, check digits, layouts,
mixed-region text, profile independence and precision on numeric clinical text."""

from __future__ import annotations

import random
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import region_samples as G  # noqa: E402

from app import deid, deid_regions as R, regions  # noqa: E402

FORMATS = sorted(G.GENERATORS)
PLAIN_ID = re.compile(r"\[(?:ID|NHS NUMBER)\]")


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("GC_REGION", raising=False)
    monkeypatch.delenv("GC_SITE_REGIONS", raising=False)
    regions.reset_caches()
    yield
    regions.reset_caches()


def detectors(text: str) -> set[str]:
    return {e.detector for e in deid.deidentify(text).entities}


def scanned(text: str) -> set[str]:
    """Every detector that proposed a span, before overlapping candidates are resolved."""
    return {d for _s, _e, _k, _sc, d in R.scan(text, lambda a, b: set(), frozenset())}


def removed(text: str, ident: str) -> bool:
    out = deid.deidentify(text).text
    return ident not in out and re.sub(r"\D", "", ident)[-6:] not in re.sub(r"\D", "", out) and out != text


def with_layout(fmt: str, ident: str) -> list[str]:
    d = re.sub(r"\D", "", ident)
    out = [ident]
    if fmt == "fr_nir":
        out.append(f"{ident[0]} {ident[1:3]} {ident[3:5]} {ident[5:7]} {ident[7:10]} {ident[10:13]} {ident[13:]}")
    if fmt == "nl_bsn":
        out.append(f"{ident[:4]}.{ident[4:6]}.{ident[6:]}")
        out.append(f"{ident[:3]} {ident[3:6]} {ident[6:]}")
    if fmt == "be_insz":
        out.append(f"{ident[:2]}.{ident[2:4]}.{ident[4:6]}-{ident[6:9]}.{ident[9:]}")
    if fmt == "de_idnr":
        out.append(f"{ident[:2]} {ident[2:5]} {ident[5:8]} {ident[8:]}")
    if fmt == "in_aadhaar":
        out += [f"{ident[:4]} {ident[4:8]} {ident[8:]}", f"{ident[:4]}-{ident[4:8]}-{ident[8:]}"]
    if fmt == "au_medicare":
        out.append(f"{ident[:4]} {ident[4:9]} {ident[9:]}")
    if fmt == "au_tfn":
        out.append(f"{ident[:3]} {ident[3:6]} {ident[6:]}")
    if fmt == "mbi":
        out.append(f"{ident[:4]}-{ident[4:7]}-{ident[7:]}")
        out.append(ident.lower())
    if fmt == "es_dni":
        out += [f"{ident[:8]}-{ident[8]}", f"{ident[:8]} {ident[8]}", ident.lower()]
    if fmt == "es_nie":
        out += [f"{ident[0]}-{ident[1:8]}-{ident[8]}", ident.lower()]
    if fmt in ("it_codice_fiscale", "in_pan"):
        out.append(ident.lower())
    if fmt in ("nhs_number", "hc_number"):
        out.append(f"{ident[:3]} {ident[3:6]} {ident[6:]}")
    return out


TEMPLATES = [
    "{}", "Patient ID {}.", "Please check {} before the dose.", "Contact reference: {} for the clinic.",
    "She asked about Caloradine 10 mg. Number {} was on the form.", "({})", "id={}, age 40", "The note says {}, thanks.",
]


# --- Check-digit functions against published examples -------------------------------------

@pytest.mark.parametrize("fn,good,bad", [
    (R.nir_ok, ["295109912611193", "253072B07300470", "253072A07300443", "2 95 10 99 126 111 93"],
     ["295109912611199", "253072C07300443", "29510991261119", "2951099126111933", "", "abcdefghijklmno"]),
    (R.codice_fiscale_ok, ["RCCMNL83S18D969H", "CNTCHR83T41D969D", "BNCLRA01C45F205G", "MRTMTT91D08F205J", "rccmnl83s18d969h"],
     ["RCCMNL83S18D969A", "RCCMNL83S18D969", "RCCMNL83S18D969HH", "RCCMNL83S99D969H", "RCCMNL83X18D969H", "1CCMNL83S18D969H", ""]),
    (R.bsn_ok, ["111222333", "10000008", "123456782"], ["111252333", "000000000", "0", "1112223334", "11122233", "abcdefghi", ""]),
    (R.insz_ok, ["85073003328"], ["85073003329", "85133003328", "85073203328", "00000000000", "8507300332", "850730033288", ""]),
    (R.steuer_id_ok, ["36574261809"],
     ["36574261890", "36554266806", "06574261809", "12345678901", "11111111111", "3657426180", "365742618099", ""]),
    (R.aadhaar_ok, ["234123412346"], ["234123412347", "123412341234", "034123412346", "222222222222", "23412341234", ""]),
    (R.pan_ok, ["ACUPA7085R", "acupa7085r"], ["ABMXA3211G", "ACUPA0000R", "ACUPA7085", "ACUPA70855", "ACUPAA085R", ""]),
    (R.tfn_ok, ["123456782"], ["999999999", "123456783", "000000000", "12345678", "1234567822", ""]),
    (R.nhs_mod11_ok, ["9434765919", "4010232137"],
     ["9434765918", "9434765910", "1111111111", "0000000000", "943476591", "94347659190", "abcdefghij", ""]),
    (R.medicare_au_ok, ["2123456701", "2123456702", "2123456709"], ["2123456801", "2123456700", "1123456701", "7123456701", "2123456", "", "abcdefghij"]),
    (R.mbi_ok, ["1EG4-TE5-MK73", "1EG4TE5MK73", "1eg4te5mk73"],
     ["1EG4-TE5-MK7", "0EG4TE5MK73", "1SG4TE5MK73", "1EG4TE5MK7S", "1EG4TE5MK7", "11G4TE5MK73", "1EGATE5MK73", "", "1EG4TE5BK73"]),
])
def test_published_examples(fn, good, bad):
    for value in good:
        assert fn(value), value
    for value in bad:
        assert not fn(value), value


def test_dni_and_nie_letters_follow_the_ministry_table():
    assert R.dni_ok("12345678", "Z") and R.dni_ok("12345678", "z") and not R.dni_ok("12345678", "A")
    assert [R._DNI_LETTERS[i] for i in (0, 1, 2, 22)] == ["T", "R", "W", "E"]
    assert R.dni_ok("00000000", "T") and R.dni_ok("00000001", "R")
    assert R.nie_ok("X", "1234567", "L") and R.nie_ok("x", "1234567", "l") and not R.nie_ok("X", "1234567", "A")
    assert R.nie_ok("Y", "1234567", R._DNI_LETTERS[11234567 % 23]) and R.nie_ok("Z", "1234567", R._DNI_LETTERS[21234567 % 23])
    assert not R.nie_ok("W", "1234567", "L") and not R.nie_ok("X", "123456", "L") and not R.dni_ok("1234567", "L")
    assert not R.dni_ok("1234567a", "Z")


def test_every_dni_letter_is_reachable_and_unique():
    assert len(set(R._DNI_LETTERS)) == 23 and not set("IÑOU") & set(R._DNI_LETTERS)


def test_nhs_and_hc_rules():
    assert R.nhs_mod11_ok("9434765919")
    assert not R.nhs_mod11_ok("1234567890")          # remainder gives 10: no valid number
    rng = random.Random(3)
    for _ in range(200):
        assert R.nhs_mod11_ok(G.nhs(rng))
        h = G.hc(rng)
        assert R.hc_number_ok(h) and R.nhs_mod11_ok(h) and 32 <= int(h[:2]) <= 39
    assert not R.hc_number_ok("9434765919")


def test_remainder_ten_is_invalid_for_nhs_and_chi():
    rng = random.Random(9)
    seen = 0
    for _ in range(500):
        base = str(rng.randint(1, 9)) + "".join(rng.choice("0123456789") for _ in range(8))
        total = sum(int(d) * w for d, w in zip(base, range(10, 1, -1)))
        if 11 - total % 11 == 10:
            seen += 1
            assert not any(R.nhs_mod11_ok(base + str(c)) for c in range(10))
    assert seen > 10


def test_chi_accepts_either_check_and_needs_a_real_birth_date():
    rng = random.Random(5)
    for _ in range(200):
        m = G.chi_mod11(rng)
        assert R.chi_ok(m)[0]
        l = G.chi_luhn(rng)
        mod11, luhn = R.chi_ok(l)
        assert luhn and not mod11
    assert R.chi_ok("3102991234") == (False, False)      # 31 February
    assert R.chi_ok("3202991234") == (False, False)      # 32 January
    assert R.chi_ok("3113991234") == (False, False)      # month 13
    assert R.chi_ok("3002991234") == (False, False)      # 30 February
    assert R.chi_ok("1111111111") == (False, False)
    assert R.chi_ok("12345") == (False, False) and R.chi_ok("abcdefghij") == (False, False)
    assert R._valid_ddmmyy("290200")                      # 2000 was a leap year
    assert not R._valid_ddmmyy("290201")


def test_verhoeff_known_values():
    assert R.verhoeff_ok("2363") and not R.verhoeff_ok("2364") and not R.verhoeff_ok("2360")
    assert not R.verhoeff_ok("12a4")
    assert R.verhoeff_ok("0")


def test_iban_detection_for_many_countries():
    def iban(country, bban):
        moved = bban + country + "00"
        n = int("".join(str(int(c, 36)) for c in moved))
        return f"{country}{98 - n % 97:02d}{bban}"

    samples = [iban("GB", "NWBK60161331926819"), iban("DE", "370400440532013000"), iban("FR", "20041010050500013M02606"),
               iban("ES", "21000418450200051332"), iban("IT", "X0542811101000000123456"), iban("NL", "ABNA0417164300"),
               iban("BE", "539007547034"), iban("IE", "AIBK93115212345678")]
    for s in samples:
        assert deid._iban_ok(s), s
        assert "[ID]" in deid.deidentify(f"Pay to {s} please").text
    assert deid._iban_ok("GB82WEST12345698765432") and deid._iban_ok("DE89370400440532013000")
    assert deid._iban_ok("FR1420041010050500013M02606") and deid._iban_ok("ES9121000418450200051332")
    assert deid._iban_ok("NL91ABNA0417164300") and deid._iban_ok("BE68539007547034")
    assert not deid._iban_ok("GB82WEST12345698765433") and not deid._iban_ok("DE89370400440532013001")
    assert not deid._iban_ok("GB82WEST1234") and not deid._iban_ok("")
    for good in ("GB82 WEST 1234 5698 7654 32", "DE89 3704 0044 0532 0130 00", "NL91ABNA0417164300"):
        assert "[ID]" in deid.deidentify(f"IBAN {good}.").text
    assert "iban-mod97" not in detectors("IBAN GB82 WEST 1234 5698 7654 33.")


# --- Detection through the de-identifier ---------------------------------------------------------

@pytest.mark.parametrize("fmt", FORMATS)
def test_valid_numbers_are_removed_in_every_context(fmt):
    rng = random.Random(hash(fmt) % 1000)
    gen = G.GENERATORS[fmt]
    total = missed = 0
    for i in range(120):
        ident = gen(rng) if fmt != "it_codice_fiscale" else G.codice_fiscale(rng, i % 4 == 0)
        for layout in with_layout(fmt, ident):
            for template in TEMPLATES[:4]:
                text = template.format(layout)
                total += 1
                if not removed(text, layout):
                    missed += 1
    assert total and 1 - missed / total >= 0.97, (fmt, missed, total)


@pytest.mark.parametrize("fmt", FORMATS)
def test_removal_is_exact_and_idempotent(fmt):
    rng = random.Random(77)
    for _ in range(40):
        ident = G.GENERATORS[fmt](rng)
        text = f"Reference {'OHIP ' if fmt == 'ca_ohip' else ''}{ident} was noted today"
        result = deid.deidentify(text)
        assert PLAIN_ID.search(result.text)
        assert ident not in result.text and result.text.startswith("Reference ") and result.text.endswith(" was noted today")
        assert deid.deidentify(result.text).text == result.text
        spans = [e for e in result.entities if text[e.start:e.end].replace(" ", "") == ident.replace(" ", "")]
        assert spans, (fmt, ident, result.entities)


@pytest.mark.parametrize("fmt", [f for f in FORMATS if f not in ("nhs_number", "hc_number", "chi_number", "ca_ohip")])
def test_the_format_detector_is_what_fires(fmt):
    rng = random.Random(41)
    name = R.FORMAT_DETECTORS[fmt]
    for _ in range(40):
        ident = G.GENERATORS[fmt](rng)
        assert name in scanned(f"The number {ident} appears."), (fmt, ident)


def test_nhs_and_hc_numbers_are_removed_as_nhs_numbers():
    rng = random.Random(2)
    for _ in range(60):
        for ident in (G.nhs(rng), G.hc(rng)):
            r = deid.deidentify(f"NHS {ident[:3]} {ident[3:6]} {ident[6:]} and again {ident}")
            assert r.text.count("[NHS NUMBER]") == 2 and "nhs-mod11" in {e.detector for e in r.entities}


def test_chi_numbers_of_both_check_types():
    rng = random.Random(8)
    for _ in range(60):
        for ident in (G.chi_mod11(rng), G.chi_luhn(rng)):
            r = deid.deidentify(f"CHI {ident} noted")
            assert ident not in r.text and PLAIN_ID.search(r.text)
    luhn_only = G.chi_luhn(rng)
    assert "region-chi_number" in detectors(f"Patient {luhn_only}")
    mod11 = G.chi_mod11(rng)
    assert {"region-chi_number", "nhs-mod11"} & detectors(f"Patient {mod11}")


def test_official_examples_are_removed_in_sentences():
    cases = {
        "295109912611193": "Sécu 295109912611193 dossier", "253072B07300470": "NIR 253072B07300470", "12345678Z": "DNI 12345678Z",
        "X1234567L": "NIE X1234567L", "RCCMNL83S18D969H": "CF RCCMNL83S18D969H", "111222333": "BSN 111222333 genoteerd",
        "85073003328": "RRN 85.07.30-033.28", "36574261809": "Steuer-ID 36 574 261 809", "234123412346": "Aadhaar 2341 2341 2346",
        "ACUPA7085R": "PAN ACUPA7085R", "123456782": "TFN 123 456 782", "2123456701": "Medicare 2123 45670 1",
        "1EG4-TE5-MK73": "MBI 1EG4-TE5-MK73"}
    for ident, text in cases.items():
        r = deid.deidentify(text)
        assert PLAIN_ID.search(r.text), (ident, r.text)
        assert not re.search(r"\d{4}", r.text), (ident, r.text)


# --- Invalid numbers --------------------------------------------------------------------------

def corrupt(ident: str, fmt: str, rng: random.Random) -> str:
    """The same shape with the check digit or letter changed."""
    if fmt == "au_medicare":
        return ident[:8] + str((int(ident[8]) + rng.randint(1, 9)) % 10) + ident[9]
    if ident[-1].isdigit():
        for _ in range(20):
            c = rng.choice("0123456789")
            if c != ident[-1]:
                return ident[:-1] + c
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"
    return ident[:-1] + rng.choice([c for c in letters if c != ident[-1].upper()])


@pytest.mark.parametrize("fmt", [f for f in FORMATS if f not in ("nhs_number", "hc_number", "mbi", "in_pan", "ca_ohip")])
def test_a_wrong_check_digit_is_not_recognised_by_that_format(fmt):
    rng = random.Random(1234)
    validators = {
        "chi_number": lambda s: any(R.chi_ok(s)), "fr_nir": R.nir_ok, "es_dni": lambda s: R.dni_ok(s[:8], s[8]),
        "es_nie": lambda s: R.nie_ok(s[0], s[1:8], s[8]), "it_codice_fiscale": R.codice_fiscale_ok, "nl_bsn": R.bsn_ok,
        "be_insz": R.insz_ok, "de_idnr": R.steuer_id_ok, "in_aadhaar": R.aadhaar_ok, "au_medicare": R.medicare_au_ok,
        "au_tfn": R.tfn_ok, "au_ihi": R.ihi_ok, "ca_sin": R.sin_ok, "ca_bc_phn": R.bc_phn_ok}
    name = R.FORMAT_DETECTORS[fmt]
    checked = 0
    for _ in range(80):
        ident = G.GENERATORS[fmt](rng)
        bad = corrupt(ident, fmt, rng)
        if validators[fmt](bad):
            continue                      # a different valid number by chance (or another format): skipped
        checked += 1
        assert name not in scanned(f"Number {bad} here"), (fmt, bad)
    assert checked > 40


def test_structural_rules_reject_numbers_whose_check_digit_is_fine():
    rng = random.Random(6)
    for _ in range(100):
        n = G.aadhaar(rng)
        assert R.aadhaar_ok(n)
        assert not R.aadhaar_ok("1" + n[1:]) and not R.aadhaar_ok("0" + n[1:])
        s = G.steuer_id(rng)
        assert not R.steuer_id_ok("0" + s[1:])
    assert not R.aadhaar_ok("222222222222")


def test_steuer_id_digit_repetition_rule():
    assert R.steuer_id_ok("36574261809")
    assert not R.steuer_id_ok("36554266806")              # two digits repeat
    assert not R.steuer_id_ok("12345678903")              # no digit repeats
    for four in ("11112345670", "12121212350"):
        assert not R.steuer_id_ok(four)


def test_mbi_excluded_letters_and_positions():
    base = "1EG4TE5MK73"
    assert R.mbi_ok(base)
    for pos in (1, 2, 4, 5, 7, 8):                       # letter or letter-or-digit positions
        for letter in "SLOIBZ":
            assert not R.mbi_ok(base[:pos] + letter + base[pos + 1:]), (pos, letter)
    for pos in (0, 3, 6, 9, 10):                         # digit positions
        assert not R.mbi_ok(base[:pos] + "E" + base[pos + 1:]), pos
    for pos in (1, 4, 7, 8):                             # letter-only positions
        assert not R.mbi_ok(base[:pos] + "7" + base[pos + 1:]), pos
    for pos in (2, 5):                                   # letter or digit
        assert R.mbi_ok(base[:pos] + "7" + base[pos + 1:]) and R.mbi_ok(base[:pos] + "A" + base[pos + 1:])
    assert not R.mbi_ok("0" + base[1:]) and R.mbi_ok("9" + base[1:])


def test_pan_holder_type_and_serial():
    for t in "ABCFGHJKLPT":
        assert R.pan_ok(f"ABC{t}D1234E")
    for t in "DEIMNOQRSUVWXYZ":
        assert not R.pan_ok(f"ABC{t}D1234E")
    assert not R.pan_ok("ABCPD0000E") and not R.pan_ok("ABCPD1234") and not R.pan_ok("ABCPD12345")


def test_medicare_au_first_digit_and_issue_number():
    rng = random.Random(10)
    for _ in range(100):
        m = G.medicare_au(rng)
        assert R.medicare_au_ok(m)
        assert not R.medicare_au_ok(m[:9] + "0")
        assert not R.medicare_au_ok("1" + m[1:]) and not R.medicare_au_ok("7" + m[1:])


def test_insz_century_rule_and_month_limit():
    rng = random.Random(12)
    for _ in range(100):
        assert R.insz_ok(G.insz(rng, False)) and R.insz_ok(G.insz(rng, True))
    assert not R.insz_ok("85133003328") and not R.insz_ok("85073203328")


def test_codice_fiscale_omocodia_and_date():
    rng = random.Random(14)
    for i in range(100):
        cf = G.codice_fiscale(rng, omocodia=True)
        assert R.codice_fiscale_ok(cf), cf
        assert any(ch in R._CF_DIGIT_LETTERS for ch in cf[6:15])
    assert not R.codice_fiscale_ok("RCCMNL83S32D969" + chr(65 + sum(R._cf_value(c, i % 2 == 0) for i, c in enumerate("RCCMNL83S32D969")) % 26))
    assert not R.codice_fiscale_ok("RCCMNL83S00D969" + chr(65 + sum(R._cf_value(c, i % 2 == 0) for i, c in enumerate("RCCMNL83S00D969")) % 26))


# --- Labelled numbers: removed even when the check digit fails ----------------------------------

@pytest.mark.parametrize("text", [
    "BSN: 123456789", "BSN 12345678 genoteerd", "Aadhaar 1234 5678 9012", "aadhar number 123412341234", "TFN 111 111 111",
    "tax file number 123 456 789", "Steuer-ID 12 345 678 901", "Steuer-ID: 12345678901", "IdNr 12345678901",
    "DNI 12345678A", "NIE: X1234567A", "NIF 12345678-A", "NIR 1 23 45 67 890 123 45", "INSEE 123456789012345",
    "codice fiscale RCCMNL83S18D969A", "RRN 12.34.56-789.01", "INSZ 12345678901", "PAN ABCDE1234F", "PAN: AAAAA0000A",
    "Medicare number 1234 56789 1", "medicare card 3123456789", "MBI 1AAAAAAAAAA", "H&C number 3212345678",
    "Health and Care number: 3299999999", "H&C: 32 123 456 78", "CHI number 0101701234", "CHI: 3113991234",
])
def test_labelled_identifiers_are_removed_even_with_a_bad_check_digit(text):
    out = deid.deidentify(text).text
    assert not re.search(r"\d{5}", out) and not re.search(r"[A-Z]{4,5}\d{4}", out), out
    assert deid.PLACEHOLDER.search(out), out


@pytest.mark.parametrize("text", [
    "BSN 100 mg", "TFN 50 mg twice", "PAN 5 days", "Medicare 12 months", "NIE 3 weeks", "DNI 20 mg", "CHI 5 tablets",
    "Aadhaar 12", "MBI 5", "NIR 10 units", "RRN 123",
])
def test_a_label_word_before_a_dose_or_short_number_changes_nothing(text):
    assert deid.deidentify(text).text == text


# --- Mixed-region text and profile independence ----------------------------------------------------

def mixed(rng):
    parts = {fmt: G.GENERATORS[fmt](rng) for fmt in ("nhs_number", "de_idnr", "fr_nir", "es_dni", "it_codice_fiscale",
                                                      "nl_bsn", "in_aadhaar", "mbi", "au_tfn", "in_pan")}
    parts["ssn"] = G.ssn(rng)
    return parts


def test_every_region_is_removed_from_one_note(monkeypatch):
    rng = random.Random(99)
    for _ in range(40):
        parts = mixed(rng)
        text = "Transfer note: " + "; ".join(f"{k} {v}" for k, v in parts.items()) + ". Caloradine 10 mg twice daily."
        outs = {}
        for code in ("US", "UK", "EU"):
            monkeypatch.setenv("GC_REGION", code)
            regions.reset_caches()
            r = deid.deidentify(text)
            outs[code] = r.text
            for v in parts.values():
                assert v not in r.text, (code, v)
            assert "Caloradine 10 mg twice daily." in r.text
        assert outs["US"] == outs["UK"] == outs["EU"]


def test_the_profile_only_raises_scores_and_never_removes_a_span(monkeypatch):
    rng = random.Random(15)
    for fmt in FORMATS:
        ident = G.GENERATORS[fmt](rng)
        text = f"Number {ident} appears."
        base_scores = {d: sc for _s, _e, _k, sc, d in R.scan(text, lambda a, b: set(), frozenset())}
        spans = {}
        for code in ("US", "UK", "EU"):
            monkeypatch.setenv("GC_REGION", code)
            regions.reset_caches()
            r = deid.deidentify(text)
            spans[code] = {(e.start, e.end) for e in r.entities}
            assert r.changed and ident not in r.text
            listed = set(regions.load(code).pii_formats)
            for _s, _e, _k, sc, d in R.scan(text, lambda a, b: set(), frozenset(listed)):
                assert sc >= base_scores[d]
                assert sc - base_scores[d] < 0.035
        assert spans["US"] == spans["UK"] == spans["EU"]


def test_profile_formats_get_a_small_boost(monkeypatch):
    rng = random.Random(16)
    ident = G.steuer_id(rng)
    monkeypatch.setenv("GC_REGION", "US")
    regions.reset_caches()
    us = [e.score for e in deid.deidentify(f"x {ident} y").entities if e.detector == "region-de_idnr"][0]
    monkeypatch.setenv("GC_REGION", "EU")
    regions.reset_caches()
    eu = [e.score for e in deid.deidentify(f"x {ident} y").entities if e.detector == "region-de_idnr"][0]
    assert eu > us and eu - us < 0.05


def test_the_active_profile_in_context_is_used():
    rng = random.Random(17)
    ident = G.steuer_id(rng)
    base = {e.detector: e.score for e in deid.deidentify(f"x {ident} y").entities}["region-de_idnr"]
    with regions.use(regions.load("EU")):
        boosted = {e.detector: e.score for e in deid.deidentify(f"x {ident} y").entities}["region-de_idnr"]
    assert boosted > base


def test_cue_words_raise_the_score_further():
    rng = random.Random(18)
    ident = G.bsn(rng)
    plain = {e.detector: e.score for e in deid.deidentify(f"x {ident} y").entities}["region-nl_bsn"]
    cued = {e.detector: e.score for e in deid.deidentify(f"BSN {ident} y").entities}["region-nl_bsn"]
    assert cued > plain and cued <= 0.99


# --- Precision ----------------------------------------------------------------------------------------

def clinical_strings(n: int, seed: int = 2026) -> list[str]:
    rng = random.Random(seed)
    makers = [
        lambda: f"{rng.choice([0.5, 1, 2, 2.5, 5, 10, 20, 25, 40, 50, 100, 150, 200, 250, 500, 750, 1000])} mg {rng.choice(['daily', 'twice daily', 'at night'])}",
        lambda: f"{rng.randint(1, 5000)} mcg every {rng.randint(1, 24)} hours",
        lambda: f"{rng.randint(1, 600)} mg/kg/day for {rng.randint(1, 60)} days",
        lambda: f"creatinine {rng.uniform(0.4, 9.9):.1f} mg/dL and eGFR {rng.randint(5, 120)} mL/min/1.73m2",
        lambda: f"glucose {rng.uniform(2, 30):.1f} mmol/L, HbA1c {rng.randint(20, 140)} mmol/mol ({rng.uniform(4, 15):.1f}%)",
        lambda: f"BP {rng.randint(80, 220)}/{rng.randint(40, 130)} mmHg, pulse {rng.randint(35, 190)}",
        lambda: f"INR {rng.uniform(0.8, 6):.1f}, K+ {rng.uniform(2.5, 7):.1f} mmol/L, platelets {rng.randint(10, 900)} x10^9/L",
        lambda: f"batch {rng.choice('ABCDEFGH')}{rng.randint(100, 99999)}",
        lambda: f"lot {rng.randint(1, 999999)} expires {rng.randint(2025, 2032)}",
        lambda: f"{rng.randint(1, 40)} weeks, {rng.randint(1, 12)} months, {rng.randint(1, 99)} years",
        lambda: f"{rng.randint(100, 9999)} units over {rng.randint(1, 72)} hours",
        lambda: f"ICD-10 {rng.choice('ABCDEFGHIJKLMNOPQRSTUVWXYZ')}{rng.randint(10, 99)}.{rng.randint(0, 9)}",
        lambda: f"{rng.randint(100000, 999999)} patients were screened across {rng.randint(2, 50)} sites",
        lambda: f"{rng.randint(1000000, 99999999)} mg total exposure",
        lambda: f"{rng.randint(10000000, 999999999)} IU stock",
        lambda: f"{rng.randint(1000000000, 99999999999)} mL",
        lambda: f"dose {rng.randint(1, 999)}/{rng.randint(1, 999)}/{rng.randint(1, 999)}",
        lambda: f"{rng.randint(1, 20)}-{rng.randint(21, 60)} mg per {rng.randint(1, 8)} hours",
        lambda: f"step {rng.randint(1, 9)} {rng.randint(1, 9)} {rng.randint(1, 9)}",
        lambda: f"BSN {rng.randint(1, 999)} mg",
        lambda: f"{rng.uniform(0, 1000000):.3f} g",
        lambda: f"page {rng.randint(1, 900)} of {rng.randint(1, 900)}",
    ]
    return [rng.choice(makers)() for _ in range(n)]


def test_two_thousand_numeric_clinical_strings_trigger_no_region_detector():
    fired = []
    for text in clinical_strings(2000):
        r = deid.deidentify(text)
        hits = [e for e in r.entities if e.detector.startswith("region-")]
        if hits:
            fired.append((text, [(e.detector, text[e.start:e.end]) for e in hits]))
    assert not fired, fired[:10]


def test_clinical_strings_keep_their_doses_and_lab_values():
    for text in clinical_strings(500, seed=7):
        out = deid.deidentify(text).text
        for unit in ("mg/dL", "mmol/L", "mcg", "mmHg", "x10^9/L"):
            if unit in text:
                assert unit in out, (text, out)


def test_random_digit_strings_fire_a_detector_only_when_its_check_passes():
    rng = random.Random(31)
    checks = {
        "region-nl_bsn": lambda d: len(d) in (8, 9) and R.bsn_ok(d), "region-be_insz": lambda d: len(d) == 11 and R.insz_ok(d),
        "region-de_idnr": lambda d: len(d) == 11 and R.steuer_id_ok(d), "region-in_aadhaar": lambda d: len(d) == 12 and R.aadhaar_ok(d),
        "region-au_tfn": lambda d: len(d) == 9 and R.tfn_ok(d), "region-au_medicare": lambda d: len(d) == 10 and R.medicare_au_ok(d),
        "region-fr_nir": lambda d: len(d) == 15 and R.nir_ok(d),
        "region-chi_number": lambda d: len(d) == 10 and any(R.chi_ok(d))}
    per_detector = {k: 0 for k in checks}
    for _ in range(4000):
        n = rng.choice([8, 9, 10, 11, 12, 15])
        digits = "".join(rng.choice("0123456789") for _ in range(n))
        for e in deid.deidentify(f"ref {digits} end").entities:
            if e.detector in checks:
                per_detector[e.detector] += 1
                assert checks[e.detector](digits), (e.detector, digits)
    assert sum(per_detector.values()) > 0


def test_numbers_that_look_like_dates_or_phones_keep_their_kind():
    cases = {"Born 12/03/1985.": "[DATE]", "Seen 2023-10-12.": "[DATE]", "Call 020 7946 0958.": "[PHONE]",
             "Call +44 20 7946 0958.": "[PHONE]", "Card 4111 1111 1111 1111.": "[CARD]", "SSN 123-45-6789.": "[SSN]",
             "NHS 943 476 5919.": "[NHS NUMBER]"}
    for text, placeholder in cases.items():
        assert placeholder in deid.deidentify(text).text, text


def test_lower_case_and_embedded_text():
    assert "[ID]" in deid.deidentify("dni 12345678z").text
    assert "[ID]" in deid.deidentify("mbi 1eg4-te5-mk73").text
    assert "[ID]" in deid.deidentify("cf rccmnl83s18d969h").text
    glued = deid.deidentify("lot12345678Z shipped")
    assert "12345678Z" in glued.text or "[ID]" in glued.text
    assert "x12345678Zx" in deid.deidentify("x12345678Zx").text


def test_placeholders_are_the_existing_set():
    assert deid.PLACEHOLDER.search("[ID]")
    rng = random.Random(21)
    for fmt in FORMATS:
        out = deid.deidentify(f"Number {G.GENERATORS[fmt](rng)}.").text
        assert deid.PLACEHOLDER.search(out), (fmt, out)


def test_every_profile_format_has_a_detector_that_fires():
    seen = set()
    for code in regions.available():
        seen |= set(regions.load(code).pii_formats)
    rng = random.Random(25)
    samples = {"ssn": "SSN 123-45-6789", "mrn": "MRN 4455667", "npi": f"NPI 1234567893", "ni_number": "NI AB 12 34 56 C",
               "uk_postcode": "Lives at SW1A 1AA", "iban": "IBAN GB82 WEST 1234 5698 7654 32"}
    for fmt in sorted(seen):
        assert fmt in R.FORMAT_DETECTORS, fmt
        text = samples.get(fmt) or f"Number {G.GENERATORS[fmt](rng)}"
        assert deid.deidentify(text).changed, (fmt, text)


def test_stdnum_agrees_when_installed():
    stdnum = pytest.importorskip("stdnum")
    from stdnum.de import idnr
    from stdnum.es import dni
    from stdnum.fr import nir
    from stdnum.it import codicefiscale
    from stdnum.nl import bsn

    rng = random.Random(1)
    for _ in range(200):
        assert idnr.is_valid(G.steuer_id(rng)) and nir.is_valid(G.nir(rng)) and dni.is_valid(G.dni(rng))
        assert codicefiscale.is_valid(G.codice_fiscale(rng)) and bsn.is_valid(G.bsn(rng))
    assert stdnum
