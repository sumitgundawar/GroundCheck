"""Identifier detectors for region profiles (UK, US, EU, India, Australia).

Each detector checks the published structure and check digit of a national or
health identifier, so a valid-looking number is removed and an arbitrary digit
string is left to the generic rules. All of them run for every region: a German
tax number in a UK note is still removed. The active profile only raises the
score of the formats it lists. Nothing here loosens anything.

Specifications (checked 2026-11-28; "primary" is the issuing body, "secondary"
is a published reference or an independent implementation that agrees):

- NHS number, Health and Care (Northern Ireland) number: ten digits, weights
  10..2 on the first nine, check = 11 - (sum mod 11), 11 -> 0, 10 invalid.
  Primary: NHS Data Dictionary, NHS NUMBER.
  https://archive.datadictionary.nhs.uk/DD%20Release%20May%202024/attributes/nhs_number.html
  The Health and Care number uses the same check and a reserved range (first
  two digits 32 to 39). Primary: NHS Wales Data Dictionary, Health and Care Number.
- CHI number (Scotland): ten digits, first six are DDMMYY. Check digit is the
  same mod-11 as the NHS number. Public Health Scotland also accepts a Luhn
  (mod-10) check digit from August 2026, so either check is accepted.
  Primary: Public Health Scotland, chi_check and "Working with CHI numbers".
  https://code.publichealthscotland.scot/phsmethods/reference/chi_check.html
- US Social Security number: area not 000, 666 or 900-999; group not 00;
  serial not 0000. Primary: SSA, SSN randomization.
  https://www.ssa.gov/employer/randomization.html (this repository already
  applied these rules before this module).
- US Medicare Beneficiary Identifier: 11 characters, no dashes in data, no
  S L O I B Z; positions 1 digit 1-9, 2 letter, 3 letter or digit, 4 digit,
  5 letter, 6 letter or digit, 7 digit, 8 letter, 9 letter, 10 digit, 11 digit.
  Primary: CMS, Understanding the MBI (positions 4, 7, 10, 11 numeric and the
  excluded letters confirmed from CMS and HHS text; the remaining positions
  follow the same table and agree with Microsoft's published pattern).
  https://www.cms.gov/medicare/new-medicare-card/understanding-the-mbi.pdf
- UK National Insurance number: two letters, six digits, A-D. Existing
  detector in app/deid.py. Primary: HMRC NIM39110.
  https://www.gov.uk/hmrc-internal-manuals/national-insurance-manual/nim39110
- France NIR: 13 digits plus key = 97 - (first 13 mod 97), department 2A and
  2B counted as 19 and 18. Primary (structure): INSEE
  https://www.insee.fr/en/metadonnees/definition/c1409 ; key algorithm:
  secondary, python-stdnum fr.nir and consumer-guide pages agree.
- Spain DNI and NIE: DNI is 8 digits and a letter, letter =
  "TRWAGMYFPDXBNJZSQVHLCKE"[number mod 23]. NIE is X, Y or Z, 7 digits and a
  letter, X/Y/Z replaced by 0/1/2. Primary: Ministerio del Interior.
  https://www.interior.gob.es/opencms/es/servicios-al-ciudadano/tramites-y-gestiones/dni/calculo-del-digito-de-control-del-nif-nie/
- Italy codice fiscale: 16 characters, check letter from odd/even position
  tables, sum mod 26, A=0. Omocodia replaces digits with LMNPQRSTUV. Secondary:
  Wikipedia "Italian fiscal code" (full tables) and python-stdnum it.codicefiscale agree.
  Primary decree: Ministero delle Finanze, 23 December 1976.
- Netherlands BSN: 9 digits (8 with an omitted leading zero), elfproef
  weights 9,8,7,6,5,4,3,2,-1, sum divisible by 11 and not zero. Secondary:
  Dutch government pages confirm 9 digits; algorithm from python-stdnum nl.bsn
  and the elfproef reference implementation.
- Belgium national register number (INSZ/NISS): 11 digits YYMMDD NNN CC,
  CC = 97 - (first nine digits mod 97); for people born from 2000 the digit 2
  is put in front of the nine digits. Primary: Rijksregister IT000.
  https://www.rijksregister.fgov.be/sites/default/files/documents/nl/rijksregister/onderrichtingen/IT-lijst/IT000_Rijksregisternummer.pdf
  (the PDF text could not be extracted here; the 97 rule and the 2000 rule were
  confirmed from the Rijksregister search summary and python-stdnum be.nn).
  Numbers with a month above 12 (unknown birth date) are not recognised.
- Germany Steuer-ID: 11 digits, first digit not 0, among the first ten
  exactly one digit repeats (two or three times), check digit by ISO 7064
  MOD 11,10. Secondary: python-stdnum de.idnr; BZSt confirms 11 digits with a
  check digit (the digit-repeat rule is from the same implementation and the
  BMF description of the number being generated at random).
- India Aadhaar: 12 digits, first digit 2-9, Verhoeff check digit, not a
  palindrome. Secondary: python-stdnum in.aadhaar, Microsoft Purview definition;
  no UIDAI page stating the rule was found on 2026-12-01.
- India PAN: AAAAA9999A, 4th letter is the holder type (A B C F G H J K L P T),
  no check digit, digits not 0000. Primary for the layout: Income Tax Department
  FAQ on PAN (4th character status, 5th the surname or name initial, digits
  0001-9999, last an alphabetic check character whose rule is not published
  there). https://www.incometaxindia.gov.in/documents/d/guest/faqs-on-permanent-account-number
- Australia Medicare number: 10 digits, first 2-6, digits 1-8 weighted
  1,3,7,9,1,3,7,9, sum mod 10 is digit 9, digit 10 is the issue number (1-9).
  Secondary: python-stdnum and independent implementations. The Digital Health
  namespace entry
  (https://developer.digitalhealth.gov.au/namespaces/id/medicare-number/index.html)
  and HL7 AU au-medicarecardnumber confirm only the 10 or 11 digit length; the
  weights and first-digit range were not read from a primary page (2026-12-01).
- Australia TFN: 9 digits, weights 1,4,3,7,5,8,6,9,10, sum divisible by 11.
  Secondary: python-stdnum au.tfn and independent implementations. The ATO says
  the algorithm is supplied to registered software developers on request
  (https://softwaredevelopers.ato.gov.au/obtainTFNalgorithm), so no primary text
  was read. The older 8-digit TFN is not recognised.
- Australia IHI (Individual Healthcare Identifier): 16 digits, prefix 800360,
  Luhn check over all 16. Source: HL7 Australia AU Base, StructureDefinition
  au-ihi, invariants inv-ihi-value-0..2 (checked 2026-12-01), which also gives
  the example value 8003608833357361.
  https://hl7.org.au/fhir/4.1.0/StructureDefinition-au-ihi.html
  The Digital Health Agency namespace page could not be reached that day.
- Canada SIN (Social Insurance Number): 9 digits, Luhn. Primary: Canada Revenue
  Agency, "Validating a Social Insurance Number -- Example" (archived copy of
  www.cra-arc.gc.ca/eservices/magmedia/sin-e.pdf), which works the check on
  999 999 998; the check digit is position 9. Numbers starting 0 or 8 are not
  matched (python-stdnum ca.sin; Wikipedia gives 0 as CRA tax numbers and 8 as
  business numbers, uncited), a 9 means a temporary resident (canada.ca).
- Canada British Columbia PHN (Personal Health Number): 10 digits, first digit
  9, weights 2,4,8,5,10,9,7,3 on digits 2-9, each product mod 11, sum of the
  remainders, check = 11 - (sum mod 11), 10 or 11 invalid. Primary: BC Ministry
  of Health, Conformance Standards Vol 4B (Provincial Client Registry) v3.7
  2026-02-20, section 3.0, with the worked example 9698658215. The document
  calls a result of 11 invalid too; python-stdnum ca.bc_phn would accept a check
  digit 0 there, so the two differ on that one case and this module follows BC.
  https://www2.gov.bc.ca/assets/gov/health/practitioner-pro/software-development-guidelines/conformance-standards/vol-4b-app-rules-pcr.pdf
- Canada Ontario health number (OHIP): ten digits and a two-letter version
  code (Ministry of Health, HCV technical specification v4.6, October 2025,
  and reference manual 2024-10-10). Neither document states a check-digit
  rule; vendor pages call it Mod 10 but that is not an official source, so no
  checksum is applied and the number is removed only beside a label.
- IBAN: ISO 13616 mod 97 (existing detector in app/deid.py).

Where only a secondary source was reachable the table above says so. The
check-digit algorithms were cross-checked against python-stdnum in the tests
when it is installed."""

from __future__ import annotations

import re
from datetime import date
from typing import Callable

# --- Validators -------------------------------------------------------------


def nhs_mod11_ok(digits: str) -> bool:
    if len(digits) != 10 or not digits.isdigit() or len(set(digits)) == 1:
        return False
    check = 11 - sum(int(d) * w for d, w in zip(digits[:9], range(10, 1, -1))) % 11
    check = 0 if check == 11 else check
    return check != 10 and check == int(digits[9])


def hc_number_ok(digits: str) -> bool:
    return nhs_mod11_ok(digits) and 32 <= int(digits[:2]) <= 39


def luhn_ok(digits: str) -> bool:
    if not digits.isdigit():
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2:
            n = n * 2 - 9 if n > 4 else n * 2
        total += n
    return total % 10 == 0


def _valid_ddmmyy(text: str) -> bool:
    day, month, yy = int(text[:2]), int(text[2:4]), int(text[4:6])
    for year in (1900 + yy, 2000 + yy):
        try:
            date(year, month, day)
            return True
        except ValueError:
            continue
    return False


def chi_ok(digits: str) -> tuple[bool, bool]:
    """(valid by mod 11, valid by Luhn) for ten digits that start with a real date of birth."""
    if len(digits) != 10 or not digits.isdigit() or len(set(digits)) == 1 or not _valid_ddmmyy(digits[:6]):
        return False, False
    return nhs_mod11_ok(digits), luhn_ok(digits)


def mbi_ok(text: str) -> bool:
    return bool(_MBI_STRICT.fullmatch(text.replace("-", "").upper()))


def nir_ok(text: str) -> bool:
    t = re.sub(r"\s", "", text).upper()
    if len(t) != 15 or not t[:5].isdigit() or not t[7:].isdigit() or not (t[5:7].isdigit() or t[5:7] in ("2A", "2B")):
        return False
    body = t[:5] + {"2A": "19", "2B": "18"}.get(t[5:7], t[5:7]) + t[7:13]
    return int(t[13:]) == 97 - int(body) % 97


_DNI_LETTERS = "TRWAGMYFPDXBNJZSQVHLCKE"


def dni_ok(number: str, letter: str) -> bool:
    return number.isdigit() and len(number) == 8 and _DNI_LETTERS[int(number) % 23] == letter.upper()


def nie_ok(prefix: str, number: str, letter: str) -> bool:
    if prefix.upper() not in "XYZ" or not (number.isdigit() and len(number) == 7):
        return False
    return _DNI_LETTERS[int("XYZ".index(prefix.upper()) * 10**7 + int(number)) % 23] == letter.upper()


_CF_ODD = [1, 0, 5, 7, 9, 13, 15, 17, 19, 21, 2, 4, 18, 20, 11, 3, 6, 8, 12, 14, 16, 10, 22, 25, 24, 23]
_CF_DIGIT_LETTERS = "LMNPQRSTUV"


def _cf_value(ch: str, odd: bool) -> int:
    n = int(ch) if ch.isdigit() else ord(ch) - 65
    return _CF_ODD[n] if odd else n


def codice_fiscale_ok(text: str) -> bool:
    t = text.upper()
    if not _CF.fullmatch(t):
        return False
    total = sum(_cf_value(c, i % 2 == 0) for i, c in enumerate(t[:15]))
    if chr(65 + total % 26) != t[15]:
        return False
    day = (_cf_digit(t[9]) * 10 + _cf_digit(t[10])) % 40
    return 1 <= day <= 31


def _cf_digit(ch: str) -> int:
    return int(ch) if ch.isdigit() else _CF_DIGIT_LETTERS.index(ch)


def bsn_ok(digits: str) -> bool:
    if not digits.isdigit() or len(digits) not in (8, 9):
        return False
    d = digits.zfill(9)
    if int(d) == 0:
        return False
    return (sum((9 - i) * int(c) for i, c in enumerate(d[:8])) - int(d[8])) % 11 == 0


def insz_ok(digits: str) -> bool:
    if len(digits) != 11 or not digits.isdigit() or int(digits) == 0:
        return False
    month, day = int(digits[2:4]), int(digits[4:6])
    if month > 12 or day > 31:
        return False
    base, check = digits[:9], int(digits[9:])
    return any(97 - int(prefix + base) % 97 == check for prefix in ("", "2"))


def steuer_id_ok(digits: str) -> bool:
    if len(digits) != 11 or not digits.isdigit() or digits[0] == "0":
        return False
    counts = [digits[:10].count(d) for d in set(digits[:10]) if digits[:10].count(d) > 1]
    if len(counts) != 1 or counts[0] not in (2, 3):
        return False
    product = 10
    for ch in digits[:10]:
        total = (int(ch) + product) % 10 or 10
        product = total * 2 % 11
    check = 11 - product
    return (0 if check == 10 else check) == int(digits[10])


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5), (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7), (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3), (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4), (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7), (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8))


def verhoeff_ok(digits: str) -> bool:
    if not digits.isdigit():
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def aadhaar_ok(digits: str) -> bool:
    return len(digits) == 12 and digits[0] in "23456789" and digits != digits[::-1] and verhoeff_ok(digits)


def pan_ok(text: str) -> bool:
    t = text.upper()
    return bool(_PAN.fullmatch(t)) and t[5:9] != "0000"


def medicare_au_ok(digits: str) -> bool:
    if len(digits) != 10 or not digits.isdigit() or digits[0] not in "23456" or digits[9] == "0":
        return False
    return sum(int(d) * w for d, w in zip(digits[:8], (1, 3, 7, 9, 1, 3, 7, 9))) % 10 == int(digits[8])


def tfn_ok(digits: str) -> bool:
    if len(digits) != 9 or not digits.isdigit() or int(digits) == 0:
        return False
    return sum(int(d) * w for d, w in zip(digits, (1, 4, 3, 7, 5, 8, 6, 9, 10))) % 11 == 0


def sin_ok(digits: str) -> bool:
    return len(digits) == 9 and digits.isdigit() and digits[0] not in "08" and luhn_ok(digits)


_PHN_WEIGHTS = (2, 4, 8, 5, 10, 9, 7, 3)


def bc_phn_ok(digits: str) -> bool:
    if len(digits) != 10 or not digits.isdigit() or digits[0] != "9":
        return False
    check = 11 - sum(int(d) * w % 11 for d, w in zip(digits[1:9], _PHN_WEIGHTS)) % 11
    return check < 10 and check == int(digits[9])


def ihi_ok(digits: str) -> bool:
    return len(digits) == 16 and digits.isdigit() and digits.startswith("800360") and luhn_ok(digits)


# --- Patterns ---------------------------------------------------------------

_MBI_LETTER = "[AC-HJKMNP-RT-Y]"
_MBI_STRICT = re.compile(rf"[1-9]{_MBI_LETTER}(?:{_MBI_LETTER}|\d)\d{_MBI_LETTER}(?:{_MBI_LETTER}|\d)\d{_MBI_LETTER}{_MBI_LETTER}\d\d")
_MBI = re.compile(
    rf"(?<![\w-])([1-9]{_MBI_LETTER}(?:{_MBI_LETTER}|\d)\d)-?({_MBI_LETTER}(?:{_MBI_LETTER}|\d)\d)-?"
    rf"({_MBI_LETTER}{_MBI_LETTER}\d\d)(?![\w-])", re.IGNORECASE)
_CF_X = "[0-9LMNPQRSTUV]"
_CF = re.compile(rf"[A-Z]{{6}}{_CF_X}{{2}}[ABCDEHLMPRST]{_CF_X}{{2}}[A-Z]{_CF_X}{{3}}[A-Z]")
_CF_FIND = re.compile(rf"(?<![\w-])[A-Z]{{6}}{_CF_X}{{2}}[ABCDEHLMPRST]{_CF_X}{{2}}[A-Z]{_CF_X}{{3}}[A-Z](?![\w-])", re.IGNORECASE)
_DNI = re.compile(r"(?<![\w-])(\d{8})[- ]?([A-Za-z])(?![\w-])")
_NIE = re.compile(r"(?<![\w-])([XYZxyz])[- ]?(\d{7})[- ]?([A-Za-z])(?![\w-])")
_NIR = re.compile(r"(?<![\w-])([1-9]) ?(\d{2}) ?(\d{2}) ?(\d{2}|2[ABab]) ?(\d{3}) ?(\d{3}) ?(\d{2})(?![\w-])")
_BSN = re.compile(r"(?<![\w.-])(?:\d{9}|\d{8}|\d{4}\.\d{2}\.\d{3}|\d{3}[ -]\d{3}[ -]\d{3})(?![\w-]|\.\d)")
_INSZ = re.compile(r"(?<![\w.-])(?:\d{11}|\d{2}\.\d{2}\.\d{2}-\d{3}\.\d{2}|\d{2} \d{2} \d{2} \d{3} \d{2})(?![\w-]|\.\d)")
_STEUER = re.compile(r"(?<![\w.-])(?:\d{11}|\d{2} \d{3} \d{3} \d{3})(?![\w-]|\.\d)")
_AADHAAR = re.compile(r"(?<![\w.-])(?:\d{12}|\d{4}[ -]\d{4}[ -]\d{4})(?![\w-]|\.\d)")
_PAN = re.compile(r"[A-Z]{3}[ABCFGHJKLPT][A-Z]\d{4}[A-Z]")
_PAN_FIND = re.compile(r"(?<![\w-])[A-Za-z]{3}[ABCFGHJKLPTabcfghjklpt][A-Za-z]\d{4}[A-Za-z](?![\w-])")
_MEDICARE_AU = re.compile(r"(?<![\w-])(?:\d{10}|\d{4} \d{5} \d)(?![\w-])")
_TFN = re.compile(r"(?<![\w.-])(?:\d{9}|\d{3} \d{3} \d{3})(?![\w-]|\.\d)")
_SIN = re.compile(r"(?<![\w.-])(?:\d{9}|\d{3}[ -]\d{3}[ -]\d{3})(?![\w-]|\.\d)")
_PHN = re.compile(r"(?<![\w.-])(?:9\d{9}|9\d{3}[ -]\d{3}[ -]\d{3})(?![\w-]|\.\d)")
_IHI = re.compile(r"(?<![\w.-])(?:\d{16}|\d{4}[ -]\d{4}[ -]\d{4}[ -]\d{4})(?![\w-]|\.\d)")
_TEN = re.compile(r"(?<![\w-])\d{10}(?![\w-])")
_REGION_LABELLED = re.compile(
    r"\b(?:H&C(?: (?:number|no\.?))?|health (?:and|&) care (?:number|no\.?)|CHI(?: (?:number|no\.?))?|"
    r"DNI|NIE|NIF|NIR|INSEE|BSN|burgerservicenummer|sofinummer|RRN|INSZ|NISS|rijksregisternummer|"
    r"codice fiscale|Steuer-?ID(?:entifikationsnummer)?|IdNr|steuerliche identifikationsnummer|"
    r"aadhaar|aadhar|UIDAI|PAN|TFN|tax file number|medicare(?: card)?(?: number| no\.?)?|MBI|"
    r"medicare beneficiary (?:identifier|id|number)|SIN|social insurance (?:number|no\.?)|IHI|"
    r"individual healthcare identifier|PHN|personal health (?:number|no\.?)|OHIP(?: (?:number|no\.?))?|"
    r"health card(?: (?:number|no\.?))?|HCN)"
    r"\s*(?:is|:|#|=|[-–—]|n[ºo°.])?\s*"
    r"((?=[A-Za-z0-9]*\d)[A-Za-z0-9]{8,18}\b|(?:[A-Za-z]{1,3}[ -]?)?\d[\dA-Za-z]*(?:[ .-]\d[\dA-Za-z]*){0,7})",
    re.IGNORECASE,
)

_CUES = {
    "chi_number": frozenset("chi scotland scottish".split()),
    "hc_number": frozenset("h&c health care northern ireland".split()),
    "mbi": frozenset("mbi medicare beneficiary".split()),
    "fr_nir": frozenset("nir insee securite sécurité sociale vitale".split()),
    "es_dni": frozenset("dni nif documento identidad".split()),
    "es_nie": frozenset("nie nif extranjero".split()),
    "it_codice_fiscale": frozenset("codice fiscale cf".split()),
    "nl_bsn": frozenset("bsn burgerservicenummer sofinummer".split()),
    "be_insz": frozenset("rrn insz niss rijksregisternummer".split()),
    "de_idnr": frozenset("steuer steuerid steuer-id identifikationsnummer idnr".split()),
    "in_aadhaar": frozenset("aadhaar aadhar uidai".split()),
    "in_pan": frozenset("pan permanent account".split()),
    "au_medicare": frozenset("medicare".split()),
    "au_tfn": frozenset("tfn tax file".split()),
    "au_ihi": frozenset("ihi individual healthcare identifier".split()),
    "ca_sin": frozenset("sin social insurance".split()),
    "ca_bc_phn": frozenset("phn personal health bc british columbia".split()),
}

KIND = "national ID number"

# format id -> the detector name recorded on the removed span
FORMAT_DETECTORS = {
    "ssn": "ssn", "mrn": "labelled-id", "npi": "npi-luhn", "nhs_number": "nhs-mod11", "iban": "iban-mod97",
    "ni_number": "ni", "uk_postcode": "postcode", "chi_number": "region-chi_number", "hc_number": "nhs-mod11",
    "mbi": "region-mbi", "fr_nir": "region-fr_nir", "es_dni": "region-es_dni", "es_nie": "region-es_nie",
    "it_codice_fiscale": "region-it_codice_fiscale", "nl_bsn": "region-nl_bsn", "be_insz": "region-be_insz",
    "de_idnr": "region-de_idnr", "in_aadhaar": "region-in_aadhaar", "in_pan": "region-in_pan",
    "au_medicare": "region-au_medicare", "au_tfn": "region-au_tfn", "au_ihi": "region-au_ihi",
    "ca_sin": "region-ca_sin", "ca_bc_phn": "region-ca_bc_phn", "ca_ohip": "region-labelled"}

_UNIT_FOLLOWS = re.compile(r"\s*(?:mg|mcg|µg|g|kg|ml|mL|l|units?|iu|IU|mmol|%|tablets?|doses?|hours?|hrs?|days?|"
                           r"weeks?|months?|years?)\b")


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


def scan(text: str, near: Callable[[int, int], set], boost: frozenset = frozenset()
         ) -> list[tuple[int, int, str, float, str]]:
    """(start, end, kind, score, detector) for each region identifier found. `near(start, end)`
    gives the lower-case words around a span; `boost` is the active profile's formats."""
    out: list[tuple[int, int, str, float, str]] = []

    def add(m: re.Match, fmt: str, base: float, group: int = 0) -> None:
        start, end = m.span(group)
        if _UNIT_FOLLOWS.match(text, end):
            return
        score = base
        if near(start, end) & _CUES.get(fmt, frozenset()):
            score = max(score, base + 0.07)
        if fmt in boost:
            score += 0.03
        out.append((start, end, KIND, round(min(score, 0.99), 3), f"region-{fmt}"))

    for m in _TEN.finditer(text):
        mod11, luhn = chi_ok(m.group(0))
        if mod11:
            add(m, "chi_number", 0.86)
        elif luhn:
            add(m, "chi_number", 0.85)
        if medicare_au_ok(m.group(0)):
            add(m, "au_medicare", 0.88)
    for m in _MEDICARE_AU.finditer(text):
        if " " in m.group(0) and medicare_au_ok(_digits(m.group(0))):
            add(m, "au_medicare", 0.88)
    for m in _MBI.finditer(text):
        if mbi_ok(m.group(0)):
            add(m, "mbi", 0.95)
    for m in _NIR.finditer(text):
        if nir_ok(m.group(0)):
            add(m, "fr_nir", 0.92)
    for m in _DNI.finditer(text):
        if dni_ok(m.group(1), m.group(2)):
            add(m, "es_dni", 0.85)
    for m in _NIE.finditer(text):
        if nie_ok(m.group(1), m.group(2), m.group(3)):
            add(m, "es_nie", 0.88)
    for m in _CF_FIND.finditer(text):
        if codice_fiscale_ok(m.group(0)):
            add(m, "it_codice_fiscale", 0.95)
    for m in _BSN.finditer(text):
        if bsn_ok(_digits(m.group(0))):
            add(m, "nl_bsn", 0.88)
    for m in _INSZ.finditer(text):
        if insz_ok(_digits(m.group(0))):
            add(m, "be_insz", 0.9)
    for m in _STEUER.finditer(text):
        if steuer_id_ok(_digits(m.group(0))):
            add(m, "de_idnr", 0.9)
    for m in _AADHAAR.finditer(text):
        if aadhaar_ok(_digits(m.group(0))):
            add(m, "in_aadhaar", 0.9)
    for m in _PAN_FIND.finditer(text):
        if pan_ok(m.group(0)):
            add(m, "in_pan", 0.7)
    for m in _TFN.finditer(text):
        if tfn_ok(_digits(m.group(0))):
            add(m, "au_tfn", 0.88)
    for m in _SIN.finditer(text):
        digits = _digits(m.group(0))
        if sin_ok(digits):
            add(m, "ca_sin", 0.8)
    for m in _PHN.finditer(text):
        digits = _digits(m.group(0))
        if bc_phn_ok(digits):
            add(m, "ca_bc_phn", 0.85)
    for m in _IHI.finditer(text):
        if ihi_ok(_digits(m.group(0))):
            add(m, "au_ihi", 0.95)
    for m in _REGION_LABELLED.finditer(text):
        start, end = m.span(1)
        token = m.group(1)
        if (len(_digits(token)) >= 6 or len(re.sub(r"[^A-Za-z0-9]", "", token)) >= 8) and not _UNIT_FOLLOWS.match(text, end):
            out.append((start, end, KIND, 0.88, "region-labelled"))
    return out
