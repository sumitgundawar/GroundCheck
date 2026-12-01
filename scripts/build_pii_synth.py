#!/usr/bin/env python3
"""gc-pii-synth: synthetic identifiers in synthetic clinical text, with exact spans.

    python scripts/build_pii_synth.py                      # 200k train + 5k held-out test
    python scripts/build_pii_synth.py --train 2000 --test 200 --out-train /tmp/t.jsonl --out-test /tmp/e.json

Every name, number, date, phone and e-mail is invented. Identifier formats and what keeps
a value from being a real person's are in app/data/regions/pii_formats.json: reserved ranges
where an issuer documents one (NHS 999, SSN 900-999, HMRC unused prefixes, NPI lead digit,
NANPA 555-01xx, Ofcom drama numbers, RFC 2606 domains), and elsewhere random values with a
valid check digit, labelled as such. The text is built from templates written for this
script, in the style of a clinical note or a patient's question. It is not Synthea output.

Train and test use different seeds and disjoint template families, so a model cannot learn
the test sentences' frames. Train goes to data/datasets/pii_synth/ (not committed); the test
set, eval/ext_pii_regions.json, is committed. Hard negatives are eponyms, drug names, doses,
years, laboratory values, lot numbers and numbers whose check digit is wrong."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import deid, deid_regions as R, regions  # noqa: E402

TRAIN_PATH = ROOT / "data" / "datasets" / "pii_synth" / "train.jsonl"
TEST_PATH = ROOT / "eval" / "ext_pii_regions.json"
TRAIN_SEED, TEST_SEED = 20261128, 777001
SYNTHETIC_NOTICE = "synthetic identifiers in synthetic text"

FIRST = ("James Mary Robert Patricia John Jennifer Michael Linda David Elizabeth William Barbara Richard Susan Joseph Jessica "
         "Thomas Sarah Daniel Karen Matthew Nancy Anthony Lisa Mark Margaret Paul Sandra Steven Ashley Andrew Emily Kenneth "
         "Donna Joshua Michelle Kevin Carol Brian Amanda George Melissa Edward Deborah Ronald Stephanie Timothy Rebecca "
         "Aisha Mohammed Priya Rahul Anita Wei Mei Hiroshi Yuki Carlos Lucia Mateo Sofia Pierre Camille Hans Greta Marco "
         "Giulia Pieter Anouk Jan Els Sanjay Kavita Liam Chloe Noah Olivia Jack Amelia Oscar Isla Callum Fiona Ewan Morag").split()
LAST = ("Smith Johnson Williams Brown Jones Garcia Miller Davis Rodriguez Martinez Hernandez Lopez Gonzalez Wilson Anderson "
        "Thomas Taylor Moore Jackson Martin Lee Perez Thompson White Harris Sanchez Clark Ramirez Lewis Robinson Walker "
        "Young Allen King Wright Scott Torres Nguyen Hill Flores Green Adams Nelson Baker Hall Rivera Campbell Mitchell "
        "Carter Roberts Patel Khan Singh Sharma Gupta Kumar Chen Wang Tanaka Suzuki Silva Santos Fernandez Dubois Laurent "
        "Muller Schmidt Fischer Rossi Ferrari Bianchi de-Vries Jansen Peeters Janssens Macleod Murray Stewart Fraser").split()
EPONYMS = ("Parkinson Addison Hodgkin Crohn Graves Cushing Raynaud Wilson Huntington Alzheimer Hashimoto Paget Marfan "
           "Kawasaki Bell Down Turner Asperger Sjogren Gilbert Meniere Barrett Peyronie Hirschsprung Guillain").split()
DRUGS = ("metformin lisinopril atorvastatin amlodipine omeprazole sertraline levothyroxine salbutamol warfarin furosemide "
         "ibuprofen paracetamol amoxicillin prednisolone gabapentin citalopram ramipril bisoprolol losartan clopidogrel "
         "apixaban rivaroxaban digoxin allopurinol Caloradine").split()
CONDS = ("type 2 diabetes|hypertension|asthma|community acquired pneumonia|urinary tract infection|atrial fibrillation|"
         "heart failure|chronic kidney disease|migraine|hypothyroidism|osteoarthritis|depression|COPD|gout|anaemia|"
         "cellulitis|sinusitis|angina|epilepsy|hyperlipidaemia").split("|")
DOSES = ("5 mg once daily|10 mg twice daily|500 mg every 6 hours|20 mg at night|40 mg once daily|2.5 mg daily|"
         "1 g three times a day|75 mg once daily|100 mcg daily|250 mg every 8 hours|15 mg once daily for 14 days").split("|")
LABS = ("creatinine 88 umol/L|eGFR 54 mL/min|HbA1c 48 mmol/mol|potassium 4.1 mmol/L|INR 2.4|sodium 138 mmol/L|"
        "ALT 31 U/L|haemoglobin 128 g/L|glucose 7.2 mmol/L|QTc 440 ms").split("|")
LOTS = ("Lot AB1234|batch 7C21|lot 55102|batch no. K9921|lot X4410").split("|")
ICD = ("E11.9", "I10", "J45.909", "N18.3", "F32.A", "I48.91", "M10.9")
AREA_CODES = (212, 305, 312, 415, 617, 713, 206, 404, 602, 303)

# --- Check-digit helpers ------------------------------------------------------


def digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def mod11_check(nine: str) -> int | None:
    c = 11 - sum(int(d) * w for d, w in zip(nine, range(10, 1, -1))) % 11
    c = 0 if c == 11 else c
    return None if c == 10 else c


def luhn_digit(base: str) -> str:
    for c in "0123456789":
        if R.luhn_ok(base + c):
            return c
    raise AssertionError


def dob6(rng: random.Random) -> str:
    return (date(1930, 1, 1) + timedelta(days=rng.randint(0, 27000))).strftime("%d%m%y")


# --- Generators: canonical value for a format ----------------------------------

def g_ssn(rng):
    return f"{rng.randint(900, 999)}{rng.randint(1, 99):02d}{rng.randint(1, 9999):04d}"


def g_mrn(rng):
    return digits(rng, rng.randint(6, 9))


def g_npi(rng):
    while True:
        base = str(rng.randint(3, 9)) + digits(rng, 8)
        v = base + luhn_digit("80840" + base)
        if deid._npi_ok(v):
            return v


_MBI_L = "ACDEFGHJKMNPQRTUVWXY"
MBI_EXAMPLE = "1EG4TE5MK73"


def g_mbi(rng):
    if rng.random() < 0.02:
        return MBI_EXAMPLE
    n, an = "0123456789", _MBI_L + "0123456789"
    return (str(rng.randint(1, 9)) + rng.choice(_MBI_L) + rng.choice(an) + rng.choice(n) + rng.choice(_MBI_L)
            + rng.choice(an) + rng.choice(n) + rng.choice(_MBI_L) + rng.choice(_MBI_L) + rng.choice(n) + rng.choice(n))


def g_nhs(rng):
    while True:
        base = "999" + digits(rng, 6)
        c = mod11_check(base)
        if c is not None:
            return base + str(c)


def g_chi(rng):
    while True:
        base = dob6(rng) + digits(rng, 3)
        c = mod11_check(base)
        if c is not None:
            return base + str(c)


def g_hc(rng):
    while True:
        base = str(rng.randint(32, 39)) + digits(rng, 7)
        c = mod11_check(base)
        if c is not None:
            return base + str(c)


NI_PREFIXES = ("ZZ", "BG", "GB", "NK", "KN", "NT")


def g_ni(rng):
    return rng.choice(NI_PREFIXES) + digits(rng, 6) + rng.choice("ABCD")


_PC_FIRST = "ABCDEFGHIJKLMNOPRSTUWYZ"
_PC_SECOND = "ABCDEFGHKLMNOPQRSTUVWXY"
_PC_INWARD = "ABDEFGHJLNPQRSTUWXYZ"


def g_postcode(rng):
    out = rng.choice(("A9", "A99", "AA9", "AA99", "A9A", "AA9A"))
    outward = ""
    for ch in out:
        if ch == "9":
            outward += str(rng.randint(0, 9))
        elif not outward:
            outward += rng.choice(_PC_FIRST)
        elif ch == "A" and outward[-1].isdigit():
            outward += rng.choice("ABCDEFGHJKPSTUW")
        else:
            outward += rng.choice(_PC_SECOND)
    return outward + str(rng.randint(0, 9)) + rng.choice(_PC_INWARD) + rng.choice(_PC_INWARD)


def _iban_check(country: str, bban: str) -> str:
    moved = bban + country + "00"
    n = int("".join(str(int(c, 36)) for c in moved))
    return f"{98 - n % 97:02d}"


def _be_bban(rng):
    base = "000" + digits(rng, 7)
    return base + f"{(int(base) % 97) or 97:02d}"


IBAN_BBAN = {
    "GB": lambda r: "ZZZZ" + "000000" + digits(r, 8),
    "DE": lambda r: "00000000" + "00" + digits(r, 8),
    "FR": lambda r: "00000" + "00000" + "000" + digits(r, 8) + digits(r, 2),
    "ES": lambda r: "0000" + "0000" + digits(r, 2) + "00" + digits(r, 8),
    "IT": lambda r: "Z" + "00000" + "00000" + "0000" + digits(r, 8),
    "NL": lambda r: "ZZZZ" + "00" + digits(r, 8),
    "BE": _be_bban,
}
IBAN_LENGTH = {"GB": 22, "DE": 22, "FR": 27, "ES": 24, "IT": 27, "NL": 18, "BE": 16}


def g_iban(rng, country=None):
    cc = country or rng.choice(sorted(IBAN_BBAN))
    bban = IBAN_BBAN[cc](rng)
    return cc + _iban_check(cc, bban) + bban


def g_idnr(rng):
    while True:
        d = str(rng.randint(1, 9)) + digits(rng, 9)
        counts = [d.count(c) for c in set(d) if d.count(c) > 1]
        if len(counts) != 1 or counts[0] not in (2, 3):
            continue
        product = 10
        for ch in d:
            s = (int(ch) + product) % 10 or 10
            product = s * 2 % 11
        check = 11 - product
        return d + str(0 if check == 10 else check)


def g_nir(rng):
    dept = rng.choice([f"{rng.randint(1, 95):02d}"] * 8 + ["2A", "2B"])
    base = str(rng.choice((1, 2))) + digits(rng, 2) + f"{rng.randint(1, 12):02d}" + dept + digits(rng, 6)
    num = base[:5] + {"2A": "19", "2B": "18"}.get(dept, dept) + base[7:]
    return base + f"{97 - int(num) % 97:02d}"


def g_dni(rng):
    n = rng.randint(0, 99999999)
    return f"{n:08d}" + R._DNI_LETTERS[n % 23]


def g_nie(rng):
    p, n = rng.choice("XYZ"), rng.randint(0, 9999999)
    return p + f"{n:07d}" + R._DNI_LETTERS[("XYZ".index(p) * 10**7 + n) % 23]


def g_cf(rng):
    letters = "BCDFGHJKLMNPQRSTVWXYZ"
    body = ("".join(rng.choice(letters) for _ in range(6)) + f"{rng.randint(0, 99):02d}" + rng.choice("ABCDEHLMPRST")
            + f"{rng.randint(1, 31) + rng.choice((0, 40)):02d}" + rng.choice("ABCDEFGHILMZ") + f"{rng.randint(0, 999):03d}")
    if rng.random() < 0.2:
        chars = list(body)
        for i in (14, 13):
            chars[i] = R._CF_DIGIT_LETTERS[int(chars[i])]
        body = "".join(chars)
    total = sum(R._cf_value(c, i % 2 == 0) for i, c in enumerate(body))
    return body + chr(65 + total % 26)


def g_bsn(rng):
    while True:
        d = digits(rng, 8)
        last = sum((9 - i) * int(c) for i, c in enumerate(d)) % 11
        if last < 10 and int(d + str(last)) > 0:
            return d + str(last)


def g_insz(rng):
    post = rng.random() < 0.3
    yy = rng.randint(0, 25) if post else rng.randint(30, 99)
    base = f"{yy:02d}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}{rng.randint(1, 998):03d}"
    return base + f"{97 - int(('2' if post else '') + base) % 97:02d}"


def g_aadhaar(rng):
    while True:
        base = rng.choice("01") + digits(rng, 10)
        for c in "0123456789":
            n = base + c
            if R.verhoeff_ok(n) and n != n[::-1]:
                return n


def g_pan(rng):
    up = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ("".join(rng.choice(up) for _ in range(3)) + rng.choice("ABCFGHJKLPT") + rng.choice(up)
            + f"{rng.randint(1, 9999):04d}" + rng.choice(up))


def g_medicare_au(rng):
    base = str(rng.randint(2, 6)) + digits(rng, 7)
    return base + str(sum(int(d) * w for d, w in zip(base, (1, 3, 7, 9, 1, 3, 7, 9))) % 10) + str(rng.randint(1, 9))


def g_tfn(rng):
    while True:
        base = digits(rng, 8)
        s = sum(int(d) * w for d, w in zip(base, (1, 4, 3, 7, 5, 8, 6, 9)))
        for c in range(10):
            if (s + c * 10) % 11 == 0:
                return base + str(c)


def _luhn_check(base: str) -> str:
    return next(c for c in "0123456789" if R.luhn_ok(base + c))


def g_ihi(rng):
    return "800360" + (b := digits(rng, 9)) + _luhn_check("800360" + b)


def g_sin(rng):
    base = rng.choice("1234567") + digits(rng, 7)
    return base + _luhn_check(base)


def g_phn(rng):
    while True:
        base = "9" + digits(rng, 8)
        c = 11 - sum(int(d) * w % 11 for d, w in zip(base[1:], (2, 4, 8, 5, 10, 9, 7, 3))) % 11
        if c < 10:
            return base + str(c)


def g_ohip(rng):
    return str(rng.randint(1, 9)) + digits(rng, 9)


GENERATORS = {
    "ssn": g_ssn, "mrn": g_mrn, "npi": g_npi, "mbi": g_mbi, "nhs_number": g_nhs, "chi_number": g_chi, "hc_number": g_hc,
    "ni_number": g_ni, "uk_postcode": g_postcode, "iban": g_iban, "de_idnr": g_idnr, "fr_nir": g_nir, "es_dni": g_dni,
    "es_nie": g_nie, "it_codice_fiscale": g_cf, "nl_bsn": g_bsn, "be_insz": g_insz, "in_aadhaar": g_aadhaar,
    "in_pan": g_pan, "au_medicare": g_medicare_au, "au_tfn": g_tfn, "au_ihi": g_ihi, "ca_sin": g_sin, "ca_bc_phn": g_phn,
    "ca_ohip": g_ohip,
}


# --- Validity of a generated value ---------------------------------------------

def _valid_iban(v):
    return deid._iban_ok(v) and v[:2] in IBAN_LENGTH and len(v) == IBAN_LENGTH[v[:2]]


VALIDATORS = {
    "ssn": lambda v: len(v) == 9 and (v[:3] == "000" or v[0] == "9") and not deid._ssn_ok(v),
    "mrn": lambda v: v.isdigit() and 6 <= len(v) <= 9,
    "npi": deid._npi_ok,
    "mbi": R.mbi_ok,
    "nhs_number": lambda v: R.nhs_mod11_ok(v) and v.startswith("999"),
    "chi_number": lambda v: any(R.chi_ok(v)),
    "hc_number": R.hc_number_ok,
    "ni_number": lambda v: bool(deid._NI.fullmatch(v)) and v[:2] in NI_PREFIXES,
    "uk_postcode": lambda v: bool(re.fullmatch(r"[A-Z]{1,2}\d[A-Z\d]? \d[A-Z]{2}", v if " " in v else v[:-3] + " " + v[-3:])),
    "iban": _valid_iban,
    "de_idnr": R.steuer_id_ok,
    "fr_nir": R.nir_ok,
    "es_dni": lambda v: R.dni_ok(v[:8], v[8:]),
    "es_nie": lambda v: R.nie_ok(v[0], v[1:8], v[8:]),
    "it_codice_fiscale": R.codice_fiscale_ok,
    "nl_bsn": R.bsn_ok,
    "be_insz": R.insz_ok,
    "in_aadhaar": lambda v: len(v) == 12 and v[0] in "01" and R.verhoeff_ok(v) and v != v[::-1],
    "in_pan": R.pan_ok,
    "au_medicare": R.medicare_au_ok,
    "au_tfn": R.tfn_ok,
    "au_ihi": R.ihi_ok,
    "ca_sin": R.sin_ok,
    "ca_bc_phn": R.bc_phn_ok,
    "ca_ohip": lambda v: len(v) == 10 and v.isdigit(),
}


def corrupt(fmt: str, value: str, rng: random.Random) -> str | None:
    """The value with one character changed so its check no longer passes; None where the format has no check."""
    if fmt in ("ssn", "mrn", "uk_postcode", "ni_number", "in_pan", "ca_ohip"):
        return None
    for _ in range(50):
        i = rng.randrange(len(value))
        pool = "SLOIBZ" if fmt == "mbi" else "0123456789" if value[i].isdigit() else "ABCDEFGHJKLMNPQRSTUVWXYZ"
        c = rng.choice(pool)
        if c == value[i]:
            continue
        out = value[:i] + c + value[i + 1:]
        if not VALIDATORS[fmt](out):
            return out
    return None


# --- Surface forms -------------------------------------------------------------

def _group(s, sizes, sep=" "):
    out, i = [], 0
    for n in sizes:
        out.append(s[i:i + n])
        i += n
    out.append(s[i:])
    return sep.join(p for p in out if p)


def render(fmt: str, value: str, form: str) -> str:
    if form == "compact":
        return value
    if form == "lower":
        return value.lower()
    if fmt == "ssn":
        return {"dashed": f"{value[:3]}-{value[3:5]}-{value[5:]}", "spaced": f"{value[:3]} {value[3:5]} {value[5:]}"}[form]
    if fmt == "mrn":
        return "ZZ" + value
    if fmt == "mbi":
        return f"{value[:4]}-{value[4:7]}-{value[7:]}"
    if fmt in ("nhs_number", "hc_number"):
        return _group(value, (3, 3), " " if form == "spaced" else "-")
    if fmt == "chi_number":
        return f"{value[:6]} {value[6:]}"
    if fmt == "ni_number":
        return _group(value, (2, 2, 2, 2))
    if fmt == "uk_postcode":
        return value[:-3] + " " + value[-3:] if form == "spaced" else value
    if fmt == "iban":
        return _group(value, (4,) * (len(value) // 4))
    if fmt == "de_idnr":
        return _group(value, (2, 3, 3))
    if fmt == "fr_nir":
        return _group(value, (1, 2, 2, 2, 3, 3))
    if fmt in ("es_dni", "es_nie"):
        return value[:-1] + "-" + value[-1] if fmt == "es_dni" else f"{value[0]}-{value[1:8]}-{value[8]}"
    if fmt == "nl_bsn":
        return f"{value[:4]}.{value[4:6]}.{value[6:]}" if form == "dotted" else _group(value, (3, 3))
    if fmt == "be_insz":
        if form == "dotted":
            return f"{value[:2]}.{value[2:4]}.{value[4:6]}-{value[6:9]}.{value[9:]}"
        return _group(value, (2, 2, 2, 3))
    if fmt == "in_aadhaar":
        return _group(value, (4, 4), "-" if form == "dashed" else " ")
    if fmt == "au_medicare":
        return f"{value[:4]} {value[4:9]} {value[9:]}"
    if fmt == "au_tfn":
        return _group(value, (3, 3))
    if fmt == "au_ihi":
        return _group(value, (4, 4, 4))
    if fmt == "ca_sin":
        return _group(value, (3, 3), "-" if form == "dashed" else " ")
    if fmt == "ca_bc_phn":
        return _group(value, (4, 3))
    if fmt == "ca_ohip":
        return f"{value[:4]}-{value[4:7]}-{value[7:]}"
    raise KeyError((fmt, form))


# --- Contacts ------------------------------------------------------------------

def phone(rng: random.Random, region: str) -> str:
    if region == "US":
        a = rng.choice(AREA_CODES)
        n = f"555-01{rng.randint(0, 99):02d}"
        return rng.choice((f"({a}) {n}", f"{a}-{n}", f"+1 {a} {n.replace('-', ' ')}"))
    k = rng.randint(0, 2)
    if k == 0:
        n = f"900{rng.randint(0, 999):03d}"
        return rng.choice((f"07700 {n}", f"+44 7700 {n}", f"07700{n}"))
    if k == 1:
        return f"020 7946 0{rng.randint(0, 999):03d}"
    return f"01632 960{rng.randint(0, 999):03d}"


def email(rng: random.Random, first: str, last: str) -> str:
    dom = rng.choice(("example.com", "example.org", "example.net", "mail.test"))
    return rng.choice((f"{first}.{last}", f"{first[0]}{last}", f"{last}{rng.randint(1, 99)}")).lower().replace("-", "") + "@" + dom


_MONTHS = ("January February March April May June July August September October November December").split()


def date_text(rng: random.Random, region: str) -> str:
    d = date(1935, 1, 1) + timedelta(days=rng.randint(0, 33000))
    forms = {"US": ("{m:02d}/{d:02d}/{y}", "{mn} {d}, {y}"), "UK": ("{d:02d}/{m:02d}/{y}", "{d} {mn} {y}"),
             "EU": ("{d:02d}.{m:02d}.{y}", "{y}-{m:02d}-{d:02d}"), "IN": ("{d:02d}/{m:02d}/{y}", "{d} {mn} {y}"),
             "AU": ("{d:02d}/{m:02d}/{y}", "{d} {mn} {y}"), "CA": ("{y}-{m:02d}-{d:02d}", "{mn} {d}, {y}")}[region]
    return rng.choice(forms).format(d=d.day, m=d.month, y=d.year, mn=_MONTHS[d.month - 1])


# --- Templates -----------------------------------------------------------------
# Slots: {NAME} {FIRST} {LAST} {AGE} {COND} {DRUG} {DOSE} {LAB} {LOT} {ICD} {DATE} {PHONE} {EMAIL} {ID} {ID2} {EP}.
# Train and test families share no template text.

TRAIN_FAMILIES = {
    "note_progress": [
        "{NAME}, {AGE} years old, presented with {COND}. Started {DRUG} {DOSE}. {ID}. Review in two weeks.",
        "Progress note {DATE}: {NAME} reports improvement on {DRUG}. {LAB}. Identifier {ID}.",
        "Seen today: {NAME}. Background of {COND}. Continue {DRUG} {DOSE}. File ref {ID}.",
        "Plan for {NAME} ({ID}): repeat bloods, {LAB}, adjust {DRUG} if needed.",
        "{NAME} attended clinic on {DATE} with {COND}; current medicines include {DRUG}. Record: {ID}.",
    ],
    "note_discharge": [
        "Discharge summary for {NAME}, {ID}. Admitted {DATE} with {COND}. Discharged on {DRUG} {DOSE}.",
        "Patient {NAME} was discharged home; follow-up by phone on {PHONE}. {ID}.",
        "Discharge medication: {DRUG} {DOSE}. Patient: {NAME}. Registered as {ID}. Contact {EMAIL}.",
        "Transfer note {DATE}. {NAME} ({AGE}) with {COND}. {LAB}. Number {ID}.",
    ],
    "note_referral": [
        "Referral for {NAME} to cardiology: {COND}, on {DRUG}. Please quote {ID}. Call {PHONE} to book.",
        "Dear colleague, I am referring {NAME}, born {DATE}, with {COND}. {ID}. Email {EMAIL}.",
        "Re: {NAME}, {ID}. Query about {DRUG} {DOSE} in {COND}.",
        "Referral letter {DATE}: {NAME}, {AGE}, {COND}; identifiers {ID} and {ID2}.",
    ],
    "question_dose": [
        "What is the dose of {DRUG} for {NAME}, {ID}?",
        "my id is {ID} and I take {DRUG}, can I take {DOSE}?",
        "Can {NAME} take {DRUG} with {COND}? ({ID})",
        "I am {NAME}, born {DATE}. Is {DOSE} of {DRUG} right? {ID}",
        "patient {NAME} {ID} asks about {DRUG}",
    ],
    "question_contact": [
        "Please call me on {PHONE} about {DRUG}. I am {NAME}, {ID}.",
        "{NAME} here, email {EMAIL}, number {ID}. How long do I take {DRUG}?",
        "My name is {NAME} and my details are {ID}; {PHONE}. Side effects of {DRUG}?",
    ],
    "record_header": [
        "Name: {NAME} | DOB: {DATE} | {ID} | Phone: {PHONE}",
        "Patient: {NAME}; ID: {ID}; Email: {EMAIL}; Allergies: none known.",
        "Demographics - {NAME}, {DATE}, {ID}, {ID2}",
    ],
    "pharmacy": [
        "Dispensed {DRUG} {DOSE} to {NAME} on {DATE}. {LOT}. {ID}.",
        "Pharmacy query {DATE}: {NAME} ({ID}) asks whether {DRUG} interacts with {DRUG2}.",
        "{NAME}'s prescription for {DRUG} was collected; reference {ID}; phone {PHONE}.",
    ],
    "triage": [
        "Triage {DATE}: {NAME}, {AGE}, {COND}. {ID}. Next of kin {PHONE}.",
        "Nurse note: {NAME} reports pain; has {COND}; {LAB}; {ID}.",
        "ED arrival {DATE}. {NAME}. {ID}. On {DRUG}.",
    ],
}

TEST_FAMILIES = {
    "lab_report": [
        "Result for specimen: {LAB}. Subject {NAME}, record {ID}, collected {DATE}.",
        "{LAB} reported to {EMAIL} for {NAME}; ref {ID}.",
        "Pathology: {NAME} ({AGE}y). {LAB}. Identifier: {ID}. Telephone {PHONE}.",
    ],
    "clinic_letter": [
        "Thank you for seeing {NAME}. Diagnosis: {COND}. Treatment: {DRUG}. Please note {ID} and {ID2}.",
        "Clinic outcome {DATE} - {NAME} - {COND} - {DRUG} {DOSE} - {ID}",
        "I would be grateful if you could review {NAME}, who has {COND}; the reference is {ID}.",
    ],
    "chat_question": [
        "hi it's {NAME}, {ID}. is {DRUG} ok with {COND}",
        "{ID} <- that's mine, ({NAME}). when should {DRUG} be taken?",
        "asking for {NAME}: {DRUG}, {DOSE}? their number is {PHONE} and id {ID}",
        "Quick one from {NAME} ({EMAIL}): max dose of {DRUG}? {ID}",
    ],
    "consent_form": [
        "I, {NAME}, born {DATE}, consent to treatment. Identity: {ID}. Signed.",
        "Consent record - participant {NAME} - {ID} - {ID2} - {DATE}",
        "Participant details: {NAME}; {PHONE}; {EMAIL}; {ID}.",
    ],
}

NEG_TRAIN = [
    "{EP} disease was diagnosed in the family; the usual treatment is {DRUG} {DOSE}.",
    "Take {DRUG} {DOSE} for {COND}.",
    "{LOT} of {DRUG} was recalled in {YEAR}.",
    "Guideline update {YEAR}: {DRUG} first line for {COND}, {LAB}.",
    "Is {DRUG} safe in {EP} syndrome?",
    "The {EP} test was negative; {LAB}.",
    "Code {ICD} applies to {COND}. Review after {N} weeks.",
    "How often should {LAB} be checked on {DRUG}?",
    "Dose of {DRUG} for a {AGE} year old with {COND}?",
    "In {YEAR} the trial enrolled {BIG} participants on {DRUG} {DOSE}.",
    "{DRUG} and {DRUG2} interact; avoid together in {COND}.",
    "{NEARMISS_TRAIN}",
]
NEG_TEST = [
    "What does {EP} syndrome have to do with {COND}?",
    "{DRUG}, {DOSE}; {LAB}; review in {N} days.",
    "Storage: {LOT}. Discard after {N} months. Updated {YEAR}.",
    "ICD {ICD}: {COND}. Check {LAB} every {N} weeks.",
    "Named after {EP}, this condition is rare; {DRUG} is not used.",
    "Study of {BIG} adults in {YEAR} comparing {DRUG} with {DRUG2}.",
    "{NEARMISS_TEST}",
]
NEAR_MISS_TRAIN = ("Reference number {X} is not a patient identifier.", "Catalogue no. {X} in the supplier list.")
NEAR_MISS_TEST = ("Part code {X} was mistyped on the form.", "Invalid number {X} rejected by the form.")

_SLOT = re.compile(r"\{(\w+)\}")
_CUE_SEPS = (" ", ": ", " is ", " #", " - ")


def _region_of(fmt: str) -> str:
    return regions.pii_catalog()["formats"][fmt]["regions"][0]


def make_id(rng: random.Random, fmt: str, force_label: bool | None = None) -> tuple[str, str, str, dict]:
    """(text shown, value text, cue-prefixed text start offset, meta). The span covers the value only."""
    spec = regions.pii_catalog()["formats"][fmt]
    value = GENERATORS[fmt](rng)
    form = rng.choice(spec["forms"])
    shown = render(fmt, value, form)
    labelled = True if (spec["needs_label"] or force_label) else rng.random() < 0.75
    prefix = ""
    if labelled:
        prefix = rng.choice(spec["cues"]) + rng.choice(_CUE_SEPS)
    return prefix + shown, shown, prefix, {"format": fmt, "form": form, "basis": spec["basis"], "kind": spec["gold_kind"],
                                           "labelled": labelled}


class Builder:
    def __init__(self, seed: int, families: dict, negatives: list, near_miss: tuple, tag: str):
        self.rng = random.Random(seed)
        self.families = families
        self.negatives = negatives
        self.near = near_miss
        self.tag = tag
        self.formats = sorted(GENERATORS)
        self.family_names = sorted(families)
        self.count = 0

    def _fill(self, template: str, region: str, primary: str, second: str) -> tuple[str, list[dict]]:
        rng = self.rng
        first, last = rng.choice(FIRST), rng.choice(LAST)
        pieces: list[str] = []
        spans: list[dict] = []
        pos = 0
        drug = rng.choice(DRUGS)
        drug2 = rng.choice([d for d in DRUGS if d != drug])
        age = rng.randint(2, 89)
        out = ""
        last_end = 0
        for m in _SLOT.finditer(template):
            out += template[last_end:m.start()]
            slot = m.group(1)
            start = len(out)
            kind, meta, text = None, {}, ""
            if slot == "NAME":
                shown = rng.choice((f"{first} {last}", f"{first} {last}", f"{last}, {first}", f"Mr {last}" if rng.random() < .5 else f"Mrs {last}"))
                text, kind = shown, "NAME"
                if shown.startswith(("Mr ", "Mrs ")):
                    start += shown.index(" ") + 1
                    text_for_span = last
                    out += shown
                    spans.append({"start": start, "end": start + len(text_for_span), "kind": "NAME"})
                    last_end = m.end()
                    continue
            elif slot == "DATE":
                text, kind = date_text(rng, region), "DATE"
            elif slot == "PHONE":
                text, kind = phone(rng, "US" if region in ("US", "CA") else "UK"), "PHONE"
            elif slot == "EMAIL":
                text, kind = email(rng, first, last), "EMAIL"
            elif slot in ("ID", "ID2"):
                fmt = primary if slot == "ID" else second
                shown, value, prefix, meta = make_id(rng, fmt)
                out += prefix
                start = len(out)
                text, kind = value, meta["kind"]
            else:
                text = {"AGE": str(age), "COND": rng.choice(CONDS), "DRUG": drug, "DRUG2": drug2, "DOSE": rng.choice(DOSES),
                        "LAB": rng.choice(LABS), "LOT": rng.choice(LOTS), "ICD": rng.choice(ICD), "EP": rng.choice(EPONYMS),
                        "YEAR": str(rng.randint(1998, 2026)), "N": str(rng.randint(2, 12)),
                        "BIG": f"{rng.randint(120, 9800)}"}[slot]
            out += text
            if kind:
                span = {"start": start, "end": start + len(text), "kind": kind}
                span.update({k: v for k, v in meta.items() if k in ("format", "form", "basis", "labelled")})
                spans.append(span)
            last_end = m.end()
        out += template[last_end:]
        return out, spans

    def positive(self, i: int) -> dict:
        rng = self.rng
        fmt = self.formats[i % len(self.formats)]
        region = _region_of(fmt)
        second = rng.choice([f for f in self.formats if _region_of(f) == region and f != fmt] or [fmt])
        family = rng.choice(self.family_names)
        template = rng.choice(self.families[family])
        if "{ID2}" in template and second == fmt:
            second = rng.choice([f for f in self.formats if f != fmt])
        text, spans = self._fill(template, region, fmt, second)
        return {"text": text, "group": family, "region": region, "spans": spans}

    def negative(self) -> dict:
        rng = self.rng
        template = rng.choice(self.negatives)
        flagged, near_fmt = False, None
        if template.startswith("{NEARMISS"):
            fmt = rng.choice([f for f in self.formats if f not in ("ssn", "mrn", "uk_postcode", "ni_number", "in_pan", "ca_ohip")])
            bad = corrupt(fmt, GENERATORS[fmt](rng), rng)
            if bad is None:
                template = rng.choice(self.negatives[:-1])
            else:
                template = rng.choice(self.near).replace("{X}", bad)
                flagged, near_fmt = True, fmt
        text, spans = self._fill(template, "UK", self.formats[0], self.formats[1])
        assert not spans
        return {"text": text, "group": "negative", "region": "", "spans": [], "long_digit_negative": flagged and sum(c.isdigit() for c in text) >= 7,
                **({"near_miss_format": near_fmt} if near_fmt else {})}

    def cases(self, n: int, negative_share: float = 0.2) -> list[dict]:
        out = []
        n_neg = int(n * negative_share)
        order = [True] * (n - n_neg) + [False] * n_neg
        self.rng.shuffle(order)
        pos = 0
        for is_pos in order:
            case = self.positive(pos) if is_pos else self.negative()
            pos += is_pos
            self.count += 1
            case["id"] = f"{self.tag}-{self.count:07d}"
            case["synthetic"] = True
            out.append(case)
        return out


def build(n: int, seed: int, test: bool) -> list[dict]:
    families = TEST_FAMILIES if test else TRAIN_FAMILIES
    return Builder(seed, families, NEG_TEST if test else NEG_TRAIN, NEAR_MISS_TEST if test else NEAR_MISS_TRAIN,
                   "test" if test else "train").cases(n)


def skeletons(families, negatives) -> set[str]:
    return {t for ts in families.values() for t in ts} | set(negatives)


def write(train_n: int, test_n: int, train_seed: int, test_seed: int, train_path: Path, test_path: Path) -> dict:
    assert not (skeletons(TRAIN_FAMILIES, NEG_TRAIN) & skeletons(TEST_FAMILIES, NEG_TEST))
    assert train_seed != test_seed
    train_path.parent.mkdir(parents=True, exist_ok=True)
    train = build(train_n, train_seed, test=False)
    with train_path.open("w", encoding="utf-8") as fh:
        for c in train:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    test = build(test_n, test_seed, test=True)
    catalog = regions.pii_catalog()
    doc = {
        "description": (f"gc-pii-synth held-out test set: {SYNTHETIC_NOTICE}. Every name, number, date, phone and e-mail is "
                        "invented. Identifier values are generated with valid check digits; `basis` on each identifier span says "
                        "whether the value comes from a range its issuer documents as never issued (reserved_unissued), is "
                        "constructed so a component is one no issuer uses (constructed_unissued), or is a random valid value "
                        "(random_valid), for which a coincidence with a real number cannot be excluded. Templates and seed "
                        "differ from the training set. Negatives contain nothing to remove; those marked "
                        "long_digit_negative hold a number of seven or more digits that the de-identifier removes by its "
                        "generic rule, so they are left out of precision."),
        "seed": test_seed, "train_seed": train_seed, "catalog_checked": catalog["checked"],
        "template_families": sorted(TEST_FAMILIES), "train_template_families": sorted(TRAIN_FAMILIES),
        "cases": test,
    }
    test_path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return {"train": len(train), "test": len(test)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=int, default=200_000)
    ap.add_argument("--test", type=int, default=5_000)
    ap.add_argument("--train-seed", type=int, default=TRAIN_SEED)
    ap.add_argument("--test-seed", type=int, default=TEST_SEED)
    ap.add_argument("--out-train", type=Path, default=TRAIN_PATH)
    ap.add_argument("--out-test", type=Path, default=TEST_PATH)
    args = ap.parse_args()
    result = write(args.train, args.test, args.train_seed, args.test_seed, args.out_train, args.out_test)
    print(f"wrote {result['train']} train sentences to {args.out_train} and {result['test']} test cases to {args.out_test}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
