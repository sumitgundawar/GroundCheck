"""Generators for identifiers with valid check digits. The values are invented."""

from __future__ import annotations

import random
from datetime import date, timedelta

from app import deid_regions as R


def _digits(rng: random.Random, n: int) -> str:
    return "".join(rng.choice("0123456789") for _ in range(n))


def nhs(rng: random.Random) -> str:
    while True:
        base = str(rng.randint(1, 9)) + _digits(rng, 8)
        check = 11 - sum(int(d) * w for d, w in zip(base, range(10, 1, -1))) % 11
        check = 0 if check == 11 else check
        if check != 10 and len(set(base + str(check))) > 1:
            return base + str(check)


def hc(rng: random.Random) -> str:
    while True:
        base = str(rng.randint(32, 39)) + _digits(rng, 7)
        check = 11 - sum(int(d) * w for d, w in zip(base, range(10, 1, -1))) % 11
        check = 0 if check == 11 else check
        if check != 10:
            return base + str(check)


def _dob(rng: random.Random) -> str:
    d = date(1930, 1, 1) + timedelta(days=rng.randint(0, 27000))
    return d.strftime("%d%m%y")


def chi_mod11(rng: random.Random) -> str:
    while True:
        base = _dob(rng) + _digits(rng, 3)
        check = 11 - sum(int(d) * w for d, w in zip(base, range(10, 1, -1))) % 11
        check = 0 if check == 11 else check
        if check != 10:
            return base + str(check)


def chi_luhn(rng: random.Random) -> str:
    while True:
        base = _dob(rng) + _digits(rng, 3)
        for c in "0123456789":
            if R.luhn_ok(base + c) and not R.nhs_mod11_ok(base + c):
                return base + c


_MBI_L = "ACDEFGHJKMNPQRTUVWXY"


def mbi(rng: random.Random) -> str:
    a, an, n = _MBI_L, _MBI_L + "0123456789", "0123456789"
    return (str(rng.randint(1, 9)) + rng.choice(a) + rng.choice(an) + rng.choice(n) + rng.choice(a)
            + rng.choice(an) + rng.choice(n) + rng.choice(a) + rng.choice(a) + rng.choice(n) + rng.choice(n))


def nir(rng: random.Random, corsica: str | None = None) -> str:
    dept = corsica or f"{rng.randint(1, 95):02d}"
    base = str(rng.choice((1, 2))) + _digits(rng, 2) + f"{rng.randint(1, 12):02d}" + dept + _digits(rng, 6)
    num = base.replace("2A", "19", 1) if False else base[:5] + {"2A": "19", "2B": "18"}.get(dept, dept) + base[7:]
    return base + f"{97 - int(num) % 97:02d}"


def dni(rng: random.Random) -> str:
    n = rng.randint(0, 99999999)
    return f"{n:08d}" + R._DNI_LETTERS[n % 23]


def nie(rng: random.Random) -> str:
    p = rng.choice("XYZ")
    n = rng.randint(0, 9999999)
    return p + f"{n:07d}" + R._DNI_LETTERS[(("XYZ".index(p)) * 10**7 + n) % 23]


def codice_fiscale(rng: random.Random, omocodia: bool = False) -> str:
    letters = "BCDFGHJKLMNPQRSTVWXYZ"
    body = ("".join(rng.choice(letters) for _ in range(6)) + f"{rng.randint(0, 99):02d}" + rng.choice("ABCDEHLMPRST")
            + f"{rng.randint(1, 31) + rng.choice((0, 40)):02d}" + rng.choice("ABCDEFGHILMZ") + f"{rng.randint(0, 999):03d}")
    if omocodia:
        chars = list(body)
        for i in (14, 13):
            chars[i] = R._CF_DIGIT_LETTERS[int(chars[i])]
        body = "".join(chars)
    total = sum(R._cf_value(c, i % 2 == 0) for i, c in enumerate(body))
    return body + chr(65 + total % 26)


def bsn(rng: random.Random) -> str:
    while True:
        d = _digits(rng, 8)
        s = sum((9 - i) * int(c) for i, c in enumerate(d))
        last = s % 11
        if last < 10 and int(d + str(last)) > 0:
            return d + str(last)


def insz(rng: random.Random, post2000: bool = False) -> str:
    yy = rng.randint(0, 25) if post2000 else rng.randint(30, 99)
    base = f"{yy:02d}{rng.randint(1, 12):02d}{rng.randint(1, 28):02d}{rng.randint(1, 998):03d}"
    n = int(("2" if post2000 else "") + base)
    return base + f"{97 - n % 97:02d}"


def steuer_id(rng: random.Random) -> str:
    while True:
        d = str(rng.randint(1, 9)) + _digits(rng, 9)
        counts = [d.count(c) for c in set(d) if d.count(c) > 1]
        if len(counts) != 1 or counts[0] not in (2, 3):
            continue
        product = 10
        for ch in d:
            s = (int(ch) + product) % 10 or 10
            product = s * 2 % 11
        check = 11 - product
        return d + str(0 if check == 10 else check)


def verhoeff_check(base: str) -> str:
    for c in "0123456789":
        if R.verhoeff_ok(base + c):
            return c
    raise AssertionError


def aadhaar(rng: random.Random) -> str:
    while True:
        base = str(rng.randint(2, 9)) + _digits(rng, 10)
        n = base + verhoeff_check(base)
        if n != n[::-1]:
            return n


def pan(rng: random.Random) -> str:
    up = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    return ("".join(rng.choice(up) for _ in range(3)) + rng.choice("ABCFGHJKLPT") + rng.choice(up)
            + f"{rng.randint(1, 9999):04d}" + rng.choice(up))


def medicare_au(rng: random.Random) -> str:
    base = str(rng.randint(2, 6)) + _digits(rng, 7)
    check = sum(int(d) * w for d, w in zip(base, (1, 3, 7, 9, 1, 3, 7, 9))) % 10
    return base + str(check) + str(rng.randint(1, 9))


def tfn(rng: random.Random) -> str:
    while True:
        base = _digits(rng, 8)
        s = sum(int(d) * w for d, w in zip(base, (1, 4, 3, 7, 5, 8, 6, 9)))
        for c in range(10):
            if (s + c * 10) % 11 == 0:
                return base + str(c)


def _luhn_digit(base: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(base)):
        n = int(ch) * (2 if i % 2 == 0 else 1)
        total += n - 9 if n > 9 else n
    return str((10 - total % 10) % 10)


def ihi(rng: random.Random) -> str:
    base = "800360" + _digits(rng, 9)
    return base + _luhn_digit(base)


def sin(rng: random.Random) -> str:
    base = str(rng.choice([1, 2, 3, 4, 5, 6, 7, 9])) + _digits(rng, 7)
    return base + _luhn_digit(base)


def bc_phn(rng: random.Random) -> str:
    while True:
        body = _digits(rng, 8)
        rem = sum((int(d) * w) % 11 for d, w in zip(body, (2, 4, 8, 5, 10, 9, 7, 3)))
        check = 11 - rem % 11
        if check <= 9:
            return "9" + body + str(check)


def ohip(rng: random.Random) -> str:
    return str(rng.randint(1, 9)) + _digits(rng, 9)


def ssn(rng: random.Random) -> str:
    while True:
        area = rng.randint(1, 899)
        if area == 666:
            continue
        return f"{area:03d}-{rng.randint(1, 99):02d}-{rng.randint(1, 9999):04d}"


GENERATORS = {
    "nhs_number": nhs, "hc_number": hc, "chi_number": chi_mod11, "mbi": mbi, "fr_nir": nir, "es_dni": dni,
    "es_nie": nie, "it_codice_fiscale": codice_fiscale, "nl_bsn": bsn, "be_insz": insz, "de_idnr": steuer_id,
    "in_aadhaar": aadhaar, "in_pan": pan, "au_medicare": medicare_au, "au_tfn": tfn,
    "au_ihi": ihi, "ca_sin": sin, "ca_bc_phn": bc_phn, "ca_ohip": ohip,
}
