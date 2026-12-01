"""Synthetic sig sentences with exact gold spans. Split by skeleton and by surface form hash."""

from __future__ import annotations

import hashlib
import random

NUMS = ["1", "2", "3", "5", "10", "12.5", "20", "25", "40", "50", "75", "100", "200", "250", "500", "0.5", "0.25", "1.5",
        "one", "two", "three", "five", "half a", "2.5", "15", "80", "150", "300", "400", "600", "800", "1000"]
UNITS = ["mg", "mg", "mg", "mcg", "g", "mL", "units", "IU", "mg/kg", "mcg/kg", "milligrams", "micrograms", "ml", "units"]
FORMS = ["tablet", "tablets", "capsule", "capsules", "puff", "puffs", "drop", "drops", "tsp", "teaspoon", "patch", "spray",
         "tabs", "tab", "caps", "sachet", "vial"]
FREQ = ["once daily", "twice daily", "three times daily", "four times daily", "once a day", "twice a day", "three times a day",
        "every 6 hours", "every 8 hours", "every 12 hours", "every 4 to 6 hours", "every 24 hours", "q8h", "q6h", "q12h",
        "q.i.d.", "BID", "TID", "QID", "bid", "tid", "qd", "qhs", "daily", "every morning", "every evening", "at bedtime",
        "once weekly", "twice weekly", "every other day", "as needed", "PRN", "3x/day", "2x daily", "4 times a day",
        "once every 2 weeks", "hourly", "every week", "twice-daily", "once-daily", "each morning", "nightly", "qAM", "q4h prn",
        "every 3 days", "once monthly", "two times a day", "three times per day", "every night", "OD", "bds", "tds"]
ROUTE = ["by mouth", "orally", "PO", "po", "IV", "intravenously", "subcutaneously", "SC", "SQ", "subcut", "IM", "intramuscularly",
         "topically", "by inhalation", "rectally", "sublingually", "into each eye", "intranasally", "intrathecally", "buccally",
         "transdermally", "per rectum", "PR", "via feeding tube", "by nasogastric tube", "by intravenous infusion",
         "as an intramuscular injection", "as a subcutaneous injection", "by slow IV push", "SL", "orally with water",
         "intravitreally", "by intravitreal injection", "epidurally", "to the affected area", "into the affected eye"]
DUR = ["for 7 days", "for 10 days", "for 14 days", "for 2 weeks", "for 3 weeks", "for 6 weeks", "for 6 months", "for 1 year",
       "for 5 to 7 days", "for up to 3 months", "for one week", "for ten days", "x 5 days", "x7d", "for 3 days", "for 28 days",
       "for 12 weeks", "for a fortnight", "over 4 weeks", "for 4 cycles", "for 48 hours", "for 2 consecutive days", "for 1 month"]
MAXP = ["not to exceed {q} per day", "maximum {q} daily", "max {q}/day", "up to {q} daily", "do not exceed {q} in 24 hours",
        "no more than {q} per day", "maximum daily dose of {q}", "at most {q} a day", "total daily dose {q}",
        "not more than {q} in 24 hours", "limit of {q} per day"]
DRUGS = ["Zavorin", "Metoprolix", "Lomandel", "Brevaxol", "Trelocin", "Ibuprofen", "metformin", "amoxicillin", "warfarin",
         "lisinopril", "insulin glargine", "prednisone", "Arvelta", "Quinotab", "the drug", "this medicine", "it"]
FLUFF = ["Monitor renal function before starting.", "Take with food.", "Swallow whole.", "Do not crush.", "Shake well before use.",
         "Titrate based on response.", "Reassess after the first month.", "See Table 2.", "Review the patient's allergies."]
DISTRACT = ["Patients aged 6 to 12 years old may be treated.", "For patients weighing 40 kg or more, use the adult regimen.",
            "In patients with an eGFR of 30, reduce exposure.", "Studies enrolled 250 patients over 12 weeks.",
            "Section 2.3 describes preparation.", "The 2020 guideline recommends review.", "Call 1 800 555 0100 for help.",
            "Store at 20 to 25 C.", "Lot 4521, expires in 2 years.", "Visit 3 occurs in week 4."]

SKEL = [
    "Take {D} {R} {F} {U}.", "{D} {R} {F} {U}", "Inject {D} {R} {F}.", "Adults: {D} {R} {F}, {M}.", "The recommended dose is {D} {R} {F} {U}.",
    "Rx: {X} {D} {F} {R} {U}", "Administer {D} {R} {F} {U}; {M}.", "Patients should take {D} {F}.", "Give {D} {R}, {F}, {U}.",
    "{X} {D} {F} {R}.", "Start with {D} {F} and increase after a week; {M}.", "Apply {D} {F}.", "Instill {D} {R} {F}.",
    "Use {D} {F} {U}, {M}.", "Pediatric patients: {D} {R} {F} {U}.", "Sig: {D} {R} {F} {U}", "Take {D} {F} {R}",
    "The usual regimen is {D} {F}.", "{D} {R}.", "{F} {U}.", "Dose: {D}. Frequency: {F}. Route: {R}. Duration: {U}.",
    "{M}.", "Take {D} {R} {F}. Do not take more than directed.", "Give {D} {F} {U} and then reassess.", "Continue {D} {F} {U}.",
    "May repeat {D} {F}, {M}.", "Use {R} only.", "Dosing: {D} {R}.", "Is {D} {F} okay for {X}?", "Can I take {D} {R} {F} {U}?", "My doctor said {D} {F} {U}. Is that right for {X}?", "Is it safe to give {X} {D} {R} {F}?", "{X}: is {D} {F} {R} correct, {M}?", "Would {D} {F} {U} be too much?", "What if I take {D} {F} instead of {D}?", "I take {X} {D} {R} {F} {U}, is this the right regimen?", "Infuse {D} {R} {F}.", "Dispense. Take {D} {F}, {U}, {R}.",
]


def _bucket(*parts) -> int:
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16) % 100


def _dose(rng):
    n = rng.choice(NUMS)
    u = rng.choice(UNITS) if rng.random() < 0.65 else rng.choice(FORMS)
    if rng.random() < 0.1:
        n2 = rng.choice(NUMS[:20])
        return [(n, "DOSE"), (rng.choice([" to ", "-", " - ", " or "]), None), (n2, "DOSE"), (" ", None), (u, "UNIT")]
    return [(n, "DOSE"), (" " if rng.random() < 0.97 else "", None), (u, "UNIT")]


def make(rng: random.Random, skel: str) -> tuple[str, list[tuple[int, int, str]]]:
    parts: list[tuple[str, str | None]] = []
    chunks = skel.replace("{", "\x00{").split("\x00")
    for c in chunks:
        if c.startswith("{") and c[2:3] == "}":
            key, rest = c[1], c[3:]
            if key == "D":
                parts += _dose(rng)
            elif key == "F":
                parts.append((rng.choice(FREQ), "FREQ"))
            elif key == "R":
                parts.append((rng.choice(ROUTE), "ROUTE"))
            elif key == "U":
                parts.append((rng.choice(DUR), "DUR"))
            elif key == "X":
                parts.append((rng.choice(DRUGS), None))
            elif key == "M":
                m = rng.choice(MAXP)
                q = _dose(rng)
                pre, post = m.split("{q}")
                q = [(n, "MAX" if f else None) for n, f in q]
                parts += [(pre, "MAX")] + q + [(post, "MAX")] if True else []
            if rest:
                parts.append((rest, None))
        else:
            parts.append((c, None))
    text, spans, pos = "", [], 0
    for s_, f in parts:
        if f and s_.strip():
            lead = len(s_) - len(s_.lstrip())
            spans.append((pos + lead, pos + len(s_.rstrip()), f))
        text += s_
        pos += len(s_)
    spans = _merge(spans, text)
    if rng.random() < 0.15:
        text = text.upper()
    elif rng.random() < 0.1:
        text = text.lower()
    return text, spans


def _merge(spans, text):
    """Adjacent MAX parts become one span; DOSE+UNIT inside MAX stay MAX."""
    out = []
    for a, b, f in sorted(spans):
        if out and out[-1][2] == f == "MAX" and text[out[-1][1]:a].strip() == "":
            out[-1] = (out[-1][0], b, f)
        else:
            out.append((a, b, f))
    return out


def generate(n: int, split: str, seed: int):
    rng = random.Random(f"{seed}-{split}")
    res, tries = [], 0
    lo, hi = {"train": (0, 70), "dev": (70, 85), "test": (85, 100)}[split]
    while len(res) < n and tries < n * 40:
        tries += 1
        if rng.random() < 0.08:
            text, spans = rng.choice(FLUFF + DISTRACT), []
        else:
            text, spans = make(rng, rng.choice(SKEL))
            r = rng.random()
            if r < 0.12:
                pre = rng.choice(FLUFF) + " "
                text, spans = pre + text, [(a + len(pre), b + len(pre), f) for a, b, f in spans]
            elif r < 0.24:
                text = text + " " + rng.choice(DISTRACT)
        if _bucket("synth", text.lower()) in range(lo, hi):
            res.append({"text": text, "spans": spans, "src": "synth"})
    return res
