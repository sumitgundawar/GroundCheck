"""Weak labels for dose/regimen fields from the rule patterns in app/proposal.py.

Fields: DOSE (number), UNIT, FREQ, ROUTE, DUR, MAX. Returns char spans on the original text."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app import proposal as P  # noqa: E402

FIELDS = ("DOSE", "UNIT", "FREQ", "ROUTE", "DUR", "MAX")
_FORMUNIT = re.compile(r"\b(tablets?|capsules?|pills?|puffs?|drops?|teaspoons?|tsp|tbsp|tablespoons?|patch(?:es)?|"
                       r"vials?|sprays?|sachets?|ampoules?)\b", re.I)
_FORMQ = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(?:to\s*\d+(?:\.\d+)?\s*)?((?:tablets?|capsules?|pills?|puffs?|drops?|teaspoons?|tsp|tbsp|tablespoons?|"
                    r"patch(?:es)?|vials?|sprays?|sachets?|ampoules?|mg/kg(?:/day)?|mcg/kg(?:/min)?|g/kg|ml/kg|mg/m2|mg/m²))\b", re.I)
_PERDAY = re.compile(r"(?:/|per\s+|a\s+|each\s+|every\s+)\s*(?:day|d)\b|\bdaily\b", re.I)


def _blank(t, a, b, ch=" "):
    return t[:a] + ch * (b - a) + t[b:]


def label(text: str) -> list[tuple[int, int, str]] | None:
    """Spans (start, end, field) from the rules, or None if the text cannot be aligned."""
    t = text.lower()
    if len(t) != len(text) or not text.isascii():
        return None
    out: list[tuple[int, int, str]] = []
    for pat in (P._AGE, P._WEIGHT):
        for m in list(pat.finditer(t)):
            t = _blank(t, m.start(), m.end())

    def quant(m, field_num):
        out.append((m.start(1), m.end(1), field_num))
        if m.group(2):
            out.append((m.start(2), m.end(2), field_num))
        out.append((m.start(3), m.end(3), "UNIT" if field_num == "DOSE" else "MAX"))
        if field_num == "MAX":
            out[-1] = (m.start(3), m.end(3), "MAX")

    seen = set()
    for mw in list(P._MAXWORD.finditer(t)):
        tail = P._QU.search(t, mw.end(), min(len(t), mw.end() + 45))
        if tail is not None and P._GAP.fullmatch(t[mw.end():tail.start()]) and (tail.start(), tail.end()) not in seen:
            seen.add((tail.start(), tail.end()))
            out.append((mw.start(), tail.end(), "MAX"))
            t = _blank(t, mw.start(), tail.end())
    for qu in list(P._QU.finditer(t)):
        tw = P._MAXTAIL.match(t, qu.end())
        if tw is not None and (qu.start(), qu.end()) not in seen:
            seen.add((qu.start(), qu.end()))
            out.append((qu.start(), tw.end(), "MAX"))
            t = _blank(t, qu.start(), tw.end())
    for qu in list(P._QU.finditer(t)):
        suffix = (qu.group(4) or "")
        if suffix and not _PERDAY.search(suffix) and "dose" not in suffix:
            t = _blank(t, qu.start(), qu.end())
            continue
        quant(qu, "DOSE")
        if suffix and _PERDAY.search(suffix):
            out.append((qu.start(4) + (len(suffix) - len(suffix.lstrip())), qu.end(4), "FREQ"))
        t = _blank(t, qu.start(), qu.end())
    for m in list(_FORMQ.finditer(t)):
        out.append((m.start(1), m.end(1), "DOSE"))
        out.append((m.start(2), m.end(2), "UNIT"))
        t = _blank(t, m.start(), m.end())
    for pat, _ in P._FREQ:
        for m in list(pat.finditer(t)):
            out.append((m.start(), m.end(), "FREQ"))
            t = _blank(t, m.start(), m.end())
    for m in list(P._DURATION.finditer(t)):
        out.append((m.start(), m.end(), "DUR"))
        t = _blank(t, m.start(), m.end())
    for pat, _ in P._ROUTES:
        for m in list(pat.finditer(t)):
            out.append((m.start(), m.end(), "ROUTE"))
            t = _blank(t, m.start(), m.end(), "~")
    return sorted(set(out))


def trim(text: str, spans):
    res = []
    for a, b, f in spans:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            res.append((a, b, f))
    return res
