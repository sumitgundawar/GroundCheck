"""Shared pieces for the de-identification models: label sets, data loaders, span decoding, scoring.

Training data is tier A only (Nemotron-PII CC BY 4.0, gc-pii-synth generated here). ai4privacy (non-commercial)
and eval/*.json are only ever read by the evaluation code, never by a loader that feeds training."""

from __future__ import annotations

import ast
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KINDS = ["NAME", "DATE", "ADDRESS", "ID", "PHONE", "EMAIL"]
LABELS = ["O"] + [f"{p}-{k}" for k in KINDS for p in "BI"]
L2I = {l: i for i, l in enumerate(LABELS)}

NEMOTRON = {
    "first_name": "NAME", "last_name": "NAME",
    "date": "DATE", "date_of_birth": "DATE",
    "street_address": "ADDRESS", "city": "ADDRESS", "county": "ADDRESS", "state": "ADDRESS", "postcode": "ADDRESS",
    "coordinate": "ADDRESS",
    "phone_number": "PHONE", "fax_number": "PHONE", "email": "EMAIL",
    "ssn": "ID", "medical_record_number": "ID", "health_plan_beneficiary_number": "ID", "account_number": "ID",
    "customer_id": "ID", "employee_id": "ID", "bank_routing_number": "ID", "credit_debit_card": "ID",
    "certificate_license_number": "ID", "license_plate": "ID", "vehicle_identifier": "ID",
    "device_identifier": "ID", "unique_id": "ID", "tax_id": "ID", "swift_bic": "ID", "biometric_identifier": "ID",
    "user_name": "ID", "password": "ID", "pin": "ID", "cvv": "ID", "api_key": "ID", "ipv4": "ID", "ipv6": "ID",
    "mac_address": "ID",
}
SYNTH = {"NAME": "NAME", "DATE": "DATE", "ID": "ID", "SSN": "ID", "NHS NUMBER": "ID", "PHONE": "PHONE",
         "EMAIL": "EMAIL", "POSTCODE": "ADDRESS"}
AI4P = {"GIVENNAME1": "NAME", "GIVENNAME2": "NAME", "LASTNAME1": "NAME", "LASTNAME2": "NAME", "LASTNAME3": "NAME",
        "BOD": "DATE", "DATE": "DATE", "CITY": "ADDRESS", "STATE": "ADDRESS", "STREET": "ADDRESS",
        "BUILDING": "ADDRESS", "POSTCODE": "ADDRESS", "SECADDRESS": "ADDRESS", "GEOCOORD": "ADDRESS",
        "TEL": "PHONE", "EMAIL": "EMAIL", "USERNAME": "ID", "IDCARD": "ID", "SOCIALNUMBER": "ID",
        "PASSPORT": "ID", "DRIVERLICENSE": "ID", "IP": "ID", "PASS": "ID"}
CASES = {"NAME": "NAME", "DATE": "DATE", "NHS NUMBER": "ID", "SSN": "ID", "ID": "ID", "PHONE": "PHONE",
         "EMAIL": "EMAIL", "CARD": "ID", "POSTCODE": "ADDRESS", "ZIP": "ADDRESS", "ADDRESS": "ADDRESS",
         "IP ADDRESS": "ID", "NUMBER": "ID"}


def merge_adjacent(spans: list[tuple[int, int, str]], text: str) -> list[tuple[int, int, str]]:
    out: list[tuple[int, int, str]] = []
    for s, e, k in sorted(spans):
        if out and out[-1][2] == k and s - out[-1][1] <= 1 and text[out[-1][1]:s].strip() == "":
            out[-1] = (out[-1][0], e, k)
        else:
            out.append((s, e, k))
    return out


def read_nemotron(path: Path, limit: int | None = None, seed: int = 0) -> list[dict]:
    import pandas as pd

    df = pd.read_parquet(path)
    if limit and limit < len(df):
        df = df.sample(limit, random_state=seed)
    out = []
    for text, spans in zip(df.text, df.spans):
        sp = ast.literal_eval(spans) if isinstance(spans, str) else list(spans)
        mapped = [(int(s["start"]), int(s["end"]), NEMOTRON[s["label"]]) for s in sp if s["label"] in NEMOTRON]
        out.append({"text": text, "spans": merge_adjacent(mapped, text)})
    return out


def read_synth(path: Path, limit: int | None = None, seed: int = 0) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            rows.append({"text": d["text"], "spans": [(s["start"], s["end"], SYNTH[s["kind"]]) for s in d["spans"]]})
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def read_eval_cases(path: Path) -> list[dict]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    cases = doc["cases"] if isinstance(doc, dict) else doc
    out = []
    for c in cases:
        sp = [(s["start"], s["end"], CASES[s["kind"]]) for s in c["spans"] if s["kind"] in CASES]
        out.append({"text": c["text"], "spans": sp, "group": c.get("group", "")})
    return out


def read_ai4privacy(path: Path, limit: int | None = None, seed: int = 0) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            sp = [(m["start"], m["end"], AI4P[m["label"]]) for m in d["privacy_mask"] if m["label"] in AI4P]
            rows.append({"text": d["source_text"], "spans": merge_adjacent(sp, d["source_text"])})
    if limit and limit < len(rows):
        rows = random.Random(seed).sample(rows, limit)
    return rows


def char_labels(text: str, spans) -> list[str]:
    lab = ["O"] * len(text)
    for s, e, k in sorted(spans):
        for i in range(s, min(e, len(text))):
            lab[i] = ("B-" if i == s else "I-") + k
    return lab


def decode(offsets, label_ids, text: str, scores=None) -> list[tuple[int, int, str, float]]:
    """Token labels to character spans (start, end, kind, mean confidence). Special tokens have empty offsets."""
    spans, cur = [], None
    for i, (off, lid) in enumerate(zip(offsets, label_ids)):
        a, b = off
        if a == b:
            continue
        lab = LABELS[lid]
        conf = float(scores[i]) if scores is not None else 1.0
        if lab == "O":
            if cur:
                spans.append(cur)
            cur = None
            continue
        pre, kind = lab.split("-", 1)
        if cur and cur["kind"] == kind and pre == "I":
            cur["end"] = b
            cur["c"].append(conf)
        else:
            if cur:
                spans.append(cur)
            cur = {"start": a, "end": b, "kind": kind, "c": [conf]}
    if cur:
        spans.append(cur)
    out = []
    for s in spans:
        a, b = s["start"], s["end"]
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            out.append((a, b, s["kind"], sum(s["c"]) / len(s["c"])))
    return out


def overlap(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] < b[1] and b[0] < a[1]


def score(golds: list[list[tuple]], preds: list[list[tuple]]) -> dict:
    """Per kind: exact (same boundaries and kind) and overlap (same kind, any overlap) precision, recall, F1."""
    acc = defaultdict(lambda: defaultdict(int))
    for g, p in zip(golds, preds):
        g = [(x[0], x[1], x[2]) for x in g]
        p = [(x[0], x[1], x[2]) for x in p]
        gs, ps = set(g), set(p)
        for k in KINDS:
            gk = [x for x in g if x[2] == k]
            pk = [x for x in p if x[2] == k]
            a = acc[k]
            a["gold"] += len(gk)
            a["pred"] += len(pk)
            a["exact_tp"] += sum(1 for x in pk if x in gs)
            a["gold_found"] += sum(1 for x in gk if any(overlap(x[:2], y[:2]) for y in pk))
            a["pred_ok"] += sum(1 for x in pk if any(overlap(x[:2], y[:2]) for y in gk))
            a["gold_exact"] += sum(1 for x in gk if x in ps)
    out = {}
    tot = defaultdict(int)
    for k in KINDS:
        a = acc[k]
        for key, v in a.items():
            tot[key] += v
        out[k] = _prf(a)
    out["ALL"] = _prf(tot)
    return out


def _f(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def _prf(a) -> dict:
    pr = lambda n, d: round(n / d, 4) if d else None  # noqa: E731
    p_ov, r_ov = pr(a["pred_ok"], a["pred"]), pr(a["gold_found"], a["gold"])
    p_ex, r_ex = pr(a["exact_tp"], a["pred"]), pr(a["gold_exact"], a["gold"])
    return {"gold": a["gold"], "pred": a["pred"], "overlap_precision": p_ov, "overlap_recall": r_ov,
            "overlap_f1": round(_f(p_ov or 0, r_ov or 0), 4), "exact_precision": p_ex, "exact_recall": r_ex,
            "exact_f1": round(_f(p_ex or 0, r_ex or 0), 4)}
