#!/usr/bin/env python3
"""Compare the rule extractor and gc-sig on the hand-checked sentences (eval/sig_handcheck/).

    GC_MODEL_SIG=enforce python training/sig/handcheck.py [--out eval/sig_handcheck_summary.json]"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

os.environ.setdefault("GC_MODEL_SIG", "enforce")

import weak  # noqa: E402
from app import proposal  # noqa: E402
from app.models import sig  # noqa: E402

LET = {"D": "DOSE", "U": "UNIT", "F": "FREQ", "R": "ROUTE", "T": "DUR", "M": "MAX"}
H = ROOT / "eval" / "sig_handcheck"


def locate(text, snip, n):
    idx = [m.start() for m in re.finditer(re.escape(snip), text)]
    if len(idx) < n:
        raise ValueError(f"{snip!r}#{n} not in {text!r}")
    return idx[n - 1], idx[n - 1] + len(snip)


def parse_gold(text, parts):
    out = []
    for p in parts:
        f, s = p.split(":", 1)
        n = 1
        if "#" in s:
            s, k = s.rsplit("#", 1)
            n = int(k)
        a, b = locate(text, s, n)
        out.append((a, b, LET[f]))
    return out


def load():

    rows = []
    gold = [l for l in (H / "gold_fda.txt").read_text().splitlines() if not l.startswith("#")]
    sents = json.loads((H / "fda_sentences.json").read_text())
    for i, line in enumerate(gold):
        parts = [x.strip() for x in line.split(";;")]
        assert int(parts[0]) == i
        if "SKIP" in parts:
            continue
        rows.append({"id": f"fda{i}", "kind": "fda", "text": sents[i], "spans": parse_gold(sents[i], [p for p in parts[1:] if p])})
    for j, line in enumerate(l for l in (H / "questions.txt").read_text().splitlines() if not l.startswith("#")):
        parts = [x.strip() for x in line.split(";;")]
        rows.append({"id": f"q{j}", "kind": "question", "text": parts[0], "spans": parse_gold(parts[0], [p for p in parts[1:] if p])})
    return rows


def ov(a, b):
    return a[0] < b[1] and b[0] < a[1]


def tally(rows, preds):
    res = {}
    for f in list(weak.FIELDS) + ["ALL"]:
        c = dict(tp_l=0, fp_l=0, fn_l=0, tp_s=0, fp_s=0, fn_s=0)
        for r, p in zip(rows, preds):
            g = [s[:2] for s in r["spans"] if f == "ALL" or s[2] == f]
            q = [s[:2] for s in p if f == "ALL" or s[2] == f]
            gs, qs = set(g), set(q)
            c["tp_s"] += len(gs & qs); c["fp_s"] += len(qs - gs); c["fn_s"] += len(gs - qs)
            c["tp_l"] += sum(1 for x in q if any(ov(x, y) for y in g))
            c["fp_l"] += sum(1 for x in q if not any(ov(x, y) for y in g))
            c["fn_l"] += sum(1 for y in g if not any(ov(x, y) for x in q))
        d = {}
        for k in ("l", "s"):
            tp, fp, fn = c[f"tp_{k}"], c[f"fp_{k}"], c[f"fn_{k}"]
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            d.update({f"precision_{k}": round(pr, 3), f"recall_{k}": round(rc, 3),
                      f"f1_{k}": round(2 * pr * rc / (pr + rc), 3) if pr + rc else 0.0})
        d["gold"] = c["tp_l"] + c["fn_l"]
        res[f] = d
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "eval" / "sig_handcheck_summary.json"))
    a = ap.parse_args()
    rows = load()
    rules = [weak.trim(r["text"], weak.label(r["text"]) or []) for r in rows]
    tagger = []
    for r in rows:
        t = sig.tag(r["text"])
        if t is None:
            sys.exit("tagger not available (weights missing?)")
        tagger.append(t)
    out = {"n_sentences": len(rows), "n_fda": sum(r["kind"] == "fda" for r in rows),
           "n_questions": sum(r["kind"] == "question" for r in rows), "n_gold_spans": sum(len(r["spans"]) for r in rows)}
    for kind in ("fda", "question", "all"):
        idx = [i for i, r in enumerate(rows) if kind == "all" or r["kind"] == kind]
        sub = [rows[i] for i in idx]
        out[kind] = {"rules": tally(sub, [rules[i] for i in idx]), "tagger": tally(sub, [tagger[i] for i in idx])}
    # safety view: mentions the rules did not read, and what the tagger would do about them
    missed_gold = caught = flags_bad = flags_total = 0
    for r, rs, tg in zip(rows, rules, tagger):
        for g in r["spans"]:
            if not any(ov(g[:2], s[:2]) and s[2] == g[2] for s in rs):
                missed_gold += 1
                caught += any(ov(g[:2], s[:2]) and s[2] == g[2] for s in tg)
        p = proposal.parse(r["text"])
        found = [x for x in sig.missed(r["text"], p.prepared, p.residual, tg) if x[0] not in p.ambiguities]
        flags_total += bool(found)
        goldflag = [g for g in r["spans"] if not any(ov(g[:2], s[:2]) and s[2] == g[2] for s in rs)]
        if found and not goldflag:
            flags_bad += 1
    out["safety"] = {"gold_mentions_missed_by_rules": missed_gold, "of_which_tagger_finds": caught,
                     "sentences_flagged_unverifiable": flags_total,
                     "flagged_where_rules_missed_nothing_per_gold": flags_bad}
    Path(a.out).write_text(json.dumps(out, indent=1))
    for kind in ("fda", "question", "all"):
        print(kind, "rules", {f: v["f1_l"] for f, v in out[kind]["rules"].items()})
        print(kind, "tagger", {f: v["f1_l"] for f, v in out[kind]["tagger"].items()})
    print(out["safety"])


if __name__ == "__main__":
    main()
