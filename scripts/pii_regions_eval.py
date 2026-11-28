#!/usr/bin/env python3
"""Measure the de-identifier on eval/ext_pii_regions.json (gc-pii-synth held-out test set).

    python scripts/pii_regions_eval.py            # prints, and writes eval/ext_pii_regions_summary.json
    python scripts/pii_regions_eval.py --check    # exit 1 when a target is missed

Synthetic identifiers in synthetic text. For each identifier format, three recalls:
`covered` (the whole value was replaced; a partly replaced value leaks and does not count),
`found` (some of it was replaced) and `kind` (the placeholder is the expected kind).
Precision is the share of negative sentences left untouched. Negatives that hold seven or
more digits are removed by the generic long-number rule and are reported apart."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
CASES = ROOT / "eval" / "ext_pii_regions.json"
SUMMARY = ROOT / "eval" / "ext_pii_regions_summary.json"
TARGET_COVERED = 0.97


def covered(gold: tuple[int, int], removed: list[tuple[int, int, str]]) -> bool:
    s, e = gold
    pos = s
    for a, b, _ in sorted(removed):
        if b <= pos:
            continue
        if a > pos:
            return False
        pos = b
        if pos >= e:
            return True
    return pos >= e


def evaluate(path: Path = CASES) -> dict:
    import pii_eval
    from app import deid, retrieval

    try:
        retrieval.load_index()
    except FileNotFoundError:
        pass
    doc = json.loads(path.read_text(encoding="utf-8"))
    cases = doc["cases"]
    fmt = defaultdict(lambda: {"n": 0, "covered": 0, "found": 0, "kind": 0, "basis": ""})
    kinds = defaultdict(lambda: {"n": 0, "covered": 0, "found": 0, "kind": 0})
    neg = {"n": 0, "touched": 0, "long_digit_n": 0, "long_digit_touched": 0}
    misses: list[dict] = []
    false_pos: list[dict] = []
    for case in cases:
        text = case["text"]
        result = deid.deidentify(text, retrieval.is_known_term)
        cleaned = result.text
        removed = [(e.start, e.end, pii_eval.KIND.get(deid._PLACEHOLDERS.get(e.kind, ""), e.kind)) for e in result.entities]
        if not case["spans"]:
            key = "long_digit" if case.get("long_digit_negative") else "n"
            neg[key if key == "n" else "long_digit_n"] += 1
            if removed:
                neg["touched" if key == "n" else "long_digit_touched"] += 1
                if key == "n" and len(false_pos) < 25:
                    false_pos.append({"text": text, "output": cleaned})
            continue
        for g in case["spans"]:
            span = (g["start"], g["end"])
            c = covered(span, removed)
            f = any(a < span[1] and span[0] < b for a, b, _ in removed)
            k = any(a < span[1] and span[0] < b and kk == g["kind"] for a, b, kk in removed)
            for table, name in ((kinds, g["kind"]),) + (((fmt, g["format"]),) if "format" in g else ()):
                row = table[name]
                row["n"] += 1
                row["covered"] += c
                row["found"] += f
                row["kind"] += k
                if "basis" in g:
                    row["basis"] = g["basis"]
            if "format" in g and not c and len(misses) < 40:
                misses.append({"format": g["format"], "text": text, "output": cleaned})

    def rates(row):
        n = row["n"] or 1
        out = {k: (round(row[k] / n, 4) if k in ("covered", "found", "kind") else row[k]) for k in row}
        return out

    per_format = {k: rates(v) for k, v in sorted(fmt.items())}
    by_basis = defaultdict(lambda: {"n": 0, "covered": 0})
    for v in fmt.values():
        by_basis[v["basis"]]["n"] += v["n"]
        by_basis[v["basis"]]["covered"] += v["covered"]
    below = {k: v["covered"] for k, v in per_format.items() if v["covered"] < TARGET_COVERED}
    return {
        "dataset": "eval/ext_pii_regions.json", "notice": "synthetic identifiers in synthetic text",
        "seed": doc.get("seed"), "cases": len(cases), "negatives": neg,
        "negative_false_positive_rate": round(neg["touched"] / neg["n"], 4) if neg["n"] else 0.0,
        "per_format": per_format, "per_kind": {k: rates(v) for k, v in sorted(kinds.items())},
        "by_basis": {k: {"n": v["n"], "covered": round(v["covered"] / v["n"], 4)} for k, v in sorted(by_basis.items())},
        "target_covered": TARGET_COVERED, "formats_below_target": below,
        "targets_met": not below, "misses": misses, "false_positives": false_pos,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--path", type=Path, default=CASES)
    args = ap.parse_args()
    result = evaluate(args.path)
    print(f"{result['cases']} cases (seed {result['seed']}), negatives {result['negatives']}")
    print(f"{'format':20} {'n':>5} {'covered':>8} {'found':>7} {'kind':>6}  basis")
    for k, v in result["per_format"].items():
        print(f"{k:20} {v['n']:>5} {v['covered']:>8.3f} {v['found']:>7.3f} {v['kind']:>6.3f}  {v['basis']}")
    for k, v in result["per_kind"].items():
        print(f"  kind {k:12} {v['n']:>5} {v['covered']:>8.3f} {v['found']:>7.3f} {v['kind']:>6.3f}")
    print(f"negative false-positive rate {result['negative_false_positive_rate']}; below target: {result['formats_below_target']}")
    for m in result["misses"][:8]:
        print(f"  MISSED {m['format']:18} {m['text']!r} -> {m['output']!r}")
    if not args.no_write:
        SUMMARY.write_text(json.dumps({k: v for k, v in result.items() if k not in ("misses", "false_positives")},
                                      indent=1) + "\n", encoding="utf-8")
    return 1 if args.check and not result["targets_met"] else 0


if __name__ == "__main__":
    sys.exit(main())
