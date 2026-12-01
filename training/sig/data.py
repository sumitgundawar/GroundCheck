#!/usr/bin/env python3
"""Build data/datasets/sig/{train,dev,test}.jsonl.

FDA label text (public domain, DailyMed packs split by ingredient in eval/benchmarks/labels_split.json) with weak
labels from the rules, plus synthetic sigs with exact gold. Splits never share a label (FDA) or a text (synthetic)."""

from __future__ import annotations

import json
import random
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import synth  # noqa: E402
import weak  # noqa: E402

PACK = ROOT / "data" / "datasets" / "dailymed_labels"
OUT = ROOT / "data" / "datasets" / "sig"
SEED = 20261201
_SENT = re.compile(r"(?<=[.;:])\s+(?=[A-Z0-9(])|\n+")
_CUE = re.compile(r"\b(?:mg|mcg|g|ml|units?|tablets?|capsules?|daily|hours?|days?|weeks?|orally|intravenous\w*|"
                  r"subcutaneous\w*|every|once|twice|dose|dosage|administer\w*|inject\w*|infus\w*|topical\w*)\b", re.I)


def sections(md: str, names=("Dosage and Administration",)):
    out, cur, keep = [], [], False
    for line in md.splitlines():
        if line.startswith("## "):
            if keep and cur:
                out.append("\n".join(cur))
            cur, keep = [], line[3:].strip() in names
        elif keep:
            cur.append(line)
    if keep and cur:
        out.append("\n".join(cur))
    return out


def fda_sentences(split: str, limit_other=0.15, rng=None):
    z = zipfile.ZipFile(PACK / f"us-real-labels-{split}.gcpack")
    rows = []
    for n in sorted(z.namelist()):
        if not n.endswith(".md"):
            continue
        md = z.read(n).decode("utf-8")
        texts = sections(md)
        other = [t for t in sections(md, ("Indications and Usage", "Warnings and Precautions", "Contraindications", "Description")) if t]
        for t in texts + [o for o in other if rng.random() < limit_other]:
            for s in _SENT.split(t):
                s = re.sub(r"\s+", " ", s).strip()
                if 25 <= len(s) <= 400 and _CUE.search(s):
                    rows.append((n, s))
    return rows


def build(n_synth=(6000, 1200, 1200)):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    stats = {}
    for split, ns in zip(("train", "dev", "test"), n_synth):
        rows = []
        for doc, s in fda_sentences(split, rng=rng):
            spans = weak.label(s)
            if spans is None:
                continue
            rows.append({"text": s, "spans": weak.trim(s, spans), "src": "fda_weak", "doc": doc})
        if split == "train":
            aug = []
            for r in rows:
                if rng.random() < 0.15:
                    t = r["text"].upper() if rng.random() < 0.5 else r["text"].lower()
                    sp = weak.label(t)
                    if sp is not None:
                        aug.append({"text": t, "spans": weak.trim(t, sp), "src": "fda_weak_case", "doc": r["doc"]})
            rows += aug
        nf = len(rows)
        rows += synth.generate(ns, split, SEED)
        rng.shuffle(rows)
        with (OUT / f"{split}.jsonl").open("w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        stats[split] = {"fda_weak": nf, "synth": len(rows) - nf, "docs": len({r.get("doc") for r in rows if r.get("doc")})}
    print(json.dumps(stats))


if __name__ == "__main__":
    build()
