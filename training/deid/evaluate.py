"""Evaluate de-identifiers on held-out and external sets. Never trains on anything.

    python -m training.deid.evaluate --systems model bilstm rules union --out eval/deid_ner_summary.json

Sets: Nemotron-PII test (tier A, in-distribution for the model), ai4privacy validation English (tier B, local only,
cross-dataset), eval/ext_pii_regions.json (held-out template families), eval/pii_cases.json (regression), and the
real FDA label text (over-redaction of clinical terms)."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

from training.deid import common as C

OUT = C.ROOT / "eval" / "deid_ner_summary.json"
SETS = {
    "nemotron_test": lambda n, s: C.read_nemotron(C.ROOT / "data/datasets/nemotron_pii/data/test-00000-of-00001.parquet", n, s),
    "ai4privacy_en_val": lambda n, s: C.read_ai4privacy(C.ROOT / "data/external/ai4privacy/data/validation/1english_openpii_8k.jsonl", n, s),
    "ext_pii_regions": lambda n, s: C.read_eval_cases(C.ROOT / "eval/ext_pii_regions.json"),
    "pii_cases": lambda n, s: C.read_eval_cases(C.ROOT / "eval/pii_cases.json"),
}
RULE_KIND = {"name": "NAME", "date": "DATE", "place": "ADDRESS", "street address": "ADDRESS", "postcode": "ADDRESS",
             "ZIP code": "ADDRESS", "web address": None, "phone number": "PHONE", "email address": "EMAIL"}


def _with_mode(mode: str, fn):
    def run(text):
        os.environ["GC_MODEL_DEID_NER"] = mode
        try:
            return fn(text)
        finally:
            os.environ.pop("GC_MODEL_DEID_NER", None)

    return run


def rule_system(use_model: bool):
    from app import deid, retrieval

    try:
        retrieval.load_index()
    except FileNotFoundError:
        pass

    def run(text):
        res = deid.deidentify(text, retrieval.is_known_term)
        return [(e.start, e.end, RULE_KIND.get(e.kind, "ID"), 1.0) for e in res.entities
                if RULE_KIND.get(e.kind, "ID")]

    return _with_mode("enforce" if use_model else "off", run)


def model_system():
    from app.models import deid_ner

    def run(text):
        mode, hits = deid_ner.spans(text)
        return hits

    return _with_mode("enforce", run)


def bilstm_system():
    from training.deid import train_bilstm_crf as B

    net, vocab = B.load()
    return lambda text: B.predict(net, vocab, text)


def run_set(fn, rows, label: str) -> dict:
    preds, times = [], []
    for r in rows:
        t = time.perf_counter()
        preds.append(fn(r["text"]))
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    res = C.score([r["spans"] for r in rows], preds)
    res["_n"] = len(rows)
    res["_p50_ms"] = round(times[len(times) // 2], 2)
    res["_p95_ms"] = round(times[int(len(times) * 0.95) - 1], 2)
    return res


def clinical_overredaction(fn, label: str, limit: int) -> dict:
    """Redactions in real FDA label text, which holds no patient identifiers, so any span is a false positive."""
    import zipfile

    texts = []
    with zipfile.ZipFile(C.ROOT / "data/datasets/dailymed_labels/us-real-labels-test.gcpack") as z:
        for n in sorted(z.namelist()):
            if n.endswith(".md"):
                texts.append(z.read(n).decode("utf-8", "replace"))
    import random

    random.Random(5).shuffle(texts)
    pieces = []
    sents = []
    for t in texts:
        ss = [x.strip() for x in re.split(r"(?<=[.;])\s+|\n+", t) if 30 < len(x.strip()) < 400]
        random.Random(len(t)).shuffle(ss)
        sents.append(ss[: max(1, limit // len(texts) + 1)])
    pieces = [x for ss in sents for x in ss][:limit]
    hit = {k: 0 for k in C.KINDS}
    examples = []
    n_hit = 0
    for s in pieces:
        out = fn(s)
        if out:
            n_hit += 1
        for a, b, k, *_ in out:
            hit[k] += 1
            if len(examples) < 25:
                examples.append([k, s[a:b]])
    return {"_pieces": pieces, "sentences": len(pieces), "sentences_touched": n_hit,
            "touched_rate": round(n_hit / max(len(pieces), 1), 4), "spans_by_kind": hit, "examples": examples}


def union_added(rules, union, pieces) -> dict:
    """Redactions the model adds on real label text beyond what the rules already remove."""
    added, kinds, examples = 0, {k: 0 for k in C.KINDS}, []
    for s in pieces:
        r = [(a, b) for a, b, *_ in rules(s)]
        for a, b, k, *_ in union(s):
            if not any(a < e and x < b for x, e in r):
                added += 1
                kinds[k] += 1
                if len(examples) < 40:
                    examples.append([k, s[a:b]])
    return {"sentences": len(pieces), "added_spans": added, "by_kind": kinds, "examples": examples}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--systems", nargs="+", default=["model", "rules", "union"])
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--limit", type=int, default=3000)
    ap.add_argument("--fda", type=int, default=3000)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    systems = {}
    for name in a.systems:
        if name == "model":
            systems[name] = model_system()
        elif name == "bilstm":
            systems[name] = bilstm_system()
        elif name == "rules":
            systems[name] = rule_system(False)
        elif name == "union":
            systems[name] = rule_system(True)
    out: dict = {"limit": a.limit, "sets": {}, "fda_label_overredaction": {}}
    for sname in a.sets:
        rows = SETS[sname](a.limit, 7)
        out["sets"][sname] = {"n": len(rows), "tier": "B" if sname.startswith("ai4privacy") else "A/project"}
        for name, fn in systems.items():
            out["sets"][sname][name] = run_set(fn, rows, name)
            print(sname, name, out["sets"][sname][name]["ALL"], flush=True)
    for name, fn in systems.items():
        out["fda_label_overredaction"][name] = clinical_overredaction(fn, name, a.fda)
        print("fda", name, {k: v for k, v in out["fda_label_overredaction"][name].items() if k != "examples"}, flush=True)
    if "union" in systems and "rules" in systems:
        out["fda_union_added"] = union_added(systems["rules"], systems["union"], out["fda_label_overredaction"]["union"]["_pieces"])
    for v in out["fda_label_overredaction"].values():
        v.pop("_pieces", None)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
