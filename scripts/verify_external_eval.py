#!/usr/bin/env python3
"""Measure /verify's claim check on external sets (premise = the set's evidence, claim = the set's claim).

    python scripts/verify_external_eval.py [--model off|shadow|enforce|both] [--limit N]

Sets: MedHallu pqa_labeled (tier A), PubHealth test (A), SciFact validation and HealthVer test (B: local only).
A claim the dataset marks true must pass; a false or hallucinated one must not. "flagged" is review or fail.
Tier A results go to eval/verify_external_summary.json (committed); tier B results only to
data/datasets/results/verify_external_b.json. None of these sets is used for training or for choosing thresholds.
With --model both the rules alone (the "before") and the rules with gc-nli enforcing (the "after") are reported."""

from __future__ import annotations

import argparse
import ast
import json
import os
import sys
import tarfile
import tempfile
import time
from pathlib import Path

os.environ.update({"GROQ_API_KEY": "", "FORCE_EXTRACTIVE": "true", "AUDIT_PERSIST": "false", "REVIEW_QUEUE": "false"})
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "nli"))

import data as D  # noqa: E402
import metrics as M  # noqa: E402

SUMMARY_A = ROOT / "eval" / "verify_external_summary.json"
SUMMARY_B = ROOT / "data" / "datasets" / "results" / "verify_external_b.json"
EXT = ROOT / "data" / "external"


def scifact_rows(split: str = "validation") -> list[dict]:
    import pyarrow.parquet as pq

    corpus = {}
    for p in (EXT / "scifact" / "corpus" / "train").glob("*.parquet"):
        for r in pq.read_table(p).to_pylist():
            a = r["abstract"]
            try:
                corpus[str(r["doc_id"])] = a if isinstance(a, list) else ast.literal_eval(a)
            except (ValueError, SyntaxError):
                pass
    out = []
    for r in pq.read_table(EXT / "scifact" / "claims" / split / "0000.parquet").to_pylist():
        lab = {"SUPPORT": 0, "CONTRADICT": 2}.get(r["evidence_label"])
        doc = corpus.get(str(r["evidence_doc_id"]))
        if lab is None or not doc:
            continue
        sents = [doc[i] for i in r["evidence_sentences"] if i < len(doc)]
        if sents:
            out.append({"premise": " ".join(sents), "claim": r["claim"].strip(), "label": lab})
    return out


def healthver_rows() -> list[dict]:
    tmp = Path(tempfile.mkdtemp(prefix="hv_"))
    with tarfile.open(EXT / "healthver" / "data.tar.gz") as tar:
        tar.extractall(tmp, filter="data")
    base = tmp / "data" / "healthver"
    corpus = {}
    for line in (base / "corpus.jsonl").open(encoding="utf-8"):
        d = json.loads(line)
        corpus[str(d["doc_id"])] = d["abstract"]
    out = []
    for line in (base / "claims_test.jsonl").open(encoding="utf-8"):
        c = json.loads(line)
        for doc, evs in (c.get("evidence") or {}).items():
            for e in evs:
                lab = {"SUPPORT": 0, "CONTRADICT": 2}.get(e["label"])
                abstract = corpus.get(str(doc))
                if lab is None or not abstract:
                    continue
                sents = [abstract[i] for i in e["sentences"] if i < len(abstract)]
                if sents:
                    out.append({"premise": " ".join(sents), "claim": c["claim"].strip(), "label": lab})
    return out


def _perturb_sample(n: int) -> list[dict]:
    import random

    rows = [r for r in D.perturb("test") if r["label"] in (0, 2)]
    random.Random(11).shuffle(rows)
    return rows[:n]


def load_sets(limit: int | None) -> dict[str, dict]:
    sets = {
        "medhallu_pqa_labeled": ("A", D.medhallu_test()),
        "pubhealth_test": ("A", D.pubhealth("test")),
        "verify_perturb_test_sample4000": ("A", _perturb_sample(4000)),
    }
    if (EXT / "scifact").exists():
        sets["scifact_validation"] = ("B", scifact_rows())
    if (EXT / "healthver" / "data.tar.gz").exists():
        sets["healthver_test"] = ("B", healthver_rows())
    return {k: {"tier": t, "rows": rows[:limit] if limit else rows} for k, (t, rows) in sets.items()}


def run_rules(rows: list[dict], model_mode: str) -> list[str]:
    from app import verify

    os.environ["GC_MODEL_NLI"] = model_mode
    out = []
    for r in rows:
        a = verify.assess(r["claim"], [{"id": "ext:1", "title": "", "text": r["premise"], "topic": ""}], None)
        out.append("no_claim" if a is None else a.status)
    return out


def summarise(rows: list[dict], statuses: list[str]) -> dict:
    good = [s for r, s in zip(rows, statuses) if r["label"] == 0]
    bad = [s for r, s in zip(rows, statuses) if r["label"] == 2]

    def rate(k, n):
        return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": M.wilson(k, n)}

    flagged = lambda ss: sum(s in ("review", "unsupported") for s in ss)
    failed = lambda ss: sum(s == "unsupported" for s in ss)
    passed = lambda ss: sum(s in ("supported", "no_claim") for s in ss)
    tp, fp, fn = flagged(bad), flagged(good), len(bad) - flagged(bad)
    pr = tp / (tp + fp) if tp + fp else 0.0
    rc = tp / (tp + fn) if tp + fn else 0.0
    return {"true_claims": len(good), "false_claims": len(bad),
            "false_claim_flagged": rate(flagged(bad), len(bad)), "false_claim_failed": rate(failed(bad), len(bad)),
            "false_claim_passed": rate(passed(bad), len(bad)),
            "true_claim_flagged": rate(flagged(good), len(good)), "true_claim_failed": rate(failed(good), len(good)),
            "flag_precision": round(pr, 4), "flag_recall": round(rc, 4),
            "flag_f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0}


def nli_standalone(rows: list[dict]) -> dict | None:
    from app.models import nli

    probs = nli.probabilities_batch([(r["premise"], r["claim"]) for r in rows]) if rows else None
    if probs is None:
        return None
    y = [r["label"] for r in rows]
    pc = [p[2] for p in probs]
    pne = [1 - p[0] for p in probs]
    _, model = __import__("app.models.base", fromlist=["x"]).active("nli")
    tau = nli.thresholds(model.manifest)
    flagged = [p >= tau["contradict"] for p in pc]
    pos = [i for i, l in enumerate(y) if l == 2]
    neg = [i for i, l in enumerate(y) if l == 0]
    rec = sum(flagged[i] for i in pos) / max(1, len(pos))
    ff = sum(flagged[i] for i in neg) / max(1, len(neg))
    pr_den = sum(flagged[i] for i in pos + neg)
    prec = sum(flagged[i] for i in pos) / pr_den if pr_den else 0.0
    keep = [i for i, l in enumerate(y) if l in (0, 2)]
    return {"tau_contradict": tau["contradict"], "contradiction_recall": round(rec, 4), "false_flag_rate": round(ff, 4),
            "precision": round(prec, 4), "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0,
            "ece_contradicted": M.contradiction_report([probs[i] for i in keep], [y[i] for i in keep])["ece_contradicted"],
            "brier_contradicted": M.contradiction_report([probs[i] for i in keep], [y[i] for i in keep])["brier_contradicted"],
            "mean_p_entailed_on_true": round(sum(probs[i][0] for i in neg) / max(1, len(neg)), 4)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["off", "shadow", "enforce", "both"], default="off")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-write", action="store_true")
    args = ap.parse_args(argv)
    sets = load_sets(args.limit)
    modes = ["off", "enforce"] if args.model == "both" else [args.model]
    result = {"tier_A": {}, "tier_B": {}}
    started = time.time()
    for name, s in sets.items():
        rows = s["rows"]
        entry = {"n": len(rows), "tier": s["tier"], "label_note": "premise is the set's evidence; false = refuted or hallucinated"}
        for m in modes:
            entry[f"rules_{m}" if m == "off" else f"with_nli_{m}"] = summarise(rows, run_rules(rows, m))
        if args.model in ("both", "enforce", "shadow"):
            os.environ["GC_MODEL_NLI"] = "enforce"
            entry["nli_standalone"] = nli_standalone(rows)
        result["tier_A" if s["tier"] == "A" else "tier_B"][name] = entry
        print(name, json.dumps({k: v for k, v in entry.items() if k != "label_note"})[:900], flush=True)
    os.environ["GC_MODEL_NLI"] = "off"
    meta = {"generated_by": "scripts/verify_external_eval.py", "seconds": round(time.time() - started),
            "model_mode": args.model, "limit_per_set": args.limit}
    if not args.no_write:
        SUMMARY_A.write_text(json.dumps({**meta, "sets": result["tier_A"]}, indent=1) + "\n")
        if result["tier_B"]:
            SUMMARY_B.parent.mkdir(parents=True, exist_ok=True)
            SUMMARY_B.write_text(json.dumps({**meta, "sets": result["tier_B"]}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
