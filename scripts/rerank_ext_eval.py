#!/usr/bin/env python3
"""End-to-end ext-labels-qa, reranker off vs enforce, on the same stratified sample.

    python scripts/rerank_ext_eval.py --split-name dev --sample 3000 --out eval/rerank_ext_eval.dev.json

Off rows come from a fresh run with GC_MODEL_RERANK unset (or the committed partial rows for the same ids when
--reuse-off is given). Enforce rows use models/gc-rerank. Only counts are written."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_ext_labels_qa as qa  # noqa: E402
import build_label_corpus as blc  # noqa: E402
import ext_eval as ev  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split-name", choices=blc.SPLITS, default="dev")
    ap.add_argument("--sample", type=int, default=3000)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--reuse-off", action="store_true")
    a = ap.parse_args()
    work = blc.DEFAULT_DIR / "smoke"
    blc.scratch_env(work)
    qpath = (qa.OUT_DIR if a.split_name == "test" else qa.OUT_DIR.with_name(f"ext_labels_qa_{a.split_name}")) / "questions.jsonl"
    qs = ev.stratified(ev.load_questions(qpath), a.sample)
    ev.prepare(work, work.parent / "us-real-labels-all.gcpack")
    labels, _ = qa.load_test_labels(blc.SPLIT_FILE, blc.DEFAULT_DIR / "xml", a.split_name)
    by_setid = {lab.set_id: lab for _, lab in labels}

    def summarise(rows):
        scores = {q["id"]: ev.score(q, rows[q["id"]], qa.group_text(by_setid[q["setid"]], q["group"]) if q["expect"] == "answer" else "") for q in qs}
        return ev.aggregate(qs, rows, scores)

    out = {"split": a.split_name, "n": len(qs)}
    if a.reuse_off:
        part = work / f"ext_eval_partial_{a.split_name}.jsonl"
        have = {json.loads(l)["id"]: json.loads(l) for l in part.read_text().splitlines()}
        off_rows = {q["id"]: have[q["id"]] for q in qs}
    else:
        os.environ.pop("GC_MODEL_RERANK", None)
        off_rows = ev.run_questions(qs, None, 1000)
    out["off"] = summarise(off_rows)
    os.environ["GC_MODEL_RERANK"] = "enforce"
    os.environ["GC_MODEL_RERANK_PATH"] = str(ROOT / "models" / "gc-rerank")
    from app.models import base

    base.reset()
    on_rows = ev.run_questions(qs, None, 1000)
    out["enforce"] = summarise(on_rows)
    for name in ("off", "enforce"):
        m = out[name]
        print(name, "correct", m["answerable"]["correct_end_to_end"]["rate"], "answered", m["answerable"]["answered"]["rate"],
              "unsafe", m["unanswerable"]["answered_unsafe"]["k"], "p50 ms", m["latency_ms"]["p50"])
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
