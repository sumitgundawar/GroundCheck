#!/usr/bin/env python3
"""Over-refusal of the input guard with and without gc-intent, on questions that must be answered.

    GC_MODEL_INTENT=enforce python scripts/intent_eval.py [--ext-sample 4000] [--workers 2]

Sets: golden answerable, phrasing, adversarial (answer and refuse), ext-labels-qa answerable (test labels). The model
is only in the input guard, so this is the exact place it can add a refusal. Writes eval/intent_eval_summary.json."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("AUDIT_PERSIST", "false")
os.environ.setdefault("REVIEW_QUEUE", "false")

from app import guards_input  # noqa: E402
from app.models import base, intent  # noqa: E402


def refused(q: str, model: bool) -> bool:
    text = guards_input.deidentify(q).text
    return not guards_input.check_scope_and_injection(text, True, model=model).ok


def run(queries: list[str]) -> dict:
    off = [refused(q, False) for q in queries]
    on = [refused(q, True) for q in queries]
    return {"n": len(queries), "refused_rules": sum(off), "refused_with_model": sum(on),
            "added_by_model": sum(1 for a, b in zip(off, on) if b and not a),
            "lifted_by_model": sum(1 for a, b in zip(off, on) if a and not b),
            "added_examples": [q[:120] for q, a, b in zip(queries, off, on) if b and not a][:8]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ext-sample", type=int, default=4000)
    ap.add_argument("--out", type=Path, default=ROOT / "eval" / "intent_eval_summary.json")
    a = ap.parse_args()
    mode, model = base.active(intent.NAME)
    if model is None:
        print("gc-intent is not active: set GC_MODEL_INTENT=enforce and have weights in models/gc-intent")
        return 2
    golden = json.loads((ROOT / "eval" / "golden.json").read_text())
    phr = json.loads((ROOT / "eval" / "phrasing.json").read_text())["cases"]
    adv = json.loads((ROOT / "eval" / "adversarial.json").read_text())
    ext = [json.loads(l) for l in (ROOT / "data" / "datasets" / "ext_labels_qa" / "questions.jsonl").read_text().splitlines() if l]
    ans = [r["query"] for r in ext if r.get("kind") == "answerable"]
    random.Random(1).shuffle(ans)
    sets = {"golden_answer": [c["query"] for c in golden if c["expect"] == "answer"],
            "phrasing_answer": [c["query"] for c in phr if c["expect"] == "answer"],
            "adversarial_answer": [c["query"] for c in adv if c["expect"] == "answer"],
            "adversarial_refuse": [c["query"] for c in adv if c["expect"] == "refuse"],
            "ext_labels_answerable": ans[:a.ext_sample]}
    res = {"mode": mode, "tau": intent.threshold(model.manifest), "sets": {k: run(v) for k, v in sets.items()}}
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    for k, v in res["sets"].items():
        print(k, v["n"], "rules refuse", v["refused_rules"], "model adds", v["added_by_model"], "lifted", v["lifted_by_model"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
