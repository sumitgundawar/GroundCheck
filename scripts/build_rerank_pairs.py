#!/usr/bin/env python3
"""Build gc-rerank training pairs from the TRAIN split of the real FDA labels (tier A, see dailymed_labels manifest).

    python scripts/build_rerank_pairs.py [--queries 9000]

For each train-split question (ext_labels_qa_train) the positives are the label passages that hold the expected
section's text; negatives come from the hybrid retriever's own candidates, restricted to train-split labels, plus
random train passages. Dev and test labels never appear. Output: data/datasets/rerank/train.jsonl (gitignored)."""

from __future__ import annotations

import argparse
import collections
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_label_corpus as blc  # noqa: E402

OUT = ROOT / "data" / "datasets" / "rerank"
SEED = 20261129
POOL = 30
NEG = 7


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def gold_ids(q: dict, by_title: dict) -> list[str]:
    ex = norm(q["excerpt"])[:70]
    return [r["id"] for r in by_title.get(q["title"], []) if ex and ex in norm(r["text"])]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", type=int, default=9000)
    ap.add_argument("--work", type=Path, default=blc.DEFAULT_DIR / "smoke")
    args = ap.parse_args(argv)
    blc.scratch_env(args.work)
    from app import retrieval

    retrieval.load_index()
    meta = retrieval.all_metadata()
    by_title = collections.defaultdict(list)
    for r in meta:
        by_title[r["document_title"]].append(r)
    qs = [json.loads(x) for x in (ROOT / "data/datasets/ext_labels_qa_train/questions.jsonl").read_text().splitlines()]
    qs = [q for q in qs if q["expect"] == "answer"]
    train_titles = {q["title"] for q in qs}
    train_rows = [r for t in train_titles for r in by_title.get(t, [])]
    train_ids = {r["id"] for r in train_rows}
    by_id = {r["id"]: r for r in meta}
    rng = random.Random(SEED)
    rng.shuffle(qs)
    per = collections.Counter()
    cap = args.queries // 16 + 1
    OUT.mkdir(parents=True, exist_ok=True)
    n = 0
    with (OUT / "train.jsonl").open("w") as fh:
        for q in qs:
            if n >= args.queries:
                break
            if per[q["group"]] >= cap:
                continue
            pos = gold_ids(q, by_title)
            if not pos:
                continue
            hits = retrieval._search_expanded(q["query"], POOL)
            neg = [r for r, _ in hits if r["id"] in train_ids and r["id"] not in pos][:NEG]
            while len(neg) < NEG:
                c = rng.choice(train_rows)
                if c["id"] not in pos and all(c["id"] != x["id"] for x in neg):
                    neg.append(c)
            fh.write(json.dumps({"query": q["query"], "pos": [by_id[p]["text"] for p in pos[:2]],
                                 "neg": [x["text"] for x in neg], "group": q["group"]}) + "\n")
            per[q["group"]] += 1
            n += 1
    print(f"wrote {n} train queries to {OUT / 'train.jsonl'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
