"""Candidate pools for evaluating the reranker: question, hybrid candidates in retriever order, gold flags.

    python training/rerank/pools.py dev 2000
    python training/rerank/pools.py test 6000      # held-out; use once"""

from __future__ import annotations

import collections
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import build_label_corpus as blc  # noqa: E402
import build_rerank_pairs as brp  # noqa: E402

OUT = brp.OUT
DEPTH = 20


def questions_path(split: str) -> Path:
    return ROOT / "data/datasets" / ("ext_labels_qa" if split == "test" else f"ext_labels_qa_{split}") / "questions.jsonl"


def build(split: str, n: int) -> None:
    blc.scratch_env(blc.DEFAULT_DIR / "smoke")
    from app import retrieval

    retrieval.load_index()
    by_title = collections.defaultdict(list)
    for r in retrieval.all_metadata():
        by_title[r["document_title"]].append(r)
    qs = [json.loads(x) for x in questions_path(split).read_text().splitlines()]
    qs = [q for q in qs if q["expect"] == "answer"]
    rng = random.Random(brp.SEED)
    rng.shuffle(qs)
    per, cap, rows = collections.Counter(), n // 16 + 1, []
    for q in qs:
        if len(rows) >= n:
            break
        gold = set(brp.gold_ids(q, by_title))
        if not gold or per[q["group"]] >= cap:
            continue
        hits = retrieval._search_expanded(q["query"], DEPTH)
        rows.append({"id": q["id"], "query": q["query"], "group": q["group"],
                     "cands": [{"id": r["id"], "text": r["text"], "cos": s, "gold": r["id"] in gold} for r, s in hits]})
        per[q["group"]] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{split}_pool.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    print(f"{split}: {len(rows)} questions")


def load(split: str) -> list[dict]:
    return [json.loads(x) for x in (OUT / f"{split}_pool.jsonl").read_text().splitlines()]


def metrics(rows: list[dict], orders: list[list[int]], ks=(1, 2, 4, 10)) -> dict:
    """orders[i] lists candidate indexes of rows[i] best first. Recall@k = a gold passage in the top k."""
    out = {"n": len(rows)}
    for k in ks:
        out[f"recall@{k}"] = round(sum(any(r["cands"][i]["gold"] for i in o[:k]) for r, o in zip(rows, orders)) / len(rows), 4)
    rr = 0.0
    for r, o in zip(rows, orders):
        for pos, i in enumerate(o, 1):
            if r["cands"][i]["gold"]:
                rr += 1 / pos
                break
    out["mrr@20"] = round(rr / len(rows), 4)
    return out


if __name__ == "__main__":
    build(sys.argv[1], int(sys.argv[2]))
