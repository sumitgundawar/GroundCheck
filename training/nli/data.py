"""Training and evaluation data for gc-nli. Labels: 0 entailed, 1 neutral, 2 contradicted."""

from __future__ import annotations

import ast
import hashlib
import json
import random
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DS = ROOT / "data" / "datasets"
EXT = ROOT / "data" / "external"
LABEL_NAMES = ("entailed", "neutral", "contradicted")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def perturb(split: str) -> list[dict]:
    with (DS / "verify_perturb" / f"{split}.jsonl").open(encoding="utf-8") as fh:
        return [dict(json.loads(line), src="perturb") for line in fh]


def pubhealth(split: str) -> list[dict]:
    """PubHealth: the fact-checker explanation is the source; true is entailed, false is contradicted."""
    name = {"dev": "validation"}.get(split, split)
    rows = pq.read_table(DS / "pubhealth" / "default" / name / "0000.parquet").to_pylist()
    out = []
    for r in rows:
        label = {2: 0, 0: 2}.get(r["label"])
        prem = (r.get("explanation") or "").strip()
        if label is None or not prem or not (r.get("claim") or "").strip():
            continue
        out.append({"premise": prem, "claim": r["claim"].strip(), "label": label, "kind": "pubhealth", "src": "pubhealth"})
    return out


def _knowledge(raw) -> str:
    try:
        parts = ast.literal_eval(raw) if isinstance(raw, str) else raw
        return " ".join(parts) if isinstance(parts, (list, tuple)) else str(raw)
    except (ValueError, SyntaxError):
        return str(raw)


def medhallu_rows(folder: str) -> list[dict]:
    t = pq.read_table(DS / "medhallu" / folder / "train-00000-of-00001.parquet").to_pylist()
    out = []
    for r in t:
        prem = _knowledge(r["Knowledge"]).strip()
        q = r["Question"].strip()
        out.append({"premise": prem, "claim": r["Ground Truth"].strip(), "label": 0, "kind": "medhallu_truth",
                    "src": "medhallu", "q": q})
        out.append({"premise": prem, "claim": r["Hallucinated Answer"].strip(), "label": 2,
                    "kind": "medhallu_hallucinated", "src": "medhallu", "q": q,
                    "category": r.get("Category of Hallucination", "")})
    return out


def medhallu_train_dev(split: str) -> list[dict]:
    """pqa_artificial split by question: 90% train, 10% dev. pqa_labeled is the held-out test and is never used here."""
    rows = medhallu_rows("pqa_artificial")
    keep = (lambda b: b >= 10) if split == "train" else (lambda b: b < 10)
    return [r for r in rows if keep(int(hashlib.sha256(r["q"].encode()).hexdigest()[:8], 16) % 100)]


def medhallu_test() -> list[dict]:
    return medhallu_rows("pqa_labeled")


def train_mix(perturb_n: int, seed: int, medhallu_n: int = 6000) -> list[dict]:
    rng = random.Random(seed)
    p = perturb("train")
    by = {0: [], 1: [], 2: []}
    for r in p:
        by[r["label"]].append(r)
    per = perturb_n // 3
    sub = []
    for v in by.values():
        rng.shuffle(v)
        sub += v[:per]
    mh = medhallu_train_dev("train")
    rng.shuffle(mh)
    rows = sub + pubhealth("train") + mh[:medhallu_n]
    rng.shuffle(rows)
    return rows


def dev_sets(n_perturb: int = 2000, seed: int = 1) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    p = perturb("dev")
    rng.shuffle(p)
    return {"perturb": p[:n_perturb], "pubhealth": pubhealth("dev"), "medhallu": medhallu_train_dev("dev")}
