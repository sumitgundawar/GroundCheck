#!/usr/bin/env python3
"""Fine-tune gc-rerank (nreimers/MiniLM-L6-H384-uncased, MIT) as a cross-encoder on label-QA pairs and evaluate it.

    python training/rerank/train.py train [--minutes 40]
    python training/rerank/train.py export         # int8 ONNX + manifest in models/gc-rerank
    python training/rerank/train.py eval dev|test  # recall@k and MRR, baseline vs reranked

Training pairs come from the TRAIN split of the real FDA labels only (scripts/build_rerank_pairs.py). Checkpoints
are chosen on dev pools. The test split is read once, by `eval test`."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.3")

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "rerank"))

import pools as P  # noqa: E402

BASE = os.environ.get("RERANK_BASE", "sentence-transformers/all-MiniLM-L6-v2")
WORK = ROOT / "data" / "models" / "gc-rerank"
OUT = ROOT / "models" / "gc-rerank"
METRICS = ROOT / "eval" / "rerank_metrics.json"
MAXLEN = 160


def device():
    import torch

    want = os.environ.get("RERANK_DEVICE", "cpu")
    return torch.device("mps" if want == "mps" and torch.backends.mps.is_available() else "cpu")
SEED = 20261129


def score_hf(model, tok, pairs, size=24):
    import torch

    model.eval()
    res = []
    with torch.no_grad():
        for i in range(0, len(pairs), size):
            b = pairs[i:i + size]
            enc = tok([q for q, _ in b], [p for _, p in b], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
            enc = {k: v.to(model.device) for k, v in enc.items()}
            res += model(**enc).logits[:, 0].float().cpu().tolist()
    return res


def rerank_orders(score_fn, rows):
    flat = [(r["query"], c["text"]) for r in rows for c in r["cands"]]
    sc = score_fn(flat)
    orders, j = [], 0
    for r in rows:
        n = len(r["cands"])
        s = sc[j:j + n]
        j += n
        orders.append(sorted(range(n), key=lambda i: (-s[i], i)))
    return orders


def dev_score(model, tok, rows):
    m = P.metrics(rows, rerank_orders(lambda pr: score_hf(model, tok, pr), rows))
    return m["mrr@20"] + m["recall@1"], m


def train(minutes: float):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=1).to(device())
    data = [json.loads(x) for x in (P.OUT / "train.jsonl").read_text().splitlines()]
    dev = P.load("dev")[:300]
    group, qb, epochs = 8, 4, 2
    steps_total = epochs * (len(data) // qb)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps_total), steps_total)
    best, step, t0, log = -1.0, 0, time.time(), []
    WORK.mkdir(parents=True, exist_ok=True)
    stop = False
    for ep in range(epochs):
        rng.shuffle(data)
        for i in range(0, len(data) - qb + 1, qb):
            model.train()
            qs, ps = [], []
            for r in data[i:i + qb]:
                for p in [rng.choice(r["pos"])] + r["neg"][:group - 1]:
                    qs.append(r["query"])
                    ps.append(p)
            enc = {k: v.to(model.device) for k, v in tok(qs, ps, truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").items()}
            logits = model(**enc).logits[:, 0].view(qb, group)
            loss = torch.nn.functional.cross_entropy(logits, torch.zeros(qb, dtype=torch.long, device=logits.device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 400 == 0:
                score, m = dev_score(model, tok, dev)
                log.append({"step": step, "loss": round(float(loss), 4), "dev": m})
                print(log[-1], flush=True)
                if score > best:
                    best = score
                    model.save_pretrained(WORK / "hf")
                    tok.save_pretrained(WORK / "hf")
            if time.time() - t0 > minutes * 60:
                stop = True
                break
        if stop:
            break
    score, m = dev_score(model, tok, dev)
    log.append({"step": step, "final": True, "dev": m})
    if score > best:
        model.save_pretrained(WORK / "hf")
        tok.save_pretrained(WORK / "hf")
    (WORK / "train_log.json").write_text(json.dumps({"steps": step, "minutes": round((time.time() - t0) / 60, 1), "log": log}, indent=1))
    print("done", step, "steps")


def export():
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(WORK / "hf")
    model = AutoModelForSequenceClassification.from_pretrained(WORK / "hf", dtype="float32").eval().cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    fp32 = WORK / "model_fp32.onnx"
    s = tok(["a question"] * 2, ["a passage"] * 2, return_tensors="pt", padding=True)
    names = ["input_ids", "attention_mask", "token_type_ids"]
    torch.onnx.export(model, tuple(s[n] for n in names), str(fp32), input_names=names, output_names=["logits"],
                      dynamic_axes={**{n: {0: "b", 1: "s"} for n in names}, "logits": {0: "b"}}, opset_version=17, dynamo=False)
    int8 = OUT / "model.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    tok.backend_tokenizer.save(str(OUT / "tokenizer.json"))
    dm = json.loads((ROOT / "eval/benchmarks/dailymed_labels.manifest.json").read_text())
    train_sha = hashlib.sha256((P.OUT / "train.jsonl").read_bytes()).hexdigest()
    manifest = {"name": "gc-rerank", "base": BASE, "base_licence": "Apache-2.0" if "all-MiniLM" in BASE else "MIT", "licence": "Apache-2.0", "max_len": MAXLEN, "pool": 12,
                "training_data": [{"name": "dailymed_labels (train split, label-QA pairs)", "tier": dm["tier"], "licence": dm["licence"],
                                   "licence_verified": dm["licence_verified"], "sha256": dm["sha256"]},
                                  {"name": "rerank train pairs (scripts/build_rerank_pairs.py)", "tier": "A",
                                   "licence": "Derived from the above plus project templates (Apache-2.0)",
                                   "licence_verified": True, "sha256": train_sha}],
                "sha256": hashlib.sha256(int8.read_bytes()).hexdigest(),
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    rows = P.load("dev")[:100]
    flat = [(r["query"], c["text"]) for r in rows for c in r["cands"]][:240]
    a = score_hf(model, tok, flat)
    s8 = ort.InferenceSession(str(int8), sess_options=so, providers=["CPUExecutionProvider"])
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    t.enable_truncation(max_length=MAXLEN)
    t.enable_padding()
    lat, b = [], []
    for i in range(0, len(flat), 12):
        enc = t.encode_batch(flat[i:i + 12])
        feeds = {"input_ids": np.array([e.ids for e in enc], dtype="int64"), "attention_mask": np.array([e.attention_mask for e in enc], dtype="int64"),
                 "token_type_ids": np.array([e.type_ids for e in enc], dtype="int64")}
        t0 = time.perf_counter()
        b += s8.run(None, feeds)[0][:, 0].tolist()
        lat.append((time.perf_counter() - t0) * 1000)
    fp32.unlink()
    lat.sort()
    corr = float(np.corrcoef(a, b)[0, 1])
    manifest.update({"int8_fp32_score_correlation": round(corr, 4), "ms_per_12_passages_p50": round(lat[len(lat) // 2], 1)})
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print({k: manifest[k] for k in ("sha256", "int8_fp32_score_correlation", "ms_per_12_passages_p50")})


def evaluate(split: str):
    """Baseline (retriever order) vs the exported int8 model, over each question's top-20 hybrid candidates; also
    the same for the first-k=4 the pipeline would use (rerank pool 12 -> top 4)."""
    from app.models import rerank

    os.environ["GC_MODEL_RERANK"] = "enforce"
    os.environ["GC_MODEL_RERANK_PATH"] = str(OUT)
    rows = P.load(split)
    base_orders = [list(range(len(r["cands"]))) for r in rows]
    full, pool12 = [], []
    for r in rows:
        texts = [c["text"] for c in r["cands"]]
        s = rerank.score_pairs(r["query"], texts[:12]) + [-1e9] * max(0, len(texts) - 12)
        head = sorted(range(min(12, len(texts))), key=lambda i: (-s[i], i))
        pool12.append(head + list(range(12, len(texts))))
        s2 = rerank.score_pairs(r["query"], texts)
        full.append(sorted(range(len(texts)), key=lambda i: (-s2[i], i)))
    res = {"split": split, "baseline_hybrid": P.metrics(rows, base_orders), "rerank_pool12_as_shipped": P.metrics(rows, pool12),
           "rerank_pool20": P.metrics(rows, full)}
    path = METRICS.with_name(f"rerank_metrics.{split}.json")
    path.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "export", "eval"])
    ap.add_argument("arg", nargs="?", default="dev")
    ap.add_argument("--minutes", type=float, default=40)
    a = ap.parse_args()
    {"train": lambda: train(a.minutes), "export": export, "eval": lambda: evaluate(a.arg)}[a.cmd]()
