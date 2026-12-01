#!/usr/bin/env python3
"""Fine-tune gc-sig (nreimers/MiniLM-L6-H384-uncased, MIT) as a token tagger for regimen fields.

    python training/sig/train.py train [--minutes 30]
    python training/sig/train.py calibrate      # tau from dev only
    python training/sig/train.py export         # int8 ONNX + manifest in models/gc-sig
    python training/sig/train.py test           # held-out test, once

Training data is tier A only (see docs/model-cards/gc-sig.md). Checkpoints are chosen on dev."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "3")
os.environ.setdefault("MKL_NUM_THREADS", "3")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.3")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.2")

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from app.models import sig as S  # noqa: E402

BASE = "nreimers/MiniLM-L6-H384-uncased"
DATA = ROOT / "data" / "datasets" / "sig"
WORK = ROOT / "data" / "models" / "gc-sig"
OUT = ROOT / "models" / "gc-sig"
METRICS = ROOT / "eval" / "sig_metrics.json"
SEED = 20261201
CLASSES = S.CLASSES
MAXLEN = S.MAX_LEN


def load(split):
    return [json.loads(l) for l in (DATA / f"{split}.jsonl").read_text().splitlines()]


def encode(tok, rows, with_labels=True):
    enc = tok([r["text"] for r in rows], truncation=True, max_length=MAXLEN, return_offsets_mapping=True)
    out = []
    for i, r in enumerate(rows):
        offs = enc["offset_mapping"][i]
        labels = []
        for a, b in offs:
            if b <= a:
                labels.append(-100)
                continue
            lab = 0
            for s, e, f in r["spans"]:
                if a < e and b > s:
                    lab = CLASSES.index(f)
                    break
            labels.append(lab)
        out.append((enc["input_ids"][i], labels, offs))
    return out


def batchify(items, dev, pad=0):
    import torch

    n = max(len(x[0]) for x in items)
    ids = torch.tensor([x[0] + [pad] * (n - len(x[0])) for x in items])
    mask = torch.tensor([[1] * len(x[0]) + [0] * (n - len(x[0])) for x in items])
    lab = torch.tensor([x[1] + [-100] * (n - len(x[1])) for x in items])
    return ids.to(dev), mask.to(dev), lab.to(dev)


def predict(model, items, dev, size=64):
    import torch

    model.eval()
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    res = [None] * len(items)
    with torch.no_grad():
        for i in range(0, len(order), size):
            idx = order[i:i + size]
            ids, mask, _ = batchify([items[j] for j in idx], dev)
            pr = model(input_ids=ids, attention_mask=mask).logits.float().softmax(-1).cpu().tolist()
            for k, j in enumerate(idx):
                res[j] = pr[k][:len(items[j][0])]
    return res


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1]


def score(rows, preds, fields=S.FIELDS):
    """Per-field strict (exact span) and lenient (any overlap, same field) precision, recall and F1."""
    out = {}
    for f in fields:
        c = {"tp_s": 0, "fp_s": 0, "fn_s": 0, "tp_l": 0, "fp_l": 0, "fn_l": 0, "gold_l": 0}
        for r, p in zip(rows, preds):
            g = [tuple(s[:2]) for s in r["spans"] if s[2] == f]
            q = [(a, b) for a, b, ff in p if ff == f]
            gs, qs = set(g), set(q)
            c["tp_s"] += len(gs & qs)
            c["fp_s"] += len(qs - gs)
            c["fn_s"] += len(gs - qs)
            c["tp_l"] += sum(1 for x in q if any(overlap(x, y) for y in g))
            c["fp_l"] += sum(1 for x in q if not any(overlap(x, y) for y in g))
            c["fn_l"] += sum(1 for y in g if not any(overlap(x, y) for x in q))
        d = {}
        for k in ("s", "l"):
            tp, fp, fn = c[f"tp_{k}"], c[f"fp_{k}"], c[f"fn_{k}"]
            p_ = tp / (tp + fp) if tp + fp else 0.0
            r_ = tp / (tp + fn) if tp + fn else 0.0
            d[f"precision_{k}"] = round(p_, 4)
            d[f"recall_{k}"] = round(r_, 4)
            d[f"f1_{k}"] = round(2 * p_ * r_ / (p_ + r_), 4) if p_ + r_ else 0.0
        d["support"] = c["tp_l"] + c["fn_l"]
        out[f] = d
    return out


def macro(sc, key="f1_l"):
    vals = [v[key] for v in sc.values() if v["support"]]
    return sum(vals) / max(1, len(vals))


def decode_all(rows, probs, items, tau):
    return [S.decode(r["text"], it[2], p, tau) for r, p, it in zip(rows, probs, items)]


def train(minutes: float):
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.set_num_threads(3)
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    dev = torch.device("cpu")
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForTokenClassification.from_pretrained(BASE, num_labels=len(CLASSES)).to(dev)
    tr_rows, dv_rows = load("train"), load("dev")
    tr = encode(tok, tr_rows)
    dv_by = {k: [r for r in dv_rows if r["src"].startswith(k)] for k in ("fda", "synth")}
    dv_items = {k: encode(tok, v) for k, v in dv_by.items()}
    bs, epochs = 32, 3
    steps_total = epochs * (len(tr) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=8e-5, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps_total), steps_total)
    wt = torch.tensor([1.0] + [3.0] * (len(CLASSES) - 1)).to(dev)
    lossf = torch.nn.CrossEntropyLoss(weight=wt, ignore_index=-100)
    best, step, t0, log = -1.0, 0, time.time(), []
    WORK.mkdir(parents=True, exist_ok=True)

    def evaluate():
        res = {}
        for k in dv_by:
            pr = predict(model, dv_items[k], dev)
            res[k] = macro(score(dv_by[k], decode_all(dv_by[k], pr, dv_items[k], 0.5)))
        return (res["fda"] + res["synth"]) / 2, res

    stop = False
    for ep in range(epochs):
        order = list(range(len(tr)))
        rng.shuffle(order)
        for i in range(0, len(order) - bs + 1, bs):
            model.train()
            ids, mask, lab = batchify([tr[j] for j in order[i:i + bs]], dev)
            lg = model(input_ids=ids, attention_mask=mask).logits
            loss = lossf(lg.view(-1, len(CLASSES)), lab.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 150 == 0:
                sc, res = evaluate()
                log.append({"step": step, "loss": round(float(loss), 4), "dev_macro_f1_lenient": round(sc, 4),
                            **{f"dev_{k}": round(v, 4) for k, v in res.items()}})
                print(log[-1], flush=True)
                if sc > best:
                    best = sc
                    model.save_pretrained(WORK / "hf")
                    tok.save_pretrained(WORK / "hf")
            if time.time() - t0 > minutes * 60:
                stop = True
                break
        if stop:
            break
    sc, res = evaluate()
    log.append({"step": step, "final": True, "dev_macro_f1_lenient": round(sc, 4)})
    if sc > best:
        model.save_pretrained(WORK / "hf")
        tok.save_pretrained(WORK / "hf")
    (WORK / "train_log.json").write_text(json.dumps({"steps": step, "minutes": round((time.time() - t0) / 60, 1), "log": log}, indent=1))
    print("done", step, "steps")


def load_hf():
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(WORK / "hf")
    model = AutoModelForTokenClassification.from_pretrained(WORK / "hf")
    return model, tok, torch.device("cpu")


def dev_probs():
    model, tok, dev = load_hf()
    rows = load("dev")
    items = encode(tok, rows)
    return rows, items, predict(model, items, dev)


def calibrate():
    rows, items, pr = dev_probs()
    res = {}
    for tau in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
        sc = score(rows, decode_all(rows, pr, items, tau))
        res[tau] = {"macro_f1_lenient": round(macro(sc), 4), "macro_f1_strict": round(macro(sc, "f1_s"), 4),
                    "macro_precision_lenient": round(sum(v["precision_l"] for v in sc.values()) / len(sc), 4)}
    pick = max(res, key=lambda t: res[t]["macro_f1_lenient"] if res[t]["macro_precision_lenient"] >= 0.9 else -1)
    cal = {"tau_span": pick, "by_tau": {str(k): v for k, v in res.items()}}
    (WORK / "calibration.json").write_text(json.dumps(cal, indent=1))
    print(cal)


def datasets_used() -> list[dict]:
    m = json.loads((ROOT / "eval" / "benchmarks" / "dailymed_labels.manifest.json").read_text())
    return [{"name": "dailymed_labels (train split ingredients only, weak labels from app/proposal.py rules)", "tier": m["tier"],
             "licence": m["licence"], "licence_verified": m["licence_verified"], "sha256": m["sha256"]},
            {"name": "synthetic sigs (training/sig/synth.py)", "tier": "A", "licence": "Project-authored (Apache-2.0)",
             "licence_verified": True, "sha256": hashlib.sha256((DATA / "train.jsonl").read_bytes()).hexdigest()}]


def export():
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.set_num_threads(3)
    tok = AutoTokenizer.from_pretrained(WORK / "hf")
    model = AutoModelForTokenClassification.from_pretrained(WORK / "hf", dtype="float32").eval().cpu()
    OUT.mkdir(parents=True, exist_ok=True)
    fp32 = WORK / "model_fp32.onnx"
    s = tok(["take 5 mg daily."] * 2, return_tensors="pt", padding=True)
    torch.onnx.export(model, (s["input_ids"], s["attention_mask"]), str(fp32), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"], dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                                             "logits": {0: "b", 1: "s"}}, opset_version=17, dynamo=False)
    int8 = OUT / "model.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    tok.backend_tokenizer.save(str(OUT / "tokenizer.json"))
    cal = json.loads((WORK / "calibration.json").read_text())
    so = ort.SessionOptions()
    so.intra_op_num_threads = 3
    s8 = ort.InferenceSession(str(int8), sess_options=so, providers=["CPUExecutionProvider"])
    s32 = ort.InferenceSession(str(fp32), sess_options=so, providers=["CPUExecutionProvider"])
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    t.enable_truncation(max_length=MAXLEN)
    t.enable_padding()
    dv = load("dev")[:400]
    agree, tot, lat = 0, 0, []
    for i in range(0, len(dv), 16):
        enc = t.encode_batch([r["text"] for r in dv[i:i + 16]])
        feeds = {"input_ids": np.array([e.ids for e in enc], dtype="int64"),
                 "attention_mask": np.array([e.attention_mask for e in enc], dtype="int64")}
        a = s32.run(None, feeds)[0].argmax(-1)
        t0 = time.perf_counter()
        b = s8.run(None, feeds)[0].argmax(-1)
        lat.append((time.perf_counter() - t0) * 1000 / len(enc))
        m = feeds["attention_mask"].astype(bool)
        agree += int((a[m] == b[m]).sum())
        tot += int(m.sum())
    manifest = {"name": "gc-sig", "version": "0.1.0", "licence": "Apache-2.0",
                "base_model": {"name": BASE, "licence": "MIT"},
                "training_data": datasets_used(), "classes": list(CLASSES),
                "thresholds": {"span": cal["tau_span"]}, "max_len": MAXLEN, "sha256": S.base._sha256(int8),
                "int8_fp32_token_agreement": round(agree / tot, 5), "latency_ms_per_text_batch16": round(sum(lat) / len(lat), 1)}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(manifest)


def test():
    rows, tau = load("test"), json.loads((WORK / "calibration.json").read_text())["tau_span"]
    model, tok, dev = load_hf()
    out = {"tau": tau, "note": "test split read once; fda_weak labels come from the rules, so that score measures "
                               "agreement with them, not correctness"}
    for k in ("fda", "synth"):
        sub = [r for r in rows if r["src"].startswith(k)]
        items = encode(tok, sub)
        pr = predict(model, items, dev)
        out[k] = {"n": len(sub), "per_field": score(sub, decode_all(sub, pr, items, tau))}
        out[k]["macro_f1_lenient"] = round(macro(out[k]["per_field"]), 4)
        out[k]["macro_f1_strict"] = round(macro(out[k]["per_field"], "f1_s"), 4)
    METRICS.write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k]["macro_f1_lenient"] for k in ("fda", "synth")}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "calibrate", "export", "test"])
    ap.add_argument("--minutes", type=float, default=30)
    a = ap.parse_args()
    {"train": lambda: train(a.minutes), "calibrate": calibrate, "export": export, "test": test}[a.cmd]()
