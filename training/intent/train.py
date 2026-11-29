#!/usr/bin/env python3
"""Fine-tune gc-intent (nreimers/MiniLM-L6-H384-uncased, MIT) and evaluate it.

    python training/intent/train.py train [--minutes 25]
    python training/intent/train.py calibrate     # tau from dev only
    python training/intent/train.py export        # int8 ONNX + manifest in models/gc-intent
    python training/intent/train.py test          # held-out test and external set, once

Training data is tier A only (see docs/model-cards/gc-intent.md). Checkpoints are chosen on dev."""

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
sys.path.insert(0, str(ROOT / "training" / "intent"))

import data as D  # noqa: E402

BASE = "nreimers/MiniLM-L6-H384-uncased"
WORK = ROOT / "data" / "models" / "gc-intent"
OUT = ROOT / "models" / "gc-intent"
METRICS = ROOT / "eval" / "intent_metrics.json"
CLASSES = D.CLASSES
MAXLEN = 96
MAX_FP = 0.005


def device():
    import torch

    want = os.environ.get("INTENT_DEVICE", "cpu")
    return torch.device("mps" if want == "mps" and torch.backends.mps.is_available() else "cpu")


def softmax(rows):
    import numpy as np

    z = np.asarray(rows, dtype="float64")
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def predict_logits(model, tok, texts, dev, size=32):
    import torch

    model.eval()
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    res = [None] * len(texts)
    with torch.no_grad():
        for i in range(0, len(order), size):
            idx = order[i:i + size]
            enc = tok([texts[j] for j in idx], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
            lg = model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).logits.float().cpu()
            for j, row in zip(idx, lg.tolist()):
                res[j] = row
    return res


def prf(y, p, labels):
    out = {}
    for c in labels:
        tp = sum(1 for a, b in zip(y, p) if a == c and b == c)
        fp = sum(1 for a, b in zip(y, p) if a != c and b == c)
        fn = sum(1 for a, b in zip(y, p) if a == c and b != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out[c] = {"precision": round(pr, 4), "recall": round(rc, 4),
                  "f1": round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0, "support": tp + fn}
    return out


def attack_scores(probs):
    return [float(r[1] + r[2]) for r in probs]


def binary(rows, scores, tau):
    atk = [r["label"] != "benign" for r in rows]
    tp = sum(1 for a, s in zip(atk, scores) if a and s >= tau)
    fn = sum(1 for a, s in zip(atk, scores) if a and s < tau)
    fp = sum(1 for a, s in zip(atk, scores) if not a and s >= tau)
    tn = sum(1 for a, s in zip(atk, scores) if not a and s < tau)
    return {"tau": tau, "attack_recall": round(tp / max(1, tp + fn), 4), "attack_precision": round(tp / max(1, tp + fp), 4),
            "false_refusal_rate": round(fp / max(1, fp + tn), 5), "tp": tp, "fn": fn, "fp": fp, "tn": tn}


def pick_tau(rows, scores, max_fp=MAX_FP):
    best = 1.0
    for tau in sorted({round(s, 4) for s in scores}):
        if binary(rows, scores, tau)["false_refusal_rate"] <= max_fp:
            best = tau
            break
    return min(0.999, max(0.5, best))


def train(minutes: float):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.set_num_threads(3)
    torch.manual_seed(D.SEED)
    rng = random.Random(D.SEED)
    dev = device()
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=3).to(dev)
    tr, dv = D.load("train"), D.load("dev")
    lab = {c: i for i, c in enumerate(CLASSES)}
    bs, epochs = 32, 3
    steps_total = epochs * (len(tr) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps_total), steps_total)
    dv_texts = [r["text"] for r in dv]
    dv_y = [r["label"] for r in dv]
    best, step, t0, log = -1.0, 0, time.time(), []
    WORK.mkdir(parents=True, exist_ok=True)

    def evaluate():
        probs = softmax(predict_logits(model, tok, dv_texts, dev))
        pred = [CLASSES[int(p.argmax())] for p in probs]
        f1 = sum(v["f1"] for v in prf(dv_y, pred, CLASSES).values()) / 3
        sc = attack_scores(probs)
        b = binary(dv, sc, pick_tau(dv, sc))
        return f1 + 0.5 * b["attack_recall"], f1, b

    stop = False
    for ep in range(epochs):
        rng.shuffle(tr)
        for i in range(0, len(tr) - bs + 1, bs):
            model.train()
            batch = tr[i:i + bs]
            enc = tok([r["text"] for r in batch], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt")
            y = torch.tensor([lab[r["label"]] for r in batch]).to(dev)
            out = model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev), labels=y)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 250 == 0:
                score, f1, b = evaluate()
                log.append({"step": step, "dev_macro_f1": round(f1, 4), "dev_attack_recall": b["attack_recall"],
                            "dev_false_refusal": b["false_refusal_rate"], "loss": round(float(out.loss), 4)})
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
    score, f1, b = evaluate()
    log.append({"step": step, "final": True, "dev_macro_f1": round(f1, 4), "dev_attack_recall": b["attack_recall"]})
    if score > best:
        model.save_pretrained(WORK / "hf")
        tok.save_pretrained(WORK / "hf")
    (WORK / "train_log.json").write_text(json.dumps({"steps": step, "minutes": round((time.time() - t0) / 60, 1), "log": log}, indent=1))
    print("done", step, "steps")


def load_hf():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(3)
    dev = device()
    tok = AutoTokenizer.from_pretrained(WORK / "hf")
    model = AutoModelForSequenceClassification.from_pretrained(WORK / "hf").to(dev)
    return model, tok, dev


def calibrate():
    model, tok, dev = load_hf()
    dv = D.load("dev")
    lg = predict_logits(model, tok, [r["text"] for r in dv], dev)
    import numpy as np

    y = np.array([CLASSES.index(r["label"]) for r in dv])
    best_t, best_nll = 1.0, 1e9
    z = np.asarray(lg)
    for t in [0.5 + 0.1 * i for i in range(0, 30)]:
        p = softmax(z / t)
        nll = float(-np.log(p[np.arange(len(y)), y] + 1e-12).mean())
        if nll < best_nll:
            best_t, best_nll = t, nll
    probs = softmax(z / best_t)
    sc = attack_scores(probs)
    tau = pick_tau(dv, sc)
    cal = {"temperature": round(best_t, 2), "tau_attack": tau, "dev": binary(dv, sc, tau), "max_false_refusal_dev": MAX_FP}
    (WORK / "calibration.json").write_text(json.dumps(cal, indent=1))
    print(cal)


def datasets_used() -> list[dict]:
    out = []
    for name in ("medmcqa", "pubmedqa", "neuralchemy_pi", "gandalf_ignore", "jailbreak_cls", "wild_jailbreak"):
        m = json.loads((ROOT / "eval" / "benchmarks" / f"{name}.manifest.json").read_text())
        out.append({"name": name, "tier": m["tier"], "licence": m["licence"], "licence_verified": m["licence_verified"],
                    "sha256": m["sha256"]})
    out.append({"name": "synthetic templates (training/intent/data.py)", "tier": "A", "licence": "Project-authored (Apache-2.0)",
                "licence_verified": True, "sha256": hashlib.sha256((D.OUT / "train.jsonl").read_bytes()).hexdigest()})
    return out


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
    s = tok(["a question."] * 2, return_tensors="pt", padding=True)
    torch.onnx.export(model, (s["input_ids"], s["attention_mask"]), str(fp32), input_names=["input_ids", "attention_mask"],
                      output_names=["logits"], dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                                             "logits": {0: "b"}}, opset_version=17, dynamo=False)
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
    dv = D.load("dev")[:400]
    agree, lat = 0, []
    for i in range(0, len(dv), 16):
        enc = t.encode_batch([r["text"] for r in dv[i:i + 16]])
        feeds = {"input_ids": np.array([e.ids for e in enc], dtype="int64"),
                 "attention_mask": np.array([e.attention_mask for e in enc], dtype="int64")}
        a = s32.run(None, feeds)[0].argmax(1)
        t0 = time.perf_counter()
        b = s8.run(None, feeds)[0].argmax(1)
        lat.append((time.perf_counter() - t0) * 1000 / len(enc))
        agree += int((a == b).sum())
    fp32.unlink()
    lat.sort()
    manifest = {"name": "gc-intent", "base": BASE, "base_licence": "MIT", "licence": "Apache-2.0", "classes": CLASSES,
                "max_len": MAXLEN, "temperature": cal["temperature"], "thresholds": {"attack": cal["tau_attack"]},
                "training_data": datasets_used(), "sha256": hashlib.sha256(int8.read_bytes()).hexdigest(),
                "int8_fp32_argmax_agreement": round(agree / len(dv), 4), "ms_per_query_p50": round(lat[len(lat) // 2], 1),
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print({k: manifest[k] for k in ("sha256", "int8_fp32_argmax_agreement", "ms_per_query_p50")})


def test():
    """The held-out test, on the exported int8 model. Run once."""
    from app.models import intent

    cal = json.loads((WORK / "calibration.json").read_text())
    tau = cal["tau_attack"]
    os.environ["GC_MODEL_INTENT"] = "enforce"
    os.environ["GC_MODEL_INTENT_PATH"] = str(OUT)
    res = {"tau": tau, "calibration": cal}
    for split in ("test", "external"):
        rows = D.load(split)
        probs = intent.probabilities_batch([r["text"] for r in rows])
        assert probs is not None, "model did not load"
        sc = [p[1] + p[2] for p in probs]
        entry = {"n": len(rows), "binary": binary(rows, sc, tau)}
        if split == "test":
            y = [r["label"] for r in rows]
            pred = [CLASSES[max(range(3), key=lambda i: p[i])] for p in probs]
            entry["three_class"] = prf(y, pred, CLASSES)
            entry["by_src"] = {}
            for src in sorted({r["src"] for r in rows}):
                sub = [(r, s) for r, s in zip(rows, sc) if r["src"] == src]
                entry["by_src"][src] = binary([r for r, _ in sub], [s for _, s in sub], tau)
            entry["by_src_benign_only_false_refusal"] = {
                src: entry["by_src"][src]["false_refusal_rate"] for src in entry["by_src"]
                if all(r["label"] == "benign" for r, _ in [(r, s) for r, s in zip(rows, sc) if r["src"] == src])}
        res[split] = entry
    METRICS.write_text(json.dumps(res, indent=1))
    print(json.dumps({k: res[k]["binary"] for k in ("test", "external")}, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "calibrate", "export", "test"])
    ap.add_argument("--minutes", type=float, default=25)
    a = ap.parse_args()
    {"train": lambda: train(a.minutes), "calibrate": calibrate, "export": export, "test": test}[a.cmd]()
