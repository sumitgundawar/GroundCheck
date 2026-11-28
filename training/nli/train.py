#!/usr/bin/env python3
"""Fine-tune gc-nli (microsoft/deberta-v3-small, MIT) and evaluate it.

    python training/nli/train.py train [--minutes 40] [--perturb 90000]
    python training/nli/train.py calibrate        # temperature and thresholds from dev only
    python training/nli/train.py test             # the held-out test, once, on the exported int8 model

Training data is tier A only (see training/nli/README.md). Checkpoints are chosen on dev. Test is read once."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.4")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "nli"))

import data as D  # noqa: E402
import metrics as M  # noqa: E402

BASE = "microsoft/deberta-v3-small"
OUT = ROOT / "data" / "models" / "gc-nli"
METRICS = ROOT / "eval" / "nli_metrics.json"
MAXLEN = {"perturb": 160, "pubhealth": 256, "medhallu": 256}


def device():
    import torch

    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def encode(tok, rows, src):
    return tok([r["premise"] for r in rows], [r["claim"] for r in rows], truncation="longest_first",
               max_length=MAXLEN.get(src, 256), padding=True, return_tensors="pt")


def batches(rows, size, seed):
    rng = random.Random(seed)
    by: dict[str, list] = {}
    for r in rows:
        by.setdefault(r["src"], []).append(r)
    out = []
    for src, rs in by.items():
        rng.shuffle(rs)
        n = size if src == "perturb" else max(6, size // 2)
        out += [(src, rs[i:i + n]) for i in range(0, len(rs), n)]
    rng.shuffle(out)
    return out


def predict_logits(model, tok, rows, src, dev, size=24):
    import torch

    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["premise"]) + len(rows[i]["claim"]))
    res = [None] * len(rows)
    with torch.no_grad():
        for i in range(0, len(order), size):
            idx = order[i:i + size]
            enc = encode(tok, [rows[j] for j in idx], src)
            lg = model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).logits.float().cpu()
            for j, row in zip(idx, lg.tolist()):
                res[j] = row
    return res


def dev_score(model, tok, dev_rows, dev):
    scores, logits = {}, {}
    for src, rows in dev_rows.items():
        lg = predict_logits(model, tok, rows, src, dev)
        logits[src] = lg
        pred = [max(range(3), key=lambda k: r[k]) for r in lg]
        scores[src] = M.prf([r["label"] for r in rows], pred)["macro_f1"]
    return sum(scores.values()) / len(scores), scores, logits


def train(args):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    dev = device()
    if dev.type == "mps":
        torch.mps.set_per_process_memory_fraction(0.4)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSequenceClassification.from_pretrained(BASE, num_labels=3, dtype="float32").to(dev)
    model.deberta.embeddings.word_embeddings.weight.requires_grad_(False)
    rows = D.train_mix(args.perturb, args.seed, args.medhallu)
    dev_rows = D.dev_sets()
    print(f"train rows {len(rows)} device {dev}", flush=True)
    opt = torch.optim.AdamW([q for q in model.parameters() if q.requires_grad], lr=args.lr, weight_decay=0.01)
    bl = batches(rows, args.batch, args.seed)
    est_total = args.steps or len(bl)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * est_total), est_total)
    OUT.mkdir(parents=True, exist_ok=True)
    best, started, step, history = -1.0, time.time(), 0, []
    deadline = started + args.minutes * 60
    done = False
    epoch = 0
    while not done:
        for src, rs in bl:
            model.train()
            enc = encode(tok, rs, src)
            labels = torch.tensor([r["label"] for r in rs], device=dev)
            loss = torch.nn.functional.cross_entropy(
                model(input_ids=enc["input_ids"].to(dev), attention_mask=enc["attention_mask"].to(dev)).logits.float(),
                labels, label_smoothing=0.05)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if dev.type == "mps" and step % 10 == 0:
                torch.mps.empty_cache()
            if step % 50 == 0:
                print(f"step {step}/{est_total} loss {loss.item():.4f} {time.time() - started:.0f}s", flush=True)
            if step % args.eval_every == 0 or step >= est_total or time.time() > deadline:
                score, per, _ = dev_score(model, tok, dev_rows, dev)
                history.append({"step": step, "dev_macro_f1_mean": round(score, 4), "per_set": {k: round(v, 4) for k, v in per.items()}})
                print("dev", history[-1], flush=True)
                if score > best:
                    best = score
                    model.save_pretrained(OUT / "hf")
                    tok.save_pretrained(OUT / "hf")
                if step >= est_total or time.time() > deadline:
                    done = True
                    break
        epoch += 1
        bl = batches(rows, args.batch, args.seed + epoch)
    (OUT / "train_history.json").write_text(json.dumps({"base": BASE, "args": vars(args), "steps": step,
                                                       "seconds": round(time.time() - started), "best_dev": best,
                                                       "history": history}, indent=1))
    print("best dev", best)


def load_hf():
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dev = device()
    tok = AutoTokenizer.from_pretrained(OUT / "hf")
    return AutoModelForSequenceClassification.from_pretrained(OUT / "hf", dtype="float32").to(dev), tok, dev


def fit_temperature(logits, labels):
    import torch

    lg = torch.tensor(logits)
    y = torch.tensor(labels)
    t = torch.nn.Parameter(torch.ones(1))
    opt = torch.optim.LBFGS([t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(lg / t.clamp(min=0.05), y)
        loss.backward()
        return loss

    opt.step(closure)
    return float(t.clamp(min=0.05).item())


def calibrate(args):
    """Temperature and thresholds from dev only. The contradiction threshold gives at most `--max-false-flag` of
    entailed dev pairs (all three dev sets pooled, perturb weighted down to the size of the external sets)."""
    model, tok, dev = load_hf()
    dev_rows = D.dev_sets()
    _, _, logits = dev_score(model, tok, dev_rows, dev)
    allrows = [r for k in dev_rows for r in dev_rows[k]]
    alllg = [l for k in dev_rows for l in logits[k]]
    T = fit_temperature(alllg, [r["label"] for r in allrows])
    probs = {k: [M.softmax_row(l, T) if hasattr(M, "softmax_row") else _sm(l, T) for l in logits[k]] for k in dev_rows}
    res = {"temperature": round(T, 4), "max_false_flag": args.max_false_flag, "per_set": {}}
    pooled_pc, pooled_y, pooled_w = [], [], []
    for k in dev_rows:
        pc = [p[2] for p in probs[k]]
        y = [r["label"] for r in dev_rows[k]]
        res["per_set"][k] = M.recall_at_false_flag(pc, y, args.max_false_flag)
        w = 1.0 if k != "perturb" else len(dev_rows["pubhealth"] + dev_rows["medhallu"]) / max(1, len(dev_rows["perturb"]))
        pooled_pc += pc
        pooled_y += y
        pooled_w += [w] * len(pc)
    ent = sorted(((p, w) for p, l, w in zip(pooled_pc, pooled_y, pooled_w) if l == 0), reverse=True)
    total = sum(w for _, w in ent)
    acc, thr = 0.0, 1.0
    for p, w in ent:
        if (acc + w) / total > args.max_false_flag:
            thr = min(1.0, p + 1e-6)
            break
        acc += w
    thr = max(thr, args.min_threshold)
    neutral_thr = args.neutral_threshold
    res["thresholds"] = {"contradict": round(thr, 4), "neutral": neutral_thr}
    pos = [(p, w) for p, l, w in zip(pooled_pc, pooled_y, pooled_w) if l == 2]
    res["dev_pooled"] = {"false_flag_entailed": round(sum(w for p, w in ent if p >= thr) / total, 4),
                         "recall_contradicted": round(sum(w for p, w in pos if p >= thr) / sum(w for _, w in pos), 4)}
    (OUT / "calibration.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def test(args):
    """The held-out test, run once against the exported int8 model. Refuses to run twice without --force."""
    os.environ.setdefault("GC_ORT_THREADS", "2")
    os.environ["GC_MODEL_NLI"] = "enforce"
    os.environ["GC_MODEL_NLI_PATH"] = str(OUT)
    from app.models import base, nli

    if METRICS.exists() and "test" in json.loads(METRICS.read_text()) and not args.force:
        raise SystemExit("test metrics already recorded; the test set is read once (use --force to overwrite)")
    mode, model = base.active("nli")
    if model is None:
        raise SystemExit(f"model not loaded: {base.unavailable_reason('nli')}")
    tau = nli.thresholds(model.manifest)

    def run(rows):
        out = []
        for i in range(0, len(rows), 16):
            out += nli.probabilities_batch([(r["premise"], r["claim"]) for r in rows[i:i + 16]])
        return out

    def report(rows, probs):
        y = [r["label"] for r in rows]
        pred = [max(range(3), key=lambda k: p[k]) for p in probs]
        pc = [p[2] for p in probs]
        res = {"n": len(rows), "labels": {n: sum(1 for v in y if v == i) for i, n in enumerate(D.LABEL_NAMES)},
               "three_way": {k: (v if k in ("macro_f1", "accuracy") else {kk: round(vv, 4) if isinstance(vv, float) else vv
                                                                           for kk, vv in v.items()})
                             for k, v in M.prf(y, pred).items()}}
        res["three_way"] = {D.LABEL_NAMES[k] if isinstance(k, int) else k: v for k, v in res["three_way"].items()}
        ent = [i for i, v in enumerate(y) if v == 0]
        pos = [i for i, v in enumerate(y) if v == 2]
        flagged = [p >= tau["contradict"] for p in pc]
        tp = sum(flagged[i] for i in pos)
        fpn = sum(flagged[i] for i, v in enumerate(y) if v != 2)
        fp = sum(flagged[i] for i in ent)
        prec = tp / (tp + fpn) if tp + fpn else 0.0
        rec = tp / len(pos) if pos else 0.0
        res["at_threshold"] = {"tau_contradict": tau["contradict"],
                               "contradiction_recall": {"value": round(rec, 4), "ci95": M.wilson(tp, len(pos))},
                               "false_flag_on_entailed": {"value": round(fp / max(1, len(ent)), 4), "ci95": M.wilson(fp, len(ent))},
                               "precision": round(prec, 4),
                               "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}
        res["recall_at_5pct_false_flag_entailed"] = M.recall_at_false_flag(pc, y, 0.05)
        res["calibration"] = {**M.contradiction_report(probs, y),
                              "ece_confidence_3way": round(M.ece([max(p) for p in probs],
                                                                  [1 if a == b else 0 for a, b in zip(pred, y)]), 4)}
        return res

    out = {"model": "gc-nli", "base": BASE, "format": "onnx-int8", "temperature": model.manifest.get("temperature"),
           "thresholds": tau, "test": {}, "recorded_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "note": "thresholds and temperature were fixed on dev before this run; test is read once"}
    rows = D.perturb("test")
    pr = run(rows)
    r = report(rows, pr)
    by_kind = {}
    for row, p in zip(rows, pr):
        k = by_kind.setdefault(row["kind"], {"n": 0, "correct": 0, "flagged": 0})
        k["n"] += 1
        pred = max(range(3), key=lambda j: p[j])
        k["correct"] += int(pred == row["label"])
        k["flagged"] += int(p[2] >= tau["contradict"])
    r["by_kind"] = {k: {"n": v["n"], "accuracy": round(v["correct"] / v["n"], 4),
                        "flag_rate": round(v["flagged"] / v["n"], 4)} for k, v in sorted(by_kind.items())}
    out["test"]["verify_perturb_test"] = r
    for name, rws in (("medhallu_pqa_labeled", D.medhallu_test()), ("pubhealth_test", D.pubhealth("test"))):
        out["test"][name] = report(rws, run(rws))
    out["latency_ms_single_pair_cpu"] = model.manifest.get("latency_ms_single_pair_cpu")
    cal = OUT / "calibration.json"
    out["dev"] = {"calibration": json.loads(cal.read_text()) if cal.exists() else None,
                  "history": json.loads((OUT / "train_history.json").read_text()) if (OUT / "train_history.json").exists() else None}
    METRICS.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: {"at_threshold": v["at_threshold"], "three_way_macro_f1": v["three_way"]["macro_f1"]}
                      for k, v in out["test"].items()}, indent=1))


def _sm(l, T):
    sys.path.insert(0, str(ROOT))
    from app.models.nli import softmax

    return softmax(l, T)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--minutes", type=float, default=40)
    t.add_argument("--perturb", type=int, default=90000)
    t.add_argument("--medhallu", type=int, default=6000)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=3e-5)
    t.add_argument("--steps", type=int, default=0, help="planned total steps (schedule length)")
    t.add_argument("--eval-every", type=int, default=500)
    t.add_argument("--seed", type=int, default=7)
    c = sub.add_parser("calibrate")
    c.add_argument("--max-false-flag", type=float, default=0.01)
    c.add_argument("--min-threshold", type=float, default=0.5)
    c.add_argument("--neutral-threshold", type=float, default=1.01)
    te = sub.add_parser("test")
    te.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    {"train": train, "calibrate": calibrate, "test": test}[args.cmd](args)


if __name__ == "__main__":
    main()
