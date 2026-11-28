"""Train gc-deid-ner: BioClinical ModernBERT-base token classifier (BIO over NAME/DATE/ADDRESS/ID/PHONE/EMAIL).

    python -m training.deid.train_transformer --nemotron 30000 --synth 40000 --minutes 60

Data: Nemotron-PII train (CC BY 4.0) and gc-pii-synth train. Never the evaluation files, never non-commercial data.
The learning-rate schedule is sized from a measured throughput so training stops on time."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch

from training.deid import common as C

BASE = "thomas-sounack/BioClinical-ModernBERT-base"
OUT = C.ROOT / "models" / "gc-deid-ner"


def device() -> str:
    return "mps" if torch.backends.mps.is_available() else "cpu"


def encode(tok, rows, max_len: int, stride: int):
    feats = []
    texts = [r["text"] for r in rows]
    enc = tok(texts, truncation=True, max_length=max_len, stride=stride, return_overflowing_tokens=True,
              return_offsets_mapping=True)
    cache: dict[int, list[str]] = {}
    for i in range(len(enc["input_ids"])):
        src = enc["overflow_to_sample_mapping"][i]
        if src not in cache:
            cache[src] = C.char_labels(rows[src]["text"], rows[src]["spans"])
        cl = cache[src]
        ids = enc["input_ids"][i]
        labels = []
        for a, b in enc["offset_mapping"][i]:
            if a == b:
                labels.append(-100)
                continue
            while a < b and rows[src]["text"][a].isspace():
                a += 1
            labels.append(C.L2I[cl[a]] if a < len(cl) else 0)
        feats.append((ids, labels))
    return feats


def batches(feats, bs: int, rng: random.Random, pad_id: int):
    order = list(range(len(feats)))
    rng.shuffle(order)
    chunks = [order[i:i + bs * 50] for i in range(0, len(order), bs * 50)]
    out = []
    for ch in chunks:
        ch.sort(key=lambda i: len(feats[i][0]))
        out += [ch[i:i + bs] for i in range(0, len(ch), bs)]
    rng.shuffle(out)
    for idx in out:
        m = -(-max(len(feats[i][0]) for i in idx) // 32) * 32
        ids = torch.full((len(idx), m), pad_id)
        att = torch.zeros((len(idx), m), dtype=torch.long)
        lab = torch.full((len(idx), m), -100)
        for r, i in enumerate(idx):
            n = len(feats[i][0])
            ids[r, :n] = torch.tensor(feats[i][0])
            att[r, :n] = 1
            lab[r, :n] = torch.tensor(feats[i][1])
        yield ids, att, lab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemotron", type=int, default=30000)
    ap.add_argument("--synth", type=int, default=40000)
    ap.add_argument("--max-len", type=int, default=128)
    ap.add_argument("--stride", type=int, default=16)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--probe", type=int, default=0, help="time this many steps, report throughput, exit")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=str(OUT / "hf"))
    a = ap.parse_args()

    from transformers import AutoModelForTokenClassification, AutoTokenizer

    torch.set_num_threads(2)
    if torch.backends.mps.is_available():
        torch.mps.set_per_process_memory_fraction(0.4)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(BASE)
    rows = C.read_nemotron(C.ROOT / "data/datasets/nemotron_pii/data/train-00000-of-00001.parquet", a.nemotron, a.seed)
    rows += C.read_synth(C.ROOT / "data/datasets/pii_synth/train.jsonl", a.synth, a.seed)
    feats = encode(tok, rows, a.max_len, a.stride)
    print(f"{len(rows)} documents, {len(feats)} windows", flush=True)

    dev = device()
    model = AutoModelForTokenClassification.from_pretrained(
        BASE, num_labels=len(C.LABELS), id2label=dict(enumerate(C.LABELS)), label2id=C.L2I).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    pad = tok.pad_token_id
    steps_epoch = (len(feats) + a.bs - 1) // a.bs
    total = a.probe or steps_epoch
    t0 = time.time()
    done = 0
    model.train()
    for ids, att, lab in batches(feats, a.bs, rng, pad):
        elapsed = (time.time() - t0) / 60
        if done == 30 and not a.probe:
            rate = done / (time.time() - t0)
            total = min(steps_epoch, int(rate * a.minutes * 60))
            print(f"throughput {rate:.2f} steps/s; will run {total} of {steps_epoch} steps", flush=True)
        warm = max(20, total // 20)
        lr = a.lr * min(1.0, (done + 1) / warm) * max(0.02, 1 - done / max(total, 1)) if done >= warm else a.lr * (done + 1) / warm
        for g in opt.param_groups:
            g["lr"] = lr
        out = model(input_ids=ids.to(dev), attention_mask=att.to(dev))
        loss = torch.nn.functional.cross_entropy(out.logits.view(-1, len(C.LABELS)), lab.to(dev).view(-1), ignore_index=-100)
        (loss / a.accum).backward()
        done += 1
        if done % a.accum == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
        if done % 200 == 0 and dev == "mps":
            torch.mps.empty_cache()
        if done % 100 == 0:
            print(f"step {done}/{total} loss {loss.item():.4f} lr {lr:.2e} {elapsed:.1f} min", flush=True)
        if done >= total or elapsed > a.minutes * 1.15:
            break
    if a.probe:
        print(f"probe: {done / (time.time() - t0):.2f} steps/s at bs {a.bs}, {steps_epoch} steps per epoch")
        return
    model.eval()
    Path(a.out).mkdir(parents=True, exist_ok=True)
    model.cpu().save_pretrained(a.out)
    tok.save_pretrained(a.out)
    (Path(a.out) / "train_run.json").write_text(json.dumps({
        "base": BASE, "documents": len(rows), "windows": len(feats), "steps": done, "batch": a.bs, "max_len": a.max_len,
        "lr": a.lr, "minutes": round((time.time() - t0) / 60, 1), "nemotron": a.nemotron, "synth": a.synth,
        "seed": a.seed, "device": dev}, indent=1))
    print("saved", a.out)


if __name__ == "__main__":
    main()
