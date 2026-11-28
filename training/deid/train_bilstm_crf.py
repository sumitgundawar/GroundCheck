"""BiLSTM-CRF baseline (word + char-CNN embeddings, trained from scratch, ~5M parameters).

    python -m training.deid.train_bilstm_crf --minutes 20

Same tier-A data as the transformer. Also the low-latency comparison point."""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
from torchcrf import CRF

from training.deid import common as C

TOKEN = re.compile(r"\w+|[^\w\s]", re.UNICODE)
OUT = C.ROOT / "models" / "gc-deid-bilstm"
WIN = 60


def tokenize(text: str):
    return [(m.start(), m.end()) for m in TOKEN.finditer(text)]


def shape(w: str) -> str:
    return re.sub(r"[a-z]+", "a", re.sub(r"[A-Z]+", "A", re.sub(r"\d+", "0", w)))[:6]


class Net(nn.Module):
    def __init__(self, nw, nc, wd=100, cd=30, hid=128):
        super().__init__()
        self.w = nn.Embedding(nw, wd, padding_idx=0)
        self.c = nn.Embedding(nc, cd, padding_idx=0)
        self.cnn = nn.Conv1d(cd, 50, 3, padding=1)
        self.lstm = nn.LSTM(wd + 50, hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(2 * hid, len(C.LABELS))
        self.crf = CRF(len(C.LABELS), batch_first=True)

    def emissions(self, w, ch):
        b, n, l = ch.shape
        ce = self.c(ch.view(b * n, l)).transpose(1, 2)
        ce = torch.relu(self.cnn(ce)).max(2).values.view(b, n, -1)
        h, _ = self.lstm(self.drop(torch.cat([self.w(w), ce], -1)))
        return self.out(self.drop(h))


class Vocab:
    def __init__(self, words: dict | None = None, chars: dict | None = None):
        self.words = words or {"<pad>": 0, "<unk>": 1}
        self.chars = chars or {"<pad>": 0, "<unk>": 1}

    def enc(self, text, toks):
        ws, cs = [], []
        for a, b in toks:
            w = text[a:b]
            key = w.lower() if not w.isdigit() else shape(w)
            ws.append(self.words.get(key, 1))
            cs.append([self.chars.get(c, 1) for c in w[:20]])
        return ws, cs


def windows(rows, vocab, train=True):
    out = []
    for r in rows:
        text = r["text"]
        toks = tokenize(text)
        cl = C.char_labels(text, r["spans"])
        labs = [C.L2I[cl[a]] for a, _ in toks]
        ws, cs = vocab.enc(text, toks)
        for i in range(0, max(len(toks), 1), WIN):
            if toks[i:i + WIN]:
                out.append((ws[i:i + WIN], cs[i:i + WIN], labs[i:i + WIN]))
    return out


def pad(batch):
    n = max(len(b[0]) for b in batch)
    l = max((len(c) for b in batch for c in b[1]), default=1)
    w = torch.zeros(len(batch), n, dtype=torch.long)
    ch = torch.zeros(len(batch), n, l, dtype=torch.long)
    y = torch.zeros(len(batch), n, dtype=torch.long)
    m = torch.zeros(len(batch), n, dtype=torch.bool)
    for i, (ws, cs, ls) in enumerate(batch):
        k = len(ws)
        w[i, :k] = torch.tensor(ws)
        y[i, :k] = torch.tensor(ls)
        m[i, :k] = True
        for j, c in enumerate(cs):
            ch[i, j, :len(c)] = torch.tensor(c)
    return w, ch, y, m


def predict(net, vocab, text, dev="cpu"):
    toks = tokenize(text)
    if not toks:
        return []
    ws, cs = vocab.enc(text, toks)
    paths = []
    net.eval()
    with torch.no_grad():
        for i in range(0, len(toks), WIN):
            w, ch, _, m = pad([(ws[i:i + WIN], cs[i:i + WIN], [0] * len(ws[i:i + WIN]))])
            paths += net.crf.decode(net.emissions(w.to(dev), ch.to(dev)), mask=m.to(dev))[0]
    return C.decode(toks, paths, text)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nemotron", type=int, default=30000)
    ap.add_argument("--synth", type=int, default=40000)
    ap.add_argument("--minutes", type=float, default=20)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    rows = C.read_nemotron(C.ROOT / "data/datasets/nemotron_pii/data/train-00000-of-00001.parquet", a.nemotron, a.seed)
    rows += C.read_synth(C.ROOT / "data/datasets/pii_synth/train.jsonl", a.synth, a.seed)
    wc, cc = Counter(), Counter()
    for r in rows:
        for s, e in tokenize(r["text"]):
            w = r["text"][s:e]
            wc[w.lower() if not w.isdigit() else shape(w)] += 1
            cc.update(w[:20])
    vocab = Vocab()
    for w, n in wc.most_common(40000):
        if n >= 2:
            vocab.words[w] = len(vocab.words)
    for c, n in cc.items():
        if n >= 3:
            vocab.chars[c] = len(vocab.chars)
    data = windows(rows, vocab)
    net = Net(len(vocab.words), len(vocab.chars))
    print(f"{sum(p.numel() for p in net.parameters()) / 1e6:.2f}M params, {len(data)} windows", flush=True)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    t0 = time.time()
    step = 0
    for ep in range(a.epochs):
        data.sort(key=lambda d: len(d[0]))
        bl = [data[i:i + a.bs] for i in range(0, len(data), a.bs)]
        rng.shuffle(bl)
        net.train()
        for b in bl:
            w, ch, y, m = pad(b)
            loss = -net.crf(net.emissions(w, ch), y, mask=m, reduction="mean")
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            step += 1
            if step % 100 == 0:
                print(f"ep {ep} step {step} loss {loss.item():.3f} {(time.time() - t0) / 60:.1f} min", flush=True)
            if (time.time() - t0) / 60 > a.minutes:
                break
        if (time.time() - t0) / 60 > a.minutes:
            break
        for g in opt.param_groups:
            g["lr"] *= 0.5
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save({"state": net.state_dict(), "words": vocab.words, "chars": vocab.chars}, OUT / "model.pt")
    (OUT / "train_run.json").write_text(json.dumps({"steps": step, "windows": len(data), "minutes": round((time.time() - t0) / 60, 1),
                                                    "nemotron": a.nemotron, "synth": a.synth, "seed": a.seed}, indent=1))
    print("saved", OUT)


def load():
    ck = torch.load(OUT / "model.pt", map_location="cpu")
    net = Net(len(ck["words"]), len(ck["chars"]))
    net.load_state_dict(ck["state"])
    return net.eval(), Vocab(ck["words"], ck["chars"])


if __name__ == "__main__":
    main()
