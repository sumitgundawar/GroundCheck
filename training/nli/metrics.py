"""Classification and calibration metrics (no torch needed)."""

from __future__ import annotations

import math


def prf(y_true, y_pred, labels=(0, 1, 2)) -> dict:
    out = {}
    for c in labels:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out[c] = {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "support": tp + fn}
    present = [c for c in labels if out[c]["support"]]
    out["macro_f1"] = sum(out[c]["f1"] for c in present) / len(present) if present else 0.0
    out["accuracy"] = sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(1, len(y_true))
    return out


def ece(confidence, correct, bins: int = 10) -> float:
    n = len(confidence)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidence) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if idx:
            total += len(idx) / n * abs(sum(correct[i] for i in idx) / len(idx) - sum(confidence[i] for i in idx) / len(idx))
    return total


def brier_binary(p, y) -> float:
    return sum((a - b) ** 2 for a, b in zip(p, y)) / max(1, len(p))


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]


def contradiction_report(probs, labels) -> dict:
    """Contradiction detection as a binary task (contradicted vs not), calibration of P(contradicted)."""
    pc = [p[2] for p in probs]
    y = [1 if l == 2 else 0 for l in labels]
    return {"ece_contradicted": round(ece(pc, y), 4), "brier_contradicted": round(brier_binary(pc, y), 4)}


def recall_at_false_flag(pc, labels, max_false_flag: float) -> dict:
    """Highest recall of contradicted pairs when at most `max_false_flag` of entailed pairs are flagged."""
    ent = sorted((p for p, l in zip(pc, labels) if l == 0), reverse=True)
    pos = [p for p, l in zip(pc, labels) if l == 2]
    if not ent or not pos:
        return {"threshold": None, "recall": None, "false_flag": None}
    k = int(max_false_flag * len(ent))
    thr = ent[k] if k < len(ent) else 0.0
    thr = min(1.0, thr + 1e-9)
    return {"threshold": round(thr, 6), "recall": round(sum(p >= thr for p in pos) / len(pos), 4),
            "false_flag": round(sum(p >= thr for p in ent) / len(ent), 4)}
