"""gc-rerank: reorder retrieval candidates with a cross-encoder.

The model only changes the order of passages the retriever already found. Scores stay the original cosines, and the
retrieval gate uses the best cosine of the original top-k (RankedResults.gate_score), so reordering can never turn a
refusal into an answer. Without onnxruntime, tokenizers or weights every function returns its input unchanged."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path
from typing import Callable, Sequence

from . import base

NAME = "rerank"
MAX_LEN = 192
DEFAULT_POOL = 12
log = logging.getLogger("groundcheck.models.rerank")
_tokenizers: dict[int, object] = {}


class RankedResults(list):
    """Candidates in reranked order. gate_score is the best cosine of the original (un-reranked) top-k."""

    gate_score: float = 0.0


def pool_size(manifest: dict | None = None) -> int:
    try:
        return max(1, int(os.environ["GC_RERANK_POOL"]))
    except (KeyError, ValueError):
        pass
    v = (manifest or {}).get("pool")
    return int(v) if isinstance(v, int) and v > 0 else DEFAULT_POOL


def _tokenizer(model: base.LoadedModel):
    key = id(model)
    if key not in _tokenizers:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(Path(model.path) / "tokenizer.json"))
        tok.enable_truncation(max_length=int(model.manifest.get("max_len") or MAX_LEN))
        tok.enable_padding()
        _tokenizers[key] = tok
    return _tokenizers[key]


def score_pairs(query: str, passages: Sequence[str]) -> list[float] | None:
    """Relevance score per passage, or None when the model is not in use."""
    mode, model = base.active(NAME)
    if mode == "off" or model is None or not passages:
        return None
    try:
        import numpy as np

        enc = _tokenizer(model).encode_batch([(query, p) for p in passages])
        feeds = {"input_ids": np.array([e.ids for e in enc], dtype="int64"),
                 "attention_mask": np.array([e.attention_mask for e in enc], dtype="int64"),
                 "token_type_ids": np.array([e.type_ids for e in enc], dtype="int64")}
        out = model.run(feeds)[0]
        return [float(x) for x in out.reshape(len(passages), -1)[:, 0]]
    except Exception as exc:  # a broken runtime must never break retrieval
        log.warning("gc-rerank failed (%s); running without it", type(exc).__name__)
        return None


@lru_cache(maxsize=2048)
def _cached(query: str, ids: tuple, texts: tuple, model_id: int) -> tuple | None:
    s = score_pairs(query, texts)
    return tuple(s) if s else None


def reorder(pool: Sequence[tuple[dict, float]], scores: Sequence[float], k: int) -> list[tuple[dict, float]]:
    """The k best of the pool by model score; ties keep the retriever's order. Records and cosines are untouched."""
    if len(scores) != len(pool):
        raise ValueError("one score per candidate")
    order = sorted(range(len(pool)), key=lambda i: (-float(scores[i]), i))
    return [pool[i] for i in order[:k]]


def invariants_hold(original: Sequence[tuple[dict, float]], pool: Sequence[tuple[dict, float]],
                    out: Sequence[tuple[dict, float]], k: int) -> bool:
    pool_scores = {r["id"]: s for r, s in pool}
    return (len(out) <= k and len({r["id"] for r, _ in out}) == len(out)
            and all(r["id"] in pool_scores and pool_scores[r["id"]] == s for r, s in out)
            and all(any(r["id"] == o["id"] and s == t for o, t in pool) for r, s in original))


def apply(query: str, results: list[tuple[dict, float]],
          fetch_pool: Callable[[int], list[tuple[dict, float]]], k: int) -> list[tuple[dict, float]]:
    """Reordered results in enforce mode, the original list otherwise (shadow logs the difference)."""
    mode, model = base.active(NAME)
    if mode == "off" or model is None or len(results) < 1:
        return results
    try:
        pool = fetch_pool(max(k, pool_size(model.manifest)))
        if len(pool) < 2:
            return results
        key = tuple(r["id"] for r, _ in pool)
        scores = _cached(query, key, tuple(r["text"] for r, _ in pool), id(model))
        if scores is None:
            return results
        out = reorder(pool, scores, k)
        if not invariants_hold(results, pool, out, k):
            return results
    except Exception as exc:
        log.warning("gc-rerank skipped (%s)", type(exc).__name__)
        return results
    if mode == "shadow":
        if [r["id"] for r, _ in out] != [r["id"] for r, _ in results]:
            rec = {"model": NAME, "rule": results[0][0]["id"], "would_be": out[0][0]["id"], "code": "reordered",
                   "score": round(float(scores[0]), 4)}
            base._shadow.append(rec)
            log.info("model shadow: %s", rec)
        return results
    ranked = RankedResults(out)
    ranked.gate_score = max((s for _, s in results), default=0.0)
    return ranked
