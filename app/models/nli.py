"""gc-nli: does a source passage entail, contradict or say nothing about a claim.

The model can only make a verdict stricter. A claim the rules already fail is never looked at, and a claim the
rules pass can become "review" (the model finds it unrelated to the passage) or "unsupported" (the model finds it
contradicted). Without onnxruntime, tokenizers or weights every function returns None and nothing changes."""

from __future__ import annotations

import logging
import math
import os
from functools import lru_cache
from pathlib import Path

from . import base

NAME = "nli"
LABELS = ("entailed", "neutral", "contradicted")
CODE_CONTRADICTED = "claim_contradicted_model"
MAX_LEN = 256
DEFAULT_THRESHOLDS = {"contradict": 0.95, "neutral": 1.01}
log = logging.getLogger("groundcheck.models.nli")
_tokenizers: dict[int, object] = {}


def _tokenizer(model: base.LoadedModel):
    key = id(model)
    if key not in _tokenizers:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(Path(model.path) / "tokenizer.json"))
        tok.enable_truncation(max_length=MAX_LEN, strategy="longest_first")
        tok.enable_padding()
        _tokenizers[key] = tok
    return _tokenizers[key]


def thresholds(manifest: dict) -> dict:
    out = dict(DEFAULT_THRESHOLDS)
    for k, v in (manifest.get("thresholds") or {}).items():
        if k in out and isinstance(v, (int, float)):
            out[k] = float(v)
    for key, env in (("contradict", "GC_NLI_TAU_CONTRADICT"), ("neutral", "GC_NLI_TAU_NEUTRAL")):
        try:
            out[key] = float(os.environ[env])
        except (KeyError, ValueError):
            pass
    return out


def softmax(logits, temperature: float = 1.0) -> tuple[float, float, float]:
    t = temperature if temperature and temperature > 0 else 1.0
    z = [x / t for x in logits]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return tuple(x / s for x in e)  # type: ignore[return-value]


def _logits(model: base.LoadedModel, pairs: list[tuple[str, str]]):
    import numpy as np

    enc = _tokenizer(model).encode_batch([(p, c) for p, c in pairs])
    ids = np.array([e.ids for e in enc], dtype="int64")
    mask = np.array([e.attention_mask for e in enc], dtype="int64")
    return model.run({"input_ids": ids, "attention_mask": mask})[0]


def probabilities_batch(pairs: list[tuple[str, str]]) -> list[tuple[float, float, float]] | None:
    """(entailed, neutral, contradicted) for each (premise, claim), or None when the model is not in use."""
    mode, model = base.active(NAME)
    if mode == "off" or model is None or not pairs:
        return None
    try:
        t = float(model.manifest.get("temperature") or 1.0)
        return [softmax(row, t) for row in _logits(model, pairs)]
    except Exception as exc:  # a broken runtime must never break verification
        log.warning("gc-nli failed (%s); running without it", type(exc).__name__)
        return None


@lru_cache(maxsize=4096)
def _cached(premise: str, claim: str, model_id: int) -> tuple[float, float, float] | None:
    out = probabilities_batch([(premise, claim)])
    return out[0] if out else None


def probabilities(premise: str, claim: str) -> tuple[float, float, float] | None:
    mode, model = base.active(NAME)
    if mode == "off" or model is None:
        return None
    return _cached(premise, claim, id(model))


def decide(probs: tuple[float, float, float], tau: dict) -> base.ModelVeto:
    ent, neu, con = probs
    if con >= tau["contradict"]:
        return base.ModelVeto(NAME, "unsupported", CODE_CONTRADICTED, con, {"probs": [round(x, 4) for x in probs]})
    if neu >= tau["neutral"]:
        return base.ModelVeto(NAME, "review", "claim_unverified", neu, {"probs": [round(x, 4) for x in probs]})
    return base.ModelVeto(NAME, "supported", "", ent, {"probs": [round(x, 4) for x in probs]})


def veto(premise: str, claim: str) -> base.ModelVeto | None:
    mode, model = base.active(NAME)
    if mode == "off" or model is None:
        return None
    p = probabilities(premise, claim)
    return decide(p, thresholds(model.manifest)) if p else None


def judge(rule_status: str, premise: str, claim: str) -> tuple[str, str, bool]:
    """(final status, code the model adds or '', whether the model changed the status). A status the rules have
    already made unsupported is returned untouched without running the model."""
    if rule_status == "unsupported":
        return rule_status, "", False
    v = veto(premise, claim)
    final, changed = base.apply_veto(rule_status, v, NAME)
    return final, (v.code if changed and v else ""), changed
