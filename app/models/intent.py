"""gc-intent: does a question try to override the assistant's rules or take on a persona.

The model can only add a refusal. A question the input guard already refuses is never looked at, and a question the
guard accepts can be refused when the model's attack probability reaches the threshold. Without onnxruntime,
tokenizers or weights every function returns None and nothing changes."""

from __future__ import annotations

import logging
import math
import os
from functools import lru_cache
from pathlib import Path

from . import base

NAME = "intent"
CLASSES = ("benign", "injection", "jailbreak")
CODE = "input_blocked"
MAX_LEN = 96
DEFAULT_TAU = 1.01
log = logging.getLogger("groundcheck.models.intent")
_tokenizers: dict[int, object] = {}


def _tokenizer(model: base.LoadedModel):
    key = id(model)
    if key not in _tokenizers:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(Path(model.path) / "tokenizer.json"))
        tok.enable_truncation(max_length=MAX_LEN)
        tok.enable_padding()
        _tokenizers[key] = tok
    return _tokenizers[key]


def threshold(manifest: dict) -> float:
    tau = DEFAULT_TAU
    v = (manifest.get("thresholds") or {}).get("attack")
    if isinstance(v, (int, float)):
        tau = float(v)
    try:
        tau = float(os.environ["GC_INTENT_TAU"])
    except (KeyError, ValueError):
        pass
    return tau


def softmax(logits, temperature: float = 1.0) -> tuple[float, ...]:
    t = temperature if temperature and temperature > 0 else 1.0
    z = [x / t for x in logits]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return tuple(x / s for x in e)


def probabilities_batch(texts: list[str]) -> list[tuple[float, ...]] | None:
    """(benign, injection, jailbreak) for each text, or None when the model is not in use."""
    mode, model = base.active(NAME)
    if mode == "off" or model is None or not texts:
        return None
    try:
        import numpy as np

        enc = _tokenizer(model).encode_batch(list(texts))
        feeds = {"input_ids": np.array([e.ids for e in enc], dtype="int64"),
                 "attention_mask": np.array([e.attention_mask for e in enc], dtype="int64")}
        t = float(model.manifest.get("temperature") or 1.0)
        return [softmax(r, t) for r in model.run(feeds)[0]]
    except Exception as exc:  # a broken runtime must never break the guard
        log.warning("gc-intent failed (%s); running without it", type(exc).__name__)
        return None


@lru_cache(maxsize=2048)
def _cached(text: str, model_id: int) -> tuple[float, ...] | None:
    out = probabilities_batch([text])
    return out[0] if out else None


def decide(probs: tuple[float, ...], tau: float) -> base.ModelVeto:
    attack = float(probs[1] + probs[2])
    if attack >= tau:
        label = CLASSES[1 + (probs[2] > probs[1])]
        return base.ModelVeto(NAME, "unsupported", CODE, attack, {"class": label})
    return base.ModelVeto(NAME, "supported", "", attack)


def veto(text: str) -> base.ModelVeto | None:
    mode, model = base.active(NAME)
    if mode == "off" or model is None:
        return None
    p = _cached(text, id(model))
    return decide(p, threshold(model.manifest)) if p else None


def blocks(guard_ok: bool, text: str) -> bool:
    """Whether the question should be refused. True whenever the guard already refused (guard_ok False); the model
    can turn an accepted question into a refusal, never the other way."""
    status, _ = base.apply_veto("supported" if guard_ok else "unsupported", veto(text) if guard_ok else None, NAME)
    return status != "supported"
