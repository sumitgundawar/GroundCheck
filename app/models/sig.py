"""gc-sig: tags dose, unit, frequency, route, duration and maximum in a regimen text.

The tagger can only make a proposal check stricter. When it finds a mention that the rule extractor did not consume,
the matching part of the proposal becomes unverifiable; it never supplies a value and never lifts anything. Without
onnxruntime, tokenizers or weights every function returns None and nothing changes."""

from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

from . import base

NAME = "sig"
FIELDS = ("DOSE", "UNIT", "FREQ", "ROUTE", "DUR", "MAX")
CLASSES = ("O",) + FIELDS
DIMENSION = {"DOSE": "dose", "UNIT": "dose", "FREQ": "frequency", "ROUTE": "route", "DUR": "duration", "MAX": "max_daily"}
MAX_LEN = 160
DEFAULT_TAU = 1.01
CODE = "sig_missed_mention"
log = logging.getLogger("groundcheck.models.sig")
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
    v = (manifest.get("thresholds") or {}).get("span")
    if isinstance(v, (int, float)):
        tau = float(v)
    try:
        tau = float(os.environ["GC_SIG_TAU"])
    except (KeyError, ValueError):
        pass
    return tau


def softmax(row) -> tuple[float, ...]:
    import math

    m = max(row)
    e = [math.exp(x - m) for x in row]
    s = sum(e)
    return tuple(x / s for x in e)


def decode(text: str, offsets, probs, tau: float) -> list[tuple[int, int, str]]:
    """Spans (start, end, field). A token takes the best field when its probability reaches tau; neighbours with the
    same field and only whitespace between them join."""
    spans: list[list] = []
    for (a, b), p in zip(offsets, probs):
        if b <= a:
            continue
        best = max(range(1, len(CLASSES)), key=lambda i: p[i])
        if p[best] < tau:
            continue
        f = CLASSES[best]
        if spans and spans[-1][2] == f and not text[spans[-1][1]:a].strip():
            spans[-1][1] = b
        else:
            spans.append([a, b, f])
    return [(a, b, f) for a, b, f in spans if _on_word_edges(text, a, b)]


def _on_word_edges(text: str, a: int, b: int) -> bool:
    """A span that starts or ends inside a word (a piece of an unfamiliar drug name) is dropped."""
    if a > 0 and text[a - 1].isalpha() and text[a].isalpha():
        return False
    return not (b < len(text) and text[b - 1].isalpha() and text[b].isalpha())


def probs_batch(texts: list[str]):
    """(offsets, probabilities) per text, or None when the model is not in use."""
    mode, model = base.active(NAME)
    if mode == "off" or model is None or not texts:
        return None
    try:
        import numpy as np

        enc = _tokenizer(model).encode_batch(list(texts))
        feeds = {"input_ids": np.array([e.ids for e in enc], dtype="int64"),
                 "attention_mask": np.array([e.attention_mask for e in enc], dtype="int64")}
        logits = model.run(feeds)[0]
        out = []
        for e, rows in zip(enc, logits):
            n = sum(e.attention_mask)
            out.append((list(e.offsets[:n]), [softmax(r) for r in rows[:n]]))
        return out
    except Exception as exc:  # a broken runtime must never break the check
        log.warning("gc-sig failed (%s); running without it", type(exc).__name__)
        return None


@lru_cache(maxsize=2048)
def _cached(text: str, model_id: int, tau: float):
    out = probs_batch([text])
    if not out:
        return None
    return tuple(decode(text, out[0][0], out[0][1], tau))


def tag(text: str) -> list[tuple[int, int, str]] | None:
    mode, model = base.active(NAME)
    if mode == "off" or model is None:
        return None
    res = _cached(text, id(model), threshold(model.manifest))
    return list(res) if res is not None else None


def missed(text: str, prepared: str, residual: str, spans) -> list[tuple[str, str]]:
    """(dimension, reason) for each tagged mention that the rules did not consume. `prepared` is the text the rules
    saw and `residual` what was left after they blanked what they read. When the two cannot be aligned with the text,
    a mention counts as missed only when the rules found nothing at all in that dimension (the caller passes
    prepared=None)."""
    out: list[tuple[str, str]] = []
    aligned = prepared is not None and len(prepared) == len(text) == len(residual)
    for a, b, f in spans:
        idx = [i for i in range(a, min(b, len(text))) if not text[i].isspace()]
        if not idx:
            continue
        if aligned:
            used = sum(1 for i in idx if residual[i] != prepared[i])
            left = [i for i in idx if residual[i] == prepared[i]]
            if used * 2 >= len(idx) or (used and not any(text[i].isdigit() for i in left)):
                continue
        dim = DIMENSION[f]
        reason = f"'{text[a:b].strip()}' looks like a {dim.replace('_', ' ')} that could not be read with certainty"
        if (dim, reason) not in out:
            out.append((dim, reason))
    return out


def hint(text: str, prepared, residual, present: dict[str, bool], skip=()) -> list[tuple[str, str]]:
    """Dimensions to flag as unverifiable. Empty when the model is off, unavailable, or finds nothing the rules
    missed. `present` says which dimensions the rules found anything in (used only when the text cannot be aligned)."""
    mode, model = base.active(NAME)
    if mode == "off" or model is None:
        return []
    spans = tag(text)
    if not spans:
        return []
    if prepared is None or len(prepared) != len(text):
        found = [(DIMENSION[f], f"'{text[a:b].strip()}' looks like a {DIMENSION[f].replace('_', ' ')} that could not be "
                                f"read with certainty") for a, b, f in spans if not present.get(DIMENSION[f])]
    else:
        found = missed(text, prepared, residual, spans)
    found = [x for x in found if x[0] not in skip]
    if not found:
        return []
    status, changed = base.apply_veto("supported", base.ModelVeto(NAME, "review", CODE, 1.0, {"dimensions": [d for d, _ in found]}), NAME)
    return found if changed else []
