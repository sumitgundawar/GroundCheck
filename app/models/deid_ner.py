"""gc-deid-ner: optional token classifier that finds names, dates, addresses, identifiers, phones and e-mails.

Spans from here can only be added to what the rules already redact (see app/deid.py _resolve and
models.base.add_only). Without weights, onnxruntime or tokenizers, spans() returns nothing and the app is unchanged."""

from __future__ import annotations

import logging
import re
from typing import Callable

from . import base

log = logging.getLogger("groundcheck.models")

NAME = "deid_ner"
KINDS = ["NAME", "DATE", "ADDRESS", "ID", "PHONE", "EMAIL"]
LABELS = ["O"] + [f"{p}-{k}" for k in KINDS for p in "BI"]
WINDOW, STRIDE = 128, 32
DEFAULT_MIN_CONF = 0.6

Backend = Callable[[str], list[tuple[int, int, str, float]]]
_backend: Backend | None = None
_runtime: dict = {}


_JOIN = "-/.+@_"
_LOOSE = {"DATE", "ID", "PHONE", "EMAIL"}


def expand(text: str, a: int, b: int, kind: str) -> tuple[int, int]:
    """Grow a span to whole words: a sub-word piece such as 'ao' of 'Rao' must not leave a letter behind."""
    n = len(text)
    while a > 0 and (text[a - 1].isalnum() or (kind in _LOOSE and text[a - 1] in _JOIN and a > 1
                                                and text[a - 2].isalnum() and text[a].isalnum())):
        a -= 1
    while b < n and (text[b].isalnum() or (kind in _LOOSE and text[b] in _JOIN and b + 1 < n
                                           and text[b + 1].isalnum() and text[b - 1].isalnum())):
        b += 1
    return a, b


def _valid(kind: str, span: str) -> bool:
    """Cheap sanity checks. A city name alone is left to the rules: an address here needs a number."""
    if kind == "EMAIL":
        return "@" in span
    if kind == "PHONE":
        return sum(c.isdigit() for c in span) >= 6
    if kind == "ADDRESS":
        return any(c.isdigit() for c in span)
    return True


def trim_name(text: str, a: int, b: int) -> tuple[int, int] | None:
    """Drop lower-case words at the edges of a name ('mum Aoife' -> 'Aoife'); None when nothing capitalised is left."""
    words = [(m.start() + a, m.end() + a) for m in re.finditer(r"\S+", text[a:b])]
    while words and not text[words[0][0]].isupper():
        words.pop(0)
    while words and not text[words[-1][0]].isupper():
        words.pop()
    return (words[0][0], words[-1][1]) if words else None


def set_backend(fn: Backend | None) -> None:
    """Replace the model (tests). None restores the loaded model."""
    global _backend
    _backend = fn


def reset() -> None:
    _runtime.clear()
    set_backend(None)


def _decode(offsets, ids, conf, text):
    spans, cur = [], None
    for (a, b), lid, c in zip(offsets, ids, conf):
        if a == b:
            continue
        lab = LABELS[lid]
        if lab == "O":
            if cur:
                spans.append(cur)
            cur = None
            continue
        pre, kind = lab.split("-", 1)
        if cur and cur[2] == kind and pre == "I":
            cur[1] = b
            cur[3].append(c)
        else:
            if cur:
                spans.append(cur)
            cur = [a, b, kind, [c]]
    if cur:
        spans.append(cur)
    out = []
    for a, b, kind, cs in spans:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            out.append((a, b, kind, sum(cs) / len(cs)))
    return out


def _onnx_backend(model: base.LoadedModel) -> Backend | None:
    try:
        import numpy as np
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(str(model.path / "tokenizer.json"))
        tok.no_truncation()
        tok.no_padding()
        names = {i.name for i in model.session.get_inputs()}
    except Exception as exc:  # noqa: BLE001
        log.warning("deid_ner: cannot prepare tokenizer (%s)", type(exc).__name__)
        return None

    def run(text: str):
        enc = tok.encode(text)
        ids, offs = enc.ids, enc.offsets
        n = len(ids)
        all_lab, all_conf = [0] * n, [0.0] * n
        start = 0
        while start < n:
            end = min(n, start + WINDOW)
            chunk = np.array([ids[start:end]], dtype=np.int64)
            feeds = {"input_ids": chunk}
            if "attention_mask" in names:
                feeds["attention_mask"] = np.ones_like(chunk)
            logits = model.run(feeds)[0][0]
            e = np.exp(logits - logits.max(-1, keepdims=True))
            p = e / e.sum(-1, keepdims=True)
            lab, conf = p.argmax(-1), p.max(-1)
            lo = 0 if start == 0 else STRIDE // 2
            for k in range(lo, end - start):
                all_lab[start + k], all_conf[start + k] = int(lab[k]), float(conf[k])
            if end == n:
                break
            start = end - STRIDE
        return _decode(offs, all_lab, all_conf, text)

    return run


def _get_backend() -> tuple[str, Backend | None]:
    if _backend is not None:
        m = base.mode(NAME)
        return (m, _backend) if m != "off" else ("off", None)
    mode, model = base.active(NAME)
    if mode == "off":
        return "off", None
    if model is None:
        return "off", None
    if "fn" not in _runtime:
        _runtime["fn"] = _onnx_backend(model)
        _runtime["min_conf"] = float(model.manifest.get("min_confidence", DEFAULT_MIN_CONF))
    return (mode, _runtime["fn"]) if _runtime["fn"] else ("off", None)


def min_confidence() -> float:
    return float(_runtime.get("min_conf", DEFAULT_MIN_CONF))


def spans(text: str) -> tuple[str, list[tuple[int, int, str, float]]]:
    """(mode, spans). Spans are (start, end, kind, confidence) with kind in KINDS; never raises."""
    mode, fn = _get_backend()
    if fn is None or not text:
        return "off", []
    try:
        hits = fn(text)
    except Exception as exc:  # noqa: BLE001
        log.warning("deid_ner failed (%s); continuing with the rules", type(exc).__name__)
        return "off", []
    floor = min_confidence()
    out = []
    for a, b, k, c in hits:
        if k in KINDS and 0 <= a < b <= len(text) and c >= floor and _valid(k, text[int(a):int(b)]):
            a2, b2 = expand(text, int(a), int(b), k)
            if k == "NAME":
                t = trim_name(text, a2, b2)
                if t is None:
                    continue
                a2, b2 = t
            out.append((a2, b2, k, float(c)))
    return mode, out
