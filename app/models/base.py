"""Safety contract for trained models.

A model is wired in as final = deterministic verdict AND NOT model veto: the
result is the worse of the two on supported < review < unsupported, and for
de-identification the model's spans are added to the rule spans, never
subtracted. Models are off by default, optional, and the app never needs their
dependencies."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from .. import config

log = logging.getLogger("groundcheck.models")

VERDICT_ORDER = {"supported": 0, "review": 1, "unsupported": 2}
SHIPPABLE_TIERS = {"A"}
_SHADOW_MAX = 1000
_shadow: deque[dict] = deque(maxlen=_SHADOW_MAX)
_loaded: dict[str, "LoadedModel | None"] = {}
_reasons: dict[str, str] = {}
_lock = threading.Lock()


class ModelLicenceError(ValueError):
    pass


def worse(a: str, b: str, order: dict[str, int] | None = None) -> str:
    order = order or VERDICT_ORDER
    for v in (a, b):
        if v not in order:
            raise ValueError(f"unknown verdict {v!r}")
    return a if order[a] >= order[b] else b


@dataclass(frozen=True)
class ModelVeto:
    model: str
    status: str = "supported"
    code: str = ""
    score: float = 0.0
    detail: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.status not in VERDICT_ORDER:
            raise ValueError(f"unknown verdict {self.status!r}")

    @property
    def is_veto(self) -> bool:
        return self.status != "supported"


def mode(name: str) -> str:
    if name not in config.MODEL_NAMES:
        raise KeyError(f"unknown model {name!r}")
    return config.model_mode(name)


def apply_veto(rule_status: str, veto: ModelVeto | None, name: str | None = None,
               order: dict[str, int] | None = None) -> tuple[str, bool]:
    """Return (final status, whether the model changed it). Never more permissive than rule_status."""
    if rule_status not in (order or VERDICT_ORDER):
        raise ValueError(f"unknown verdict {rule_status!r}")
    if veto is None:
        return rule_status, False
    m = mode(name or veto.model)
    if m == "off":
        return rule_status, False
    final = worse(rule_status, veto.status, order)
    changed = final != rule_status
    if m == "shadow":
        if changed:
            _record_shadow(veto, rule_status, final)
        return rule_status, False
    return final, changed


def _record_shadow(veto: ModelVeto, rule_status: str, would_be: str) -> None:
    rec = {"model": veto.model, "rule": rule_status, "would_be": would_be, "code": veto.code,
           "score": round(float(veto.score), 4)}
    _shadow.append(rec)
    log.info("model shadow: %s", rec)


def shadow_records() -> list[dict]:
    return list(_shadow)


def union_spans(rule_spans: Iterable[Sequence], model_spans: Iterable[Sequence]) -> list[tuple]:
    """Every rule span is kept as is; model spans are added when they are new."""
    out = [tuple(s) for s in rule_spans]
    seen = set(out)
    for s in model_spans:
        t = tuple(s)
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


# --- Loading ---------------------------------------------------------------

@dataclass
class LoadedModel:
    name: str
    path: Path
    kind: str                 # onnx | torchscript
    manifest: dict
    session: Any = None

    def run(self, feeds: dict):
        if self.kind == "onnx":
            return self.session.run(None, feeds)
        return self.session(**feeds)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_manifest(manifest: dict, weights: Path) -> None:
    """Refuse a model whose manifest is incomplete, or that was trained on data that is not tier A."""
    data = manifest.get("training_data")
    if not isinstance(data, list) or not data:
        raise ModelLicenceError("manifest lists no training data")
    for d in data:
        if not isinstance(d, dict) or not d.get("name") or not d.get("licence"):
            raise ModelLicenceError("each training dataset needs a name and a licence")
        if d.get("tier") not in SHIPPABLE_TIERS:
            raise ModelLicenceError(f"training data {d.get('name')!r} is tier {d.get('tier')!r}, not A")
    if not manifest.get("licence"):
        raise ModelLicenceError("manifest has no model licence")
    expected = manifest.get("sha256")
    if not expected or expected != _sha256(weights):
        raise ModelLicenceError("weights do not match the manifest sha256")


def model_dir(name: str) -> Path:
    import os

    override = os.environ.get(f"GC_MODEL_{name.upper()}_PATH", "").strip()
    return Path(override) if override else config.ROOT_DIR / "models" / f"gc-{name.replace('_', '-')}"


def _load(name: str) -> LoadedModel | None:
    d = model_dir(name)
    onnx, ts = d / "model.onnx", d / "model.pt"
    weights = onnx if onnx.is_file() else ts if ts.is_file() else None
    if weights is None:
        _reasons[name] = "no weights found"
        return None
    try:
        manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ModelLicenceError("manifest is not an object")
        check_manifest(manifest, weights)
    except (OSError, ValueError) as exc:
        _reasons[name] = f"manifest refused: {exc}"
        return None
    try:
        if weights is onnx:
            import onnxruntime as ort

            import os

            opts = ort.SessionOptions()
            threads = os.environ.get("GC_ORT_THREADS", "").strip()
            if threads.isdigit() and int(threads) > 0:
                opts.intra_op_num_threads = int(threads)
            session = ort.InferenceSession(str(weights), sess_options=opts, providers=["CPUExecutionProvider"])
            kind = "onnx"
        else:
            import torch

            session = torch.jit.load(str(weights), map_location="cpu")
            session.eval()
            kind = "torchscript"
    except Exception as exc:  # missing optional dependency or a corrupt file: the app runs without the model
        _reasons[name] = f"cannot load: {type(exc).__name__}"
        return None
    return LoadedModel(name, d, kind, manifest, session)


def active(name: str) -> tuple[str, LoadedModel | None]:
    """The mode to use and the model. Anything that stops the model loading means off."""
    m = mode(name)
    if m == "off":
        return "off", None
    with _lock:
        if name not in _loaded:
            _loaded[name] = _load(name)
            if _loaded[name] is None:
                log.warning("model %s is %s but unavailable (%s); running without it", name, m, _reasons.get(name))
        model = _loaded[name]
    return (m, model) if model else ("off", None)


def unavailable_reason(name: str) -> str:
    return _reasons.get(name, "")


def reset() -> None:
    with _lock:
        _loaded.clear()
        _reasons.clear()
    _shadow.clear()


def add_only(base_spans: Iterable[Sequence], model_spans: Iterable[Sequence], min_len: int = 2) -> list[tuple]:
    """Pieces of the model spans (start, end, ...) that no base span covers. Adding these to the base spans can only
    grow the covered text; a base span is never shortened, split or replaced."""
    base = sorted((int(s[0]), int(s[1])) for s in base_spans)
    out: list[tuple] = []
    for m in model_spans:
        a, b = int(m[0]), int(m[1])
        pos = a
        for s, e in base:
            if e <= pos or s >= b:
                continue
            if s > pos and s - pos >= min_len:
                out.append((pos, s) + tuple(m[2:]))
            pos = max(pos, e)
            if pos >= b:
                break
        if b - pos >= min_len:
            out.append((pos, b) + tuple(m[2:]))
    return out
