"""Export the trained token classifier to ONNX (optionally int8) and write the licence manifest the loader checks.

    python -m training.deid.export --hf models/gc-deid-ner/hf --out models/gc-deid-ner --int8"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import date
from pathlib import Path

from training.deid import common as C

TRAINING_DATA = [
    {"name": "nvidia/Nemotron-PII (train split)", "licence": "CC-BY-4.0", "tier": "A",
     "source": "https://huggingface.co/datasets/nvidia/Nemotron-PII"},
    {"name": "gc-pii-synth (scripts/build_pii_synth.py, train seed)", "licence": "project-generated", "tier": "A",
     "source": "eval/ext_pii_regions.json held-out; train file in data/datasets/pii_synth"},
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest(weights: Path, min_confidence: float, extra: dict | None = None) -> dict:
    m = {
        "name": "gc-deid-ner", "version": "0.1.0", "created": date.today().isoformat(), "licence": "MIT",
        "base_model": {"name": "thomas-sounack/BioClinical-ModernBERT-base", "licence": "MIT",
                       "note": "pre-trained on PubMed/PMC and clinical notes including MIMIC-III and MIMIC-IV"},
        "training_data": TRAINING_DATA, "labels": C.LABELS, "min_confidence": min_confidence,
        "sha256": sha256(weights), "weights": weights.name,
    }
    m.update(extra or {})
    return m


def main() -> None:
    import numpy as np
    import onnxruntime as ort
    import torch
    from transformers import AutoModelForTokenClassification

    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", default=str(C.ROOT / "models/gc-deid-ner/hf"))
    ap.add_argument("--out", default=str(C.ROOT / "models/gc-deid-ner"))
    ap.add_argument("--int8", action="store_true")
    ap.add_argument("--min-confidence", type=float, default=0.6)
    a = ap.parse_args()
    hf, out = Path(a.hf), Path(a.out)
    model = AutoModelForTokenClassification.from_pretrained(hf).eval()
    ids = torch.randint(5, 1000, (2, 24))
    att = torch.ones_like(ids)
    fp32 = out / "model_fp32.onnx"
    torch.onnx.export(model, (ids, att), str(fp32), input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"},
                                    "logits": {0: "b", 1: "s"}}, opset_version=17, dynamo=False)
    final = out / "model.onnx"
    if a.int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(fp32), str(final), weight_type=QuantType.QInt8)
    else:
        shutil.copy(fp32, final)
    ref = model(input_ids=ids, attention_mask=att).logits.detach().numpy()
    sess = ort.InferenceSession(str(final), providers=["CPUExecutionProvider"])
    got = sess.run(None, {"input_ids": ids.numpy(), "attention_mask": att.numpy()})[0]
    agree = float((ref.argmax(-1) == got.argmax(-1)).mean())
    shutil.copy(hf / "tokenizer.json", out / "tokenizer.json")
    man = build_manifest(final, a.min_confidence, {"int8": a.int8, "onnx_argmax_agreement_with_torch": round(agree, 4)})
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: man[k] for k in ("sha256", "int8", "onnx_argmax_agreement_with_torch")}))


if __name__ == "__main__":
    main()
