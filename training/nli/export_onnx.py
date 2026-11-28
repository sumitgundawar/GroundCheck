#!/usr/bin/env python3
"""Export the chosen gc-nli checkpoint to int8 ONNX and write its manifest.

    python training/nli/export_onnx.py

Reads data/models/gc-nli/hf and calibration.json; writes model.onnx (int8), tokenizer.json and manifest.json in
data/models/gc-nli. Use it with GC_MODEL_NLI_PATH=data/models/gc-nli GC_MODEL_NLI=shadow|enforce."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training" / "nli"))

import data as D  # noqa: E402

OUT = ROOT / "data" / "models" / "gc-nli"


def datasets_used() -> list[dict]:
    pm = json.loads((ROOT / "eval" / "benchmarks" / "verify_perturb.manifest.json").read_text())
    out = [{"name": "verify_perturb (train split)", "tier": "A", "licence": "Public domain (US Government): DailyMed labels",
            "licence_verified": False, "sha256": pm["splits"]["train"]["sha256"],
            "note": "synthetic perturbations of real DailyMed label sentences; DailyMed licence not verified"}]
    for name in ("pubhealth", "medhallu"):
        m = json.loads((ROOT / "eval" / "benchmarks" / f"{name}.manifest.json").read_text())
        out.append({"name": f"{name} ({'train' if name == 'pubhealth' else 'pqa_artificial 90% by question'})",
                    "tier": m["tier"], "licence": m["licence"], "licence_verified": m["licence_verified"],
                    "sha256": m["sha256"]})
    return out


def main() -> int:
    import numpy as np
    import onnxruntime as ort
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(2)
    tok = AutoTokenizer.from_pretrained(OUT / "hf")
    model = AutoModelForSequenceClassification.from_pretrained(OUT / "hf", dtype="float32").eval().cpu()
    sample = tok(["a premise sentence."] * 2, ["a claim."] * 2, return_tensors="pt", padding=True)
    fp32 = OUT / "model_fp32.onnx"
    torch.onnx.export(model, (sample["input_ids"], sample["attention_mask"]), str(fp32),
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={"input_ids": {0: "b", 1: "s"}, "attention_mask": {0: "b", 1: "s"}, "logits": {0: "b"}},
                      opset_version=17, dynamo=False)
    int8 = OUT / "model.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8)
    tok.backend_tokenizer.save(str(OUT / "tokenizer.json"))

    dev = D.dev_sets(600)["perturb"]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    s32 = ort.InferenceSession(str(fp32), sess_options=so, providers=["CPUExecutionProvider"])
    s8 = ort.InferenceSession(str(int8), sess_options=so, providers=["CPUExecutionProvider"])
    from tokenizers import Tokenizer

    t = Tokenizer.from_file(str(OUT / "tokenizer.json"))
    t.enable_truncation(max_length=256)
    t.enable_padding()
    agree, lat = 0, []
    for i in range(0, len(dev), 16):
        enc = t.encode_batch([(r["premise"], r["claim"]) for r in dev[i:i + 16]])
        feeds = {"input_ids": np.array([e.ids for e in enc], dtype="int64"),
                 "attention_mask": np.array([e.attention_mask for e in enc], dtype="int64")}
        a = s32.run(None, feeds)[0].argmax(1)
        b = s8.run(None, feeds)[0].argmax(1)
        agree += int((a == b).sum())
    for r in dev[:100]:
        enc = t.encode_batch([(r["premise"], r["claim"])])
        feeds = {"input_ids": np.array([enc[0].ids], dtype="int64"), "attention_mask": np.array([enc[0].attention_mask], dtype="int64")}
        t0 = time.perf_counter()
        s8.run(None, feeds)
        lat.append((time.perf_counter() - t0) * 1000)
    lat.sort()
    cal = json.loads((OUT / "calibration.json").read_text())
    manifest = {
        "name": "gc-nli", "version": "1", "base_model": "microsoft/deberta-v3-small", "base_licence": "MIT",
        "licence": "MIT", "labels": ["entailed", "neutral", "contradicted"],
        "training_data": datasets_used(), "temperature": cal["temperature"], "thresholds": cal["thresholds"],
        "sha256": D.sha256_file(int8), "format": "onnx-int8", "max_length": 256,
        "int8_vs_fp32_argmax_agreement_dev": round(agree / len(dev), 4),
        "latency_ms_single_pair_cpu": {"p50": round(lat[50], 1), "p95": round(lat[94], 1)},
        "excluded_data": {"mnli": "licence mixed and not verified", "snli": "licence not verified in the registry",
                          "scifact_healthver": "tier B, evaluation only"},
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    fp32.unlink()
    print(json.dumps({k: manifest[k] for k in ("int8_vs_fp32_argmax_agreement_dev", "latency_ms_single_pair_cpu", "sha256")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
