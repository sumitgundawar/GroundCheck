"""Comparators on a subset of the same sets: NVIDIA gliner-PII, StanfordAIMI stanford-deidentifier-v2, Presidio.

    python -m training.deid.baselines --n 300 --out eval/deid_ner_baselines.json

Each is mapped onto the six kinds; labels a system has no equivalent for are simply never predicted by it, so its
recall on that kind is a limit of the system, not of this mapping. Run on CPU, small samples (slow models)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from training.deid import common as C
from training.deid.evaluate import SETS

STANFORD = {"PATIENT": "NAME", "HCW": "NAME", "DATE": "DATE", "PHONE": "PHONE", "ID": "ID"}
PRESIDIO = {"PERSON": "NAME", "DATE_TIME": "DATE", "LOCATION": "ADDRESS", "PHONE_NUMBER": "PHONE",
            "EMAIL_ADDRESS": "EMAIL", "US_SSN": "ID", "CREDIT_CARD": "ID", "IBAN_CODE": "ID", "IP_ADDRESS": "ID",
            "UK_NHS": "ID", "US_PASSPORT": "ID", "US_DRIVER_LICENSE": "ID", "MEDICAL_LICENSE": "ID",
            "US_BANK_NUMBER": "ID", "UK_NINO": "ID"}


def gliner_system():
    from gliner import GLiNER

    m = GLiNER.from_pretrained("nvidia/gliner-pii")
    labels = list(C.NEMOTRON)

    def run(text):
        out = []
        for e in m.predict_entities(text, labels, threshold=0.5):
            k = C.NEMOTRON.get(e["label"])
            if k:
                out.append((e["start"], e["end"], k, e["score"]))
        return out

    return run


def stanford_system():
    from transformers import pipeline

    p = pipeline("token-classification", model="StanfordAIMI/stanford-deidentifier-v2", aggregation_strategy="simple",
                 device=-1)

    def run(text):
        return [(e["start"], e["end"], STANFORD[e["entity_group"]], float(e["score"]))
                for e in p(text) if e["entity_group"] in STANFORD]

    return run


def presidio_system():
    from presidio_analyzer import AnalyzerEngine
    from presidio_analyzer.nlp_engine import NlpEngineProvider

    nlp = NlpEngineProvider(nlp_configuration={"nlp_engine_name": "spacy",
                                                "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}]})
    eng = AnalyzerEngine(nlp_engine=nlp.create_engine(), supported_languages=["en"])

    def run(text):
        return [(r.start, r.end, PRESIDIO[r.entity_type], r.score) for r in eng.analyze(text=text, language="en")
                if r.entity_type in PRESIDIO]

    return run


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--systems", nargs="+", default=["presidio", "stanford", "gliner"])
    ap.add_argument("--sets", nargs="+", default=list(SETS))
    ap.add_argument("--out", default=str(C.ROOT / "eval" / "deid_ner_baselines.json"))
    a = ap.parse_args()
    from training.deid.evaluate import run_set

    out: dict = {"n": a.n, "sets": {}}
    for name in a.systems:
        fn = {"gliner": gliner_system, "stanford": stanford_system, "presidio": presidio_system}[name]()
        for s in a.sets:
            rows = SETS[s](a.n, 7)
            t = time.time()
            out["sets"].setdefault(s, {})[name] = run_set(fn, rows, name)
            print(s, name, out["sets"][s][name]["ALL"], round(time.time() - t), "s", flush=True)
            Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
