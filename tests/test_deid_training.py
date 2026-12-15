"""Training-side helpers for gc-deid-ner: labels, span decoding, scoring and the data-separation rules.
Needs neither torch nor the datasets."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from training.deid import common as C  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TRAIN_FILES = ["train_transformer.py", "train_bilstm_crf.py"]


@pytest.mark.parametrize("name", TRAIN_FILES)
def test_training_scripts_never_read_eval_or_non_commercial_data(name):
    src = (ROOT / "training" / "deid" / name).read_text()
    for banned in ("eval/", "ai4privacy", "read_ai4privacy", "read_eval_cases", "pii_cases", "ext_pii_regions", "data/external"):
        assert banned not in src, banned
    assert "Nemotron" in src or "nemotron" in src


def test_training_sources_are_tier_a_files():
    src = (ROOT / "training" / "deid" / "train_transformer.py").read_text()
    assert "train-00000-of-00001.parquet" in src and "test-00000" not in src
    assert "pii_synth/train.jsonl" in src


def test_char_labels_bio():
    lab = C.char_labels("ab Cd ef", [(3, 5, "NAME")])
    assert lab[3] == "B-NAME" and lab[4] == "I-NAME" and lab[0] == "O" and lab[5] == "O"


def test_label_ids_roundtrip():
    assert C.LABELS[0] == "O" and len(C.LABELS) == 13
    assert all(C.LABELS[C.L2I[l]] == l for l in C.LABELS)


def test_merge_adjacent_joins_name_parts_only_when_touching():
    text = "John Smith, Ann"
    out = C.merge_adjacent([(0, 4, "NAME"), (5, 10, "NAME"), (12, 15, "NAME")], text)
    assert out == [(0, 10, "NAME"), (12, 15, "NAME")]
    assert C.merge_adjacent([(0, 4, "NAME"), (5, 10, "DATE")], text) == [(0, 4, "NAME"), (5, 10, "DATE")]


def test_label_maps_cover_only_known_kinds():
    for m in (C.NEMOTRON, C.SYNTH, C.AI4P, C.CASES):
        assert set(m.values()) <= set(C.KINDS)


def test_nemotron_keeps_clinical_neighbours_out():
    for label in ("occupation", "age", "gender", "blood_type", "language", "country", "race_ethnicity", "time", "url",
                  "company_name"):
        assert label not in C.NEMOTRON


def test_decode_basic():
    offs = [(0, 0), (0, 4), (5, 10), (11, 14), (0, 0)]
    ids = [0, C.L2I["B-NAME"], C.L2I["I-NAME"], 0, 0]
    assert C.decode(offs, ids, "John Smith has", [1, 0.9, 0.7, 1, 1]) == [(0, 10, "NAME", pytest.approx(0.8))]


def test_score_exact_and_overlap():
    gold = [[(0, 10, "NAME"), (20, 30, "ID")]]
    pred = [[(0, 4, "NAME", 1.0), (20, 30, "ID", 1.0), (40, 45, "DATE", 1.0)]]
    s = C.score(gold, pred)
    assert s["NAME"]["overlap_recall"] == 1.0 and s["NAME"]["exact_recall"] == 0.0
    assert s["ID"]["exact_f1"] == 1.0
    assert s["DATE"]["overlap_precision"] == 0.0 and s["DATE"]["gold"] == 0
    assert s["ALL"]["gold"] == 2 and s["ALL"]["pred"] == 3


def test_score_empty_is_none_not_a_perfect_score():
    s = C.score([[]], [[]])
    assert s["NAME"]["overlap_recall"] is None and s["ALL"]["exact_f1"] == 0.0


def test_read_eval_cases_maps_kinds(tmp_path):
    p = tmp_path / "c.json"
    p.write_text(json.dumps({"cases": [{"text": "a b", "spans": [{"start": 0, "end": 1, "kind": "NHS NUMBER"},
                                                                  {"start": 2, "end": 3, "kind": "AGE"}]}]}))
    rows = C.read_eval_cases(p)
    assert rows[0]["spans"] == [(0, 1, "ID")]


def test_read_synth_maps_and_samples(tmp_path):
    p = tmp_path / "s.jsonl"
    p.write_text("\n".join(json.dumps({"text": "x" * 10, "spans": [{"start": 0, "end": 3, "kind": "POSTCODE"}]})
                           for _ in range(10)))
    assert C.read_synth(p)[0]["spans"] == [(0, 3, "ADDRESS")]
    assert len(C.read_synth(p, 4, 1)) == 4


def test_bilstm_tokenizer_and_shapes():
    pytest.importorskip("torchcrf")
    from training.deid import train_bilstm_crf as B

    toks = B.tokenize("Dr. Ng, 12/03/1980")
    assert toks[0] == (0, 2) and len(toks) == 9
    assert B.shape("AB12cd") == "A0a"
    assert not re.search(r"torch", (ROOT / "training" / "deid" / "common.py").read_text())
