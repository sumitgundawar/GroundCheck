"""Build the EU external question set (ext-eu-smpc-qa) from the EMA SmPC corpus, split by product.

    python scripts/build_ext_eu_qa.py [--split-name test]

The same recipe as scripts/build_ext_labels_qa.py: templated questions per section group with paraphrase
variants, unanswerable questions for a section the SmPC does not have and for medicines outside the corpus (a
real one, or an invented one). The boxed-warning group is left out (an SmPC has no such section). Only products
in the chosen split of eval/benchmarks/eu_labels_split.json are asked about, so train, dev and test share no
active substance. Output goes under data/datasets/ext_eu_qa[_<split>]/ (gitignored: excerpts carry SmPC text)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_eu_corpus as bec  # noqa: E402
import build_ext_labels_qa as qa  # noqa: E402
import import_ema_smpc as ema  # noqa: E402
import import_spl as spl  # noqa: E402

OUT_DIR = ROOT / "data" / "datasets" / "ext_eu_qa"
EU_GROUPS = {k: v for k, v in qa.GROUPS.items() if k != "boxed"}
_H2 = re.compile(r"^## (.+)$", re.M)


def label_from_markdown(markdown: str, setid: str, title: str, product: str, generic: str) -> spl.Label:
    """The document the pack holds, read back as sections, so questions are built from exactly what is indexed."""
    parts = _H2.split(markdown)
    sections = []
    for heading, body in zip(parts[1::2], parts[2::2]):
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        if heading != "Product Information" and paragraphs:
            sections.append(spl.LabelSection("", heading.strip(), paragraphs))
    return spl.Label(set_id=setid, title=title, product=product, generic=generic, organization="", effective="",
                     routes=[], forms=[], strengths=[], sections=sections)


def load_split_labels(split_path: Path, txt_dir: Path, medicines: list[ema.Medicine], split: str = "test"):
    doc = json.loads(Path(split_path).read_text(encoding="utf-8"))
    entries = {s: doc["splits"][s] for s in bec.SPLITS}
    every = [e for s in bec.SPLITS for e in entries[s]]
    labels, names = [], set()
    for e in every:
        path = txt_dir / f"{e['slug']}.txt"
        med = ema.find_medicine(e["slug"], medicines)
        if med is None:
            raise bec.CorpusError(f"{e['product']} is not in the medicines file")
        smpc = ema.parse_smpc(path.read_text(encoding="utf-8"))
        title = ema.display_title(med)
        label = label_from_markdown(ema.to_markdown(smpc, med, title), e["slug"], title, med.name, med.generic_name)
        names.update(n.lower() for n in qa.drug_names(label))
        names.add(bec.substance_key(med))
        if any(x["slug"] == e["slug"] for x in entries[split]):
            labels.append((path, label))
    return labels, names


def build_questions(labels, names, answerable: int, unanswerable: int, seed: int = qa.SEED) -> list[dict]:
    saved = dict(qa.GROUPS)
    try:
        qa.GROUPS.clear()
        qa.GROUPS.update(EU_GROUPS)
        return qa.build_questions(labels, names, answerable, unanswerable, seed)
    finally:
        qa.GROUPS.clear()
        qa.GROUPS.update(saved)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", type=Path, default=bec.SPLIT_FILE)
    ap.add_argument("--data-dir", type=Path, default=bec.DEFAULT_DIR)
    ap.add_argument("--split-name", choices=bec.SPLITS, default="test")
    ap.add_argument("--answerable", type=int, default=10000)
    ap.add_argument("--unanswerable", type=int, default=2500)
    args = ap.parse_args(argv)
    try:
        medicines = ema.parse_medicines((args.data_dir / "medicines.json").read_bytes())
        labels, names = load_split_labels(args.split, args.data_dir / "txt", medicines, args.split_name)
    except (OSError, bec.CorpusError, ema.SmpcError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    out_dir = OUT_DIR if args.split_name == "test" else OUT_DIR.with_name(f"ext_eu_qa_{args.split_name}")
    qs = build_questions(labels, names, args.answerable, args.unanswerable)
    info = qa.write_outputs(qs, out_dir)
    s = qa.summarise(qs)
    print(f"{len(labels)} {args.split_name} products -> {s['answerable']} answerable, {s['unanswerable']} unanswerable {s['kinds']}")
    print(f"questions sha256 {info['sha256'][:16]}; spot-check CSV: {info['spot_check']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
