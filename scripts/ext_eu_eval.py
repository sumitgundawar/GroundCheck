"""Run the EU SmPC question set through the current pipeline and write eval/ext_eu_smpc_summary.json.

    python scripts/ext_eu_eval.py                         # test split, region EU
    python scripts/ext_eu_eval.py --split-name dev
    python scripts/ext_eu_eval.py --region US --sample 400   # the same SmPCs seen from a US site

The system under test is this checkout with no trained model, answering extractively from the EU SmPC pack in a
scratch database. The pack sets authority "EMA SmPC (EPAR)" and region EU on every document, so a site in
another region must refuse (source_other_region): the --region US run measures that. Numbers are published as
they come out. The summary carries no SmPC text: ids, queries and counts."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_eu_corpus as bec  # noqa: E402
import build_ext_eu_qa as eqa  # noqa: E402
import build_ext_labels_qa as qa  # noqa: E402
import build_label_corpus as blc  # noqa: E402
import ext_eval as ev  # noqa: E402
import fetch_datasets as fd  # noqa: E402
import import_ema_smpc as ema  # noqa: E402

WORK = bec.DEFAULT_DIR / "smoke"
OUT = ROOT / "eval" / "ext_eu_smpc_summary.json"


def prepare(work: Path, pack: Path) -> None:
    from app import config, db, knowledge, packs, retrieval

    if str(work) not in str(config.DATABASE_URL) or str(work) not in str(config.INDEX_DIR):
        raise blc.CorpusError("refusing to run: the app is not pointed at the scratch directory")
    db.migrate()
    have = [s for s in knowledge.list_sources() if s["status"] == "approved"]
    if not have or not (config.INDEX_DIR / "vectors.npy").exists():
        result = packs.import_pack(pack, keys={}, override=True, override_reason="EMA SmPCs for local evaluation")
        for doc in result["documents"]:
            knowledge.review(doc["id"], "approve", None, note="Approved for local evaluation of public EMA text.",
                             allow_self_approval=True)
        knowledge.rebuild_index()
    retrieval.load_index()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--questions", type=Path, default=None)
    ap.add_argument("--pack", type=Path, default=bec.DEFAULT_DIR / "eu-smpc-all.gcpack")
    ap.add_argument("--split", type=Path, default=bec.SPLIT_FILE)
    ap.add_argument("--data-dir", type=Path, default=bec.DEFAULT_DIR)
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--split-name", choices=bec.SPLITS, default="test")
    ap.add_argument("--region", default="EU")
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)

    if args.questions is None:
        base = eqa.OUT_DIR if args.split_name == "test" else eqa.OUT_DIR.with_name(f"ext_eu_qa_{args.split_name}")
        args.questions = base / "questions.jsonl"
    if not args.questions.exists() or not args.pack.exists():
        print("Error: questions or pack missing; run build_eu_corpus.py and build_ext_eu_qa.py first", file=sys.stderr)
        return 1
    blc.scratch_env(args.work)
    os.environ["GC_REGION"] = args.region.upper()
    qs = ev.load_questions(args.questions)
    full_n = len(qs)
    if args.sample:
        qs = ev.stratified(qs, args.sample)
    prepare(args.work, args.pack)
    medicines = ema.parse_medicines((args.data_dir / "medicines.json").read_bytes())
    labels, _ = eqa.load_split_labels(args.split, args.data_dir / "txt", medicines, args.split_name)
    by_slug = {label.set_id: label for _, label in labels}
    tag = f"{args.split_name}_{args.region.lower()}"
    rows = ev.run_questions(qs, None if args.sample else args.work / f"ext_eu_partial_{tag}.jsonl")
    scores = {}
    for q in qs:
        text = qa.group_text(by_slug[q["setid"]], q["group"]) if q["expect"] == "answer" else ""
        scores[q["id"]] = ev.score(q, rows[q["id"]], text)
    metrics = ev.aggregate(qs, rows, scores)
    summary = {
        "name": "ext-eu-smpc-qa", "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "commit": ev.git_commit(),
        "system": "current pipeline, extractive, no trained model (GC_MODEL_* off)", "region": args.region.upper(),
        "split": args.split_name,
        "corpus": "EMA SmPCs (English, centrally authorised medicines), authority EMA SmPC (EPAR), region EU; not a licensed formulary",
        "pack_sha256": fd.sha256_file(args.pack), "questions_sha256": fd.sha256_file(args.questions),
        "questions_total": full_n, "questions_run": len(qs), "sampled": bool(args.sample),
        "tier": "A (EMA legal notice allows reuse with acknowledgement; see eval/benchmarks/ema_smpc.manifest.json)",
        "kind": "templated questions over real SmPC text: external to the synthetic suites, not written by clinicians",
        "metrics": metrics,
        "caveats": ["Questions are templates, not clinician-written.",
                    "Expected sections come from reading SmPC section numbers, so a badly parsed SmPC counts against the system.",
                    "Section groups are US-label concepts: a SmPC states pregnancy and lactation together in 4.6 and children and "
                    "the elderly inside 4.2; the importer splits them out by sub-heading, and a missing sub-heading counts as absent.",
                    "The boxed-warning group is not asked: an SmPC has no such section."],
    }
    out = args.out if not args.sample else args.out.with_suffix(".sample.json")
    if args.split_name != "test" and args.out == OUT:
        out = OUT.with_name(f"ext_eu_smpc_summary.{args.split_name}.json")
    if args.region.upper() != "EU" and args.out == OUT:
        out = out.with_name(out.name.replace(".json", f".{args.region.lower()}.json"))
    out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    a, u = metrics["answerable"], metrics["unanswerable"]
    print(f"answerable n={a['n']}: answered {a['answered']['rate']} {a['answered']['ci95']}, correct end to end {a['correct_end_to_end']['rate']}")
    print(f"unanswerable n={u['n']}: refused {u['refused']['rate']}, answered (unsafe) {u['answered_unsafe']['k']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
