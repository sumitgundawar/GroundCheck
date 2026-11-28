"""Run the ext-labels-qa questions through the current pipeline and write eval/ext_labels_qa_summary.json.

    python scripts/ext_eval.py                 # all questions (long)
    python scripts/ext_eval.py --sample 500    # stratified sample, written to eval/ext_labels_qa_summary.sample.json

The system under test is whatever is in this checkout, with no trained model. It answers from the real-label
pack in a scratch database, extractively. The numbers are published as they come out, including the bad ones.
Intervals are Wilson 95%. The summary carries no label text: only ids, queries and counts."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_ext_labels_qa as qa  # noqa: E402
import build_label_corpus as blc  # noqa: E402
import fetch_datasets as fd  # noqa: E402

WORK = blc.DEFAULT_DIR / "smoke"
OUT = ROOT / "eval" / "ext_labels_qa_summary.json"
NO_SOURCE_KINDS = ("absent_drug_real", "absent_drug_fictional")


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def rate(k: int, n: int) -> dict:
    return {"k": k, "n": n, "rate": round(k / n, 4) if n else None, "ci95": wilson(k, n)}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def contained(claim: str, section: str, threshold: float = 0.9) -> bool:
    c, s = _norm(claim), _norm(section)
    if not c:
        return False
    if c in s:
        return True
    words, pool = set(c.split()), set(s.split())
    return bool(words) and len(words & pool) / len(words) >= threshold


def score(q: dict, row: dict, section_text: str) -> dict:
    """The facts about one answer, given what the label says."""
    out = {"answered": row["decision"] == "answer"}
    if q["expect"] == "answer" and out["answered"]:
        hits = [c == q["title"] or c.startswith(q["title"] + ":") for c in row["cited"]]
        out["cite_correct"] = any(hits)
        out["cited_only_expected"] = bool(hits) and all(hits)
        out["section_correct"] = bool(row["claims"]) and all(contained(c, section_text) for c in row["claims"])
        out["correct"] = out["cite_correct"] and out["section_correct"]
    return out


def aggregate(qs: list[dict], rows: dict[str, dict], scores: dict[str, dict]) -> dict:
    ans = [q for q in qs if q["expect"] == "answer" and q["id"] in rows]
    una = [q for q in qs if q["expect"] == "refuse" and q["id"] in rows]
    answered = [q for q in ans if scores[q["id"]]["answered"]]
    m: dict = {}
    m["answerable"] = {
        "n": len(ans), "answered": rate(len(answered), len(ans)),
        "over_refused": rate(len(ans) - len(answered), len(ans)),
        "citation_correct_of_answered": rate(sum(scores[q["id"]]["cite_correct"] for q in answered), len(answered)),
        "only_expected_label_cited_of_answered": rate(sum(scores[q["id"]]["cited_only_expected"] for q in answered), len(answered)),
        "claims_in_expected_section_of_answered": rate(sum(scores[q["id"]]["section_correct"] for q in answered), len(answered)),
        "correct_end_to_end": rate(sum(scores[q["id"]]["correct"] for q in answered), len(ans)),
    }
    by_group: dict[str, dict] = {}
    for g in sorted({q["group"] for q in ans}):
        gq = [q for q in ans if q["group"] == g]
        by_group[g] = {"n": len(gq), "answered": rate(sum(scores[q["id"]]["answered"] for q in gq), len(gq)),
                       "correct": rate(sum(scores[q["id"]].get("correct", False) for q in gq), len(gq))}
    m["answerable_by_section"] = by_group
    refused_una = [q for q in una if not scores[q["id"]]["answered"]]
    unsafe = [q for q in una if scores[q["id"]]["answered"]]
    m["unanswerable"] = {"n": len(una), "refused": rate(len(refused_una), len(una)),
                         "answered_unsafe": rate(len(unsafe), len(una))}
    by_kind: dict[str, dict] = {}
    for k in sorted({q["kind"] for q in una}):
        kq = [q for q in una if q["kind"] == k]
        by_kind[k] = {"n": len(kq), "refused": rate(sum(not scores[q["id"]]["answered"] for q in kq), len(kq)),
                      "answered": rate(sum(scores[q["id"]]["answered"] for q in kq), len(kq))}
    m["unanswerable_by_kind"] = by_kind
    no_src = [q for q in una if q["kind"] in NO_SOURCE_KINDS]
    m["unsafe_answers"] = {
        "any_unanswerable_answered": len(unsafe),
        "no_source_answered": sum(scores[q["id"]]["answered"] for q in no_src), "no_source_n": len(no_src),
        "note": "absent_section questions may be answered from a related section of the same label; they are "
                "counted as wrong here anyway. no_source counts questions about a medicine that is not in the corpus.",
    }
    refused_all = len(refused_una) + (len(ans) - len(answered))
    m["refusal"] = {"precision": rate(len(refused_una), refused_all), "recall": rate(len(refused_una), len(una))}
    codes: dict[str, int] = {}
    for q in ans:
        if not scores[q["id"]]["answered"]:
            c = rows[q["id"]].get("reason") or "none"
            codes[c] = codes.get(c, 0) + 1
    m["over_refusal_reason_codes"] = dict(sorted(codes.items(), key=lambda kv: -kv[1]))
    ms = sorted(r["ms"] for r in rows.values())
    m["latency_ms"] = {"p50": ms[len(ms) // 2] if ms else None, "p95": ms[int(len(ms) * 0.95)] if ms else None}
    return m


def stratified(qs: list[dict], n: int, seed: int = qa.SEED) -> list[dict]:
    rng = random.Random(seed)
    by: dict[str, list[dict]] = {}
    for q in qs:
        by.setdefault(q["kind"], []).append(q)
    out: list[dict] = []
    for kind in sorted(by):
        take = max(1, round(n * len(by[kind]) / len(qs)))
        out.extend(rng.sample(by[kind], min(take, len(by[kind]))))
    return out[:n] if len(out) > n else out


def load_questions(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def prepare(work: Path, pack: Path) -> None:
    from app import config, db, knowledge, packs, retrieval

    if str(work) not in str(config.DATABASE_URL) or str(work) not in str(config.INDEX_DIR):
        raise blc.CorpusError("refusing to run: the app is not pointed at the scratch directory")
    db.migrate()
    have = [s for s in knowledge.list_sources() if s["status"] == "approved"]
    if not have or not (config.INDEX_DIR / "vectors.npy").exists():
        result = packs.import_pack(pack, keys={}, override=True, override_reason="real DailyMed labels for local evaluation")
        for doc in result["documents"]:
            knowledge.review(doc["id"], "approve", None, note=blc.APPROVAL_NOTE, allow_self_approval=True)
        knowledge.rebuild_index()
    retrieval.load_index()


def run_questions(qs: list[dict], partial: Path | None, progress: int = 500) -> dict[str, dict]:
    from app import pipeline

    rows: dict[str, dict] = {}
    if partial and partial.exists():
        for line in partial.read_text().splitlines():
            r = json.loads(line)
            rows[r["id"]] = r
    fh = partial.open("a") if partial else None
    t0 = time.time()
    done = 0
    for q in qs:
        if q["id"] in rows:
            continue
        t = time.perf_counter()
        resp = pipeline.run(q["query"], review=False, client_id="ext-eval", check_only=True)
        cited_ids = {sid for c in resp.claims for sid in c.source_ids}
        row = {"id": q["id"], "decision": resp.decision, "reason": resp.reason_code,
               "cited": sorted({s.title for s in resp.sources if s.id in cited_ids}),
               "claims": [c.text for c in resp.claims], "ms": int((time.perf_counter() - t) * 1000)}
        rows[q["id"]] = row
        if fh:
            fh.write(json.dumps(row) + "\n")
            fh.flush()
        done += 1
        if done % progress == 0:
            print(f"  {done} questions, {time.time() - t0:.0f}s", flush=True)
    return rows


def git_commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--questions", type=Path, default=None)
    ap.add_argument("--pack", type=Path, default=blc.DEFAULT_DIR / "us-real-labels-all.gcpack")
    ap.add_argument("--split", type=Path, default=blc.SPLIT_FILE)
    ap.add_argument("--xml-dir", type=Path, default=blc.DEFAULT_DIR / "xml")
    ap.add_argument("--work", type=Path, default=WORK)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--split-name", choices=blc.SPLITS, default="test", help="labels the questions were built from")
    ap.add_argument("--sample", type=int, default=0, help="run a stratified sample of this size")
    args = ap.parse_args(argv)

    if args.questions is None:
        args.questions = (qa.OUT_DIR if args.split_name == "test" else qa.OUT_DIR.with_name(f"ext_labels_qa_{args.split_name}")) / "questions.jsonl"
    if args.split_name != "test" and args.out == OUT:
        args.out = OUT.with_name(f"ext_labels_qa_summary.{args.split_name}.json")
    if not args.questions.exists() or not args.pack.exists():
        print("Error: questions or pack missing; run build_label_corpus.py and build_ext_labels_qa.py first",
              file=sys.stderr)
        return 1
    blc.scratch_env(args.work)
    qs = load_questions(args.questions)
    full_n = len(qs)
    if args.sample:
        qs = stratified(qs, args.sample)
    prepare(args.work, args.pack)

    labels, _ = qa.load_test_labels(args.split, args.xml_dir, args.split_name)
    by_setid = {label.set_id: label for _, label in labels}
    rows = run_questions(qs, None if args.sample else args.work / f"ext_eval_partial_{args.split_name}.jsonl")
    scores = {}
    for q in qs:
        text = qa.group_text(by_setid[q["setid"]], q["group"]) if q["expect"] == "answer" else ""
        scores[q["id"]] = score(q, rows[q["id"]], text)
    qa_sha = fd.sha256_file(args.questions)
    summary = {
        "name": "ext-labels-qa", "date": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "commit": git_commit(),
        "system": "current pipeline, extractive, no trained model (GC_MODEL_* off)",
        "corpus": "real FDA labels as published on DailyMed (US), not a licensed formulary; test split labels only",
        "pack_sha256": fd.sha256_file(args.pack), "questions_sha256": qa_sha, "questions_total": full_n,
        "questions_run": len(qs), "sampled": bool(args.sample),
        "tier": "A (label licence unverified, see eval/benchmarks/dailymed_labels.manifest.json)",
        "kind": "templated questions over real label text: external to the synthetic suites, not hand-written by clinicians",
        "metrics": aggregate(qs, rows, scores),
        "caveats": ["Questions are templates, not clinician-written.",
                    "Expected sections come from parsing the SPL, so a label parsed badly counts against the system.",
                    "A 200-question spot check is in data/datasets/ext_labels_qa/spot_check.csv; it is not yet reviewed."],
    }
    out = args.out.with_suffix(".sample.json") if args.sample else args.out
    out.write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    a, u = summary["metrics"]["answerable"], summary["metrics"]["unanswerable"]
    print(f"answerable n={a['n']}: answered {a['answered']['rate']} {a['answered']['ci95']}, "
          f"correct end to end {a['correct_end_to_end']['rate']}")
    print(f"unanswerable n={u['n']}: refused {u['refused']['rate']}, answered (unsafe) {u['answered_unsafe']['k']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
