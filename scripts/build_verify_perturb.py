#!/usr/bin/env python3
"""Build gc-verify-perturb: (source window, claim) pairs from real FDA label sentences.

    python scripts/build_verify_perturb.py [--test-pairs 20000] [--dev-pairs 10000] [--seed N]

Labels: 0 entailed, 1 neutral, 2 contradicted.
  entailed    verbatim, unit-equivalent (500 mg as 0.5 g), synonym-expanded, a clause of the sentence
  contradict  number x10 or /10, unit swap (mg to mcg), negation inserted or deleted, medicine name swapped for
              another label's medicine, frequency swap, population swap, route swap, direction swap
  neutral     a sentence from another section of the same label, or from another medicine's label

Train, dev and test pairs come from the train, dev and test label splits (split by ingredient, never by row).
A sentence that also occurs in a later split is dropped from the earlier one. These are synthetic perturbations
of real text; report them apart from external sets. Output is under data/datasets/verify_perturb (gitignored:
it carries label text); the manifest with hashes and the kind counts goes to eval/benchmarks."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PACKS = ROOT / "data" / "datasets" / "dailymed_labels"
OUT = ROOT / "data" / "datasets" / "verify_perturb"
MANIFEST = ROOT / "eval" / "benchmarks" / "verify_perturb.manifest.json"
SPLIT_FILE = ROOT / "eval" / "benchmarks" / "labels_split.json"
SEED = 20261128
ENTAIL, NEUTRAL, CONTRADICT = 0, 1, 2
SKIP_SECTIONS = {"product information", "description", "how supplied", "package label"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- sentences -------------------------------------------------------------------

_ABBR = re.compile(r"(?:\b(?:vs|approx|e\.g|i\.e|Fig|No|Dr|St|mg|ml|approximately)|\b[A-Z])\.$")
_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")


def sentences(text: str) -> list[str]:
    out, buf = [], ""
    for piece in _BOUNDARY.split(text):
        buf = f"{buf} {piece}".strip() if buf else piece
        if _ABBR.search(buf):
            continue
        out.append(buf)
        buf = ""
    if buf:
        out.append(buf)
    return [" ".join(s.split()) for s in out]


def good_sentence(s: str) -> bool:
    if not 40 <= len(s) <= 320 or not s.endswith("."):
        return False
    letters = sum(c.isalpha() for c in s)
    return letters / len(s) > 0.7 and len(s.split()) >= 7 and not re.search(r"https?://|\bTable \d|\bFigure \d", s)


def load_pack(split: str) -> dict[str, list[tuple[str, list[str]]]]:
    """drug -> [(section, sentences)]"""
    path = PACKS / f"us-real-labels-{split}.gcpack"
    out: dict[str, list[tuple[str, list[str]]]] = {}
    with zipfile.ZipFile(path) as z:
        for name in sorted(n for n in z.namelist() if n.startswith("documents/") and n.endswith(".md")):
            drug = Path(name).stem
            sections: list[tuple[str, list[str]]] = []
            current, body = "", []

            def flush():
                if current and current.lower() not in SKIP_SECTIONS:
                    sents = [s for p in "\n".join(body).split("\n\n") for s in sentences(p) if good_sentence(s)]
                    if sents:
                        sections.append((current, sents))

            for line in z.read(name).decode("utf-8").splitlines():
                if line.startswith("## "):
                    flush()
                    current, body = line[3:].strip(), []
                elif not line.startswith("# "):
                    body.append(line)
            flush()
            if sections:
                out[drug] = sections
    return out


# --- perturbations ---------------------------------------------------------------

_UNIT = r"(?:mg/kg|mcg|μg|µg|mg|g|mL|units?|IU|hours?|days?|weeks?|months?|%)"
_NUM_UNIT = re.compile(rf"(?<![\w.])(\d{{1,3}}(?:,\d{{3}})*(?:\.\d+)?)(\s?)({_UNIT})(?![A-Za-z])")


def _fmt(x: float) -> str:
    if x == int(x):
        return f"{int(x):,}" if x >= 10000 else str(int(x))
    return f"{x:.4f}".rstrip("0").rstrip(".")


def _num(raw: str) -> float:
    return float(raw.replace(",", ""))


def p_number(s: str, rng: random.Random) -> str | None:
    ms = list(_NUM_UNIT.finditer(s))
    if not ms:
        return None
    m = rng.choice(ms)
    v = _num(m.group(1))
    if v == 0:
        return None
    new = v * rng.choice([10, 10, 0.1, 2, 0.5]) if rng.random() < 0.8 else v + rng.choice([-1, 1]) * max(1, round(v / 4))
    if new <= 0 or new == v:
        return None
    return s[:m.start(1)] + _fmt(new) + s[m.end(1):]


_UNIT_SWAP = {"mg": ["mcg", "g"], "mcg": ["mg"], "g": ["mg"], "mL": ["L"], "hours": ["days"], "days": ["hours", "weeks"],
              "weeks": ["days", "months"], "hour": ["day"], "day": ["hour"], "week": ["day"], "months": ["weeks"]}


def p_unit(s: str, rng: random.Random) -> str | None:
    ms = [m for m in _NUM_UNIT.finditer(s) if m.group(3) in _UNIT_SWAP]
    if not ms:
        return None
    m = rng.choice(ms)
    return s[:m.start(3)] + rng.choice(_UNIT_SWAP[m.group(3)]) + s[m.end(3):]


_AUX = re.compile(r"\b(is|are|was|were|should|may|can|must|will|has|have|does|do)\b(?! not\b| no\b| never\b)")


def p_neg_insert(s: str, rng: random.Random) -> str | None:
    ms = list(_AUX.finditer(s))
    if not ms:
        return None
    m = rng.choice(ms)
    return s[:m.end()] + " not" + s[m.end():]


_NEG = re.compile(r"\b(do not|does not|is not|are not|should not|must not|may not|cannot|can not|will not|was not|were not|has not|have not)\b")


def p_neg_delete(s: str, rng: random.Random) -> str | None:
    ms = list(_NEG.finditer(s))
    if not ms:
        return None
    m = rng.choice(ms)
    t = m.group(1)
    new = "can" if t in ("cannot", "can not") else t.split(" ")[0]
    return s[:m.start()] + new + s[m.end():]


_PAIRS = {
    "frequency": [("once daily", "four times daily"), ("twice daily", "once daily"), ("three times daily", "once daily"),
                  ("every 12 hours", "every 4 hours"), ("every 8 hours", "every 24 hours"), ("every 6 hours", "every 12 hours"),
                  ("once a day", "four times a day"), ("twice a day", "once a day"), ("every 24 hours", "every 6 hours"),
                  ("daily", "weekly"), ("weekly", "daily"), ("every other day", "every day")],
    "population": [("adults", "children"), ("pediatric patients", "adult patients"), ("children", "adults"),
                   ("pregnant women", "men"), ("pregnancy", "lactation"), ("elderly patients", "pediatric patients"),
                   ("geriatric", "pediatric"), ("neonates", "adults"), ("infants", "adults"), ("women", "men"),
                   ("adult patients", "pediatric patients"), ("nursing mothers", "adult men"), ("patients 65 years", "patients 5 years")],
    "route": [("orally", "intravenously"), ("oral", "intravenous"), ("intravenous", "oral"), ("intravenously", "orally"),
              ("intramuscular", "subcutaneous"), ("subcutaneous", "intramuscular"), ("topical", "oral"),
              ("by mouth", "by injection"), ("rectal", "oral"), ("inhalation", "oral")],
    "direction": [("increase", "decrease"), ("increased", "decreased"), ("decrease", "increase"), ("decreased", "increased"),
                  ("higher", "lower"), ("lower", "higher"), ("avoid", "use"), ("contraindicated", "recommended"),
                  ("before", "after"), ("with food", "on an empty stomach"), ("without food", "with food"),
                  ("greater than", "less than"), ("less than", "greater than"), ("above", "below"), ("below", "above"),
                  ("reduce", "increase"), ("discontinue", "continue"), ("hepatic", "renal"), ("renal", "hepatic")],
}


def _swap(kind: str):
    table = _PAIRS[kind]

    def fn(s: str, rng: random.Random) -> str | None:
        opts = [(a, b) for a, b in table if re.search(rf"\b{re.escape(a)}\b", s, re.I)]
        if not opts:
            return None
        a, b = rng.choice(opts)
        return re.sub(rf"\b{re.escape(a)}\b", b, s, count=1, flags=re.I)

    return fn


def p_drug(s: str, rng: random.Random, name: str, others: list[str]) -> str | None:
    word = name.replace("-", " ").split()[0]
    if len(word) < 4 or not re.search(rf"\b{re.escape(word)}\b", s, re.I):
        return None
    other = rng.choice(others).replace("-", " ").split()[0]
    if other.lower() == word.lower():
        return None
    return re.sub(rf"\b{re.escape(word)}\b", other.capitalize() if word[0].isupper() else other, s, flags=re.I)


_SYN = [("liver", "hepatic"), ("hepatic", "liver"), ("kidney", "renal"), ("renal", "kidney"), ("heart", "cardiac"),
        ("cardiac", "heart"), ("high blood pressure", "hypertension"), ("hypertension", "high blood pressure"),
        ("should not be", "must not be"), ("children", "pediatric patients"), ("elderly", "older adults"),
        ("pregnant women", "women who are pregnant"), ("discontinue", "stop"), ("use of", "using"),
        ("approximately", "about"), ("a decrease in", "a reduction in"), ("a reduction in", "a decrease in"),
        ("patients with", "people with"), ("is indicated for", "is used for"), ("administered", "given"),
        ("caution", "care"), ("severe", "serious"), ("reported", "observed"), ("may cause", "can cause"),
        ("in order to", "to"), ("is recommended", "is advised")]


def e_synonym(s: str, rng: random.Random) -> str | None:
    opts = [(a, b) for a, b in _SYN if re.search(rf"\b{re.escape(a)}\b", s, re.I)]
    if not opts:
        return None
    a, b = rng.choice(opts)
    return re.sub(rf"\b{re.escape(a)}\b", b, s, count=1, flags=re.I)


_EQUIV = {("mg", "g"): 0.001, ("mcg", "mg"): 0.001, ("g", "mg"): 1000.0, ("mg", "mcg"): 1000.0}


def e_unit_equiv(s: str, rng: random.Random) -> str | None:
    ms = [m for m in _NUM_UNIT.finditer(s) if m.group(3) in ("mg", "mcg", "g")]
    if not ms:
        return None
    m = rng.choice(ms)
    v, u = _num(m.group(1)), m.group(3)
    target = {"mg": ["g", "mcg"], "mcg": ["mg"], "g": ["mg"]}[u]
    t = rng.choice(target)
    new = v * _EQUIV[(u, t)]
    if new <= 0 or new > 1e6 or abs(new * 1e6 - round(new * 1e6)) > 1e-3:
        return None
    return s[:m.start(1)] + _fmt(new) + m.group(2) + t + s[m.end(3):]


def e_clause(s: str, rng: random.Random) -> str | None:
    parts = [p.strip() for p in re.split(r";\s+|,\s+(?:and|but|while)\s+", s) if len(p.split()) >= 6]
    if len(parts) < 2:
        return None
    part = rng.choice(parts)
    part = part[0].upper() + part[1:]
    return part if part.endswith(".") else part + "."


CONTRADICTIONS = {
    "number": p_number, "unit": p_unit, "negation_insert": p_neg_insert, "negation_delete": p_neg_delete,
    "frequency": _swap("frequency"), "population": _swap("population"), "route": _swap("route"),
    "direction": _swap("direction"),
}
ENTAILMENTS = {"synonym": e_synonym, "unit_equivalent": e_unit_equiv, "clause": e_clause}


# --- pairs -----------------------------------------------------------------------

def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def build_split(data: dict, rng: random.Random, drop: set[str], drugs: list[str]) -> list[dict]:
    rows, seen = [], set()

    def add(drug, section, premise, claim, label, kind):
        key = (premise, claim)
        if key in seen or (label != ENTAIL and norm(premise) == norm(claim)):
            return
        seen.add(key)
        rows.append({"premise": premise, "claim": claim, "label": label, "kind": kind, "drug": drug, "section": section})

    for drug, sections in data.items():
        for sec, sents in sections:
            for i, s in enumerate(sents):
                if norm(s) in drop:
                    continue
                premise = s
                if len(sents) > 1 and rng.random() < 0.5:
                    j = i + 1 if i + 1 < len(sents) else i - 1
                    premise = " ".join([s, sents[j]] if j > i else [sents[j], s])
                add(drug, sec, premise, s, ENTAIL, "verbatim")
                for kind, fn in ENTAILMENTS.items():
                    c = fn(s, rng)
                    if c and c != s:
                        add(drug, sec, premise, c, ENTAIL, kind)
                kinds = list(CONTRADICTIONS)
                rng.shuffle(kinds)
                made = 0
                for kind in kinds:
                    c = CONTRADICTIONS[kind](s, rng)
                    if c and c != s:
                        add(drug, sec, premise, c, CONTRADICT, kind)
                        made += 1
                    if made >= 4:
                        break
                c = p_drug(s, rng, drug, drugs)
                if c and c != s:
                    add(drug, sec, premise, c, CONTRADICT, "drug_swap")
                pool = [(o_s, o_ss) for o_s, o_ss in sections if o_s != sec]
                if pool and rng.random() < 0.95:
                    _, ss = rng.choice(pool)
                    add(drug, sec, premise, rng.choice(ss), NEUTRAL, "neutral_section")
                if rng.random() < 0.7:
                    other = data[rng.choice(list(data))]
                    _, ss = rng.choice(other)
                    n = rng.choice(ss)
                    if norm(n) != norm(s) and n not in s:
                        add(drug, sec, premise, n, NEUTRAL, "neutral_drug")
    return rows


def stratified(rows: list[dict], n: int, rng: random.Random) -> list[dict]:
    if len(rows) <= n:
        return rows
    by = defaultdict(list)
    for r in rows:
        by[r["kind"]].append(r)
    for v in by.values():
        rng.shuffle(v)
    out, kinds = [], sorted(by)
    quota = {k: n // len(kinds) for k in kinds}
    for k in kinds:
        out += by[k][:quota[k]]
    rest = [r for k in kinds for r in by[k][quota[k]:]]
    rng.shuffle(rest)
    out += rest[:n - len(out)]
    rng.shuffle(out)
    return out


def write_jsonl(path: Path, rows: list[dict]) -> str:
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha256_file(path)


def report(rows: list[dict]) -> dict:
    return {"pairs": len(rows), "by_label": dict(Counter(r["label"] for r in rows)),
            "by_kind": dict(sorted(Counter(r["kind"] for r in rows).items())),
            "drugs": len({r["drug"] for r in rows})}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-pairs", type=int, default=20000)
    ap.add_argument("--dev-pairs", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    rng = random.Random(args.seed)
    packs = {s: load_pack(s) for s in ("train", "dev", "test")}
    names = {s: set(d) for s, d in packs.items()}
    if (names["train"] & names["dev"]) or (names["train"] & names["test"]) or (names["dev"] & names["test"]):
        raise SystemExit("a label appears in two splits")
    sent_sets = {s: {norm(x) for secs in d.values() for _, ss in secs for x in ss} for s, d in packs.items()}
    drop = {"train": sent_sets["dev"] | sent_sets["test"], "dev": sent_sets["test"], "test": set()}
    out_rows = {}
    for s in ("train", "dev", "test"):
        out_rows[s] = build_split(packs[s], random.Random(f"{args.seed}:{s}"), drop[s], sorted(packs[s]))
    out_rows["dev"] = stratified(out_rows["dev"], args.dev_pairs, rng)
    out_rows["test"] = stratified(out_rows["test"], args.test_pairs, rng)
    args.out.mkdir(parents=True, exist_ok=True)
    files = {}
    for s, rows in out_rows.items():
        files[s] = {"file": f"{s}.jsonl", "sha256": write_jsonl(args.out / f"{s}.jsonl", rows), **report(rows)}
    check = stratified(out_rows["test"], 2000, random.Random(args.seed + 1))
    with (args.out / "test_human_check.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "kind", "premise", "claim", "label_auto", "human_label"])
        for i, r in enumerate(check):
            w.writerow([i, r["kind"], r["premise"], r["claim"], ["entailed", "neutral", "contradicted"][r["label"]], ""])
    split = json.loads(SPLIT_FILE.read_text())
    manifest = {
        "name": "verify_perturb", "tier": "A", "url": "scripts/build_verify_perturb.py",
        "version": f"seed-{args.seed}",
        "sha256": hashlib.sha256("".join(f["sha256"] for f in files.values()).encode()).hexdigest(),
        "licence": "Public domain (US Government), DailyMed label text; not verified",
        "licence_text": "Derived from DailyMed labels (see dailymed_labels manifest). Perturbations are generated by this repository.",
        "retrieved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": [{"path": f["file"], "sha256": f["sha256"]} for f in files.values()],
        "description": "Synthetic perturbations of real DailyMed label sentences. Report apart from external sets.",
        "labels": {"0": "entailed", "1": "neutral", "2": "contradicted"},
        "source": "data/datasets/dailymed_labels (DailyMed, see eval/benchmarks/dailymed_labels.manifest.json)",
        "source_licence": "Public domain (US Government) per the registry; NOT verified, see dailymed_labels manifest",
        "split_file": "eval/benchmarks/labels_split.json", "split_pack_sha256": split.get("pack_sha256"),
        "seed": args.seed, "generator": "scripts/build_verify_perturb.py",
        "generator_sha256": sha256_file(Path(__file__)),
        "split_note": "split by ingredient; sentences also present in a later split are removed from the earlier one",
        "drug_swap_note": "the replacement medicine is another label of the same split, not a same-class medicine",
        "human_check_csv": "data/datasets/verify_perturb/test_human_check.csv (2000 pairs, human_label column empty)",
        "splits": files, "tool_version": 1,
    }
    MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    for s, f in files.items():
        print(s, f["pairs"], f["by_label"], f["drugs"], "drugs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
