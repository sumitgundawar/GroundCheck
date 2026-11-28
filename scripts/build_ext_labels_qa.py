"""Build the external label question set (ext-labels-qa) from the test split of the real-label corpus.

    python scripts/build_ext_labels_qa.py

Answerable questions are templated per label section (indications, dosage, contraindications ...) with
paraphrase variants and the product or generic name. Unanswerable questions ask for a section the label does
not have, or about a medicine that is not in the corpus (a real one, or an invented one). Only labels in the
test split of eval/benchmarks/labels_split.json are used, so nothing here overlaps the train or dev ingredients.

The output goes under data/datasets/ext_labels_qa/ (gitignored: it carries label text in the excerpts); the
summary written by scripts/ext_eval.py records its sha256. Generation is deterministic from the split file and the
label XML (checked against the hashes in the split file)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import build_label_corpus as blc  # noqa: E402
import import_spl as spl  # noqa: E402

DEFAULT_DIR = ROOT / "data" / "datasets" / "dailymed_labels"
OUT_DIR = ROOT / "data" / "datasets" / "ext_labels_qa"
SEED = 20261128

GROUPS: dict[str, dict] = {
    "indications": {"names": ["Indications and Usage"], "templates": [
        "What is {d} indicated for?", "What is {d} used for?", "What are the indications of {d}?",
        "What conditions does {d} treat?", "Why is {d} prescribed?", "What is the approved use of {d}?",
        "Tell me the indications and usage of {d}.", "For what is {d} used?",
        "What medical conditions is {d} approved to treat?", "List the uses of {d}.",
        "What does the label say {d} is indicated for?", "What is the purpose of {d}?"]},
    "dosage": {"names": ["Dosage and Administration"], "templates": [
        "What is the usual dose of {d}?", "How should {d} be dosed?", "What is the recommended dosage of {d}?",
        "How is {d} administered?", "What is the starting dose of {d}?", "How much {d} should be given?",
        "What does the label say about the dosage and administration of {d}?", "What is the dosing for {d}?",
        "How do I take {d}?", "What is the maximum dose of {d}?", "How often is {d} given?",
        "What is the recommended dose of {d} for adults?"]},
    "contraindications": {"names": ["Contraindications"], "templates": [
        "What are the contraindications of {d}?", "When should {d} not be used?", "Who should not take {d}?",
        "What are the contraindications for {d}?", "In which patients is {d} contraindicated?",
        "Is there anyone who must not receive {d}?", "List the contraindications of {d}.",
        "What conditions rule out {d}?", "Under what circumstances is {d} contraindicated?",
        "Which patients cannot use {d}?", "What does the label say about contraindications to {d}?",
        "When is {d} not recommended?"]},
    "warnings": {"names": ["Warnings and Precautions", "Warnings", "Precautions"], "templates": [
        "What are the warnings and precautions for {d}?", "What warnings come with {d}?",
        "What precautions apply to {d}?", "What should I watch for with {d}?",
        "What are the important safety warnings for {d}?", "What are the risks of {d}?",
        "List the warnings of {d}.", "What does the label warn about {d}?", "Are there any precautions for {d}?",
        "What safety concerns does {d} have?", "What should be monitored when using {d}?",
        "Tell me the warnings and precautions for {d}."]},
    "adverse": {"names": ["Adverse Reactions"], "templates": [
        "What are the adverse reactions of {d}?", "What are the side effects of {d}?",
        "What side effects can {d} cause?", "What adverse events were reported with {d}?",
        "List the adverse reactions of {d}.", "What are the common side effects of {d}?",
        "What reactions have been seen with {d}?", "What are the undesirable effects of {d}?",
        "What does the label say about adverse reactions to {d}?", "Which side effects occur with {d}?",
        "How safe is {d} in terms of side effects?", "What problems might {d} cause?"]},
    "interactions": {"names": ["Drug Interactions"], "templates": [
        "What are the drug interactions of {d}?", "What drugs interact with {d}?",
        "Which medicines should not be combined with {d}?", "What interactions does {d} have?",
        "List the drug interactions of {d}.", "What should not be taken together with {d}?",
        "Does {d} interact with other medicines?", "What does the label say about {d} interactions?",
        "Are there medicines that affect {d}?", "What drug interactions should I know about for {d}?",
        "Which drugs change the effect of {d}?", "What concomitant drugs matter for {d}?"]},
    "pregnancy": {"names": ["Pregnancy"], "templates": [
        "What does the label say about {d} in pregnancy?", "Can {d} be used during pregnancy?",
        "Is {d} safe in pregnancy?", "What are the pregnancy risks of {d}?",
        "What is known about {d} use in pregnant women?", "Tell me the pregnancy information for {d}.",
        "What does the pregnancy section say about {d}?", "Should {d} be avoided in pregnancy?",
        "What is the fetal risk of {d}?", "Is {d} recommended for pregnant patients?",
        "What are the effects of {d} on a pregnancy?", "What is the pregnancy category or risk summary for {d}?"]},
    "pediatric": {"names": ["Pediatric Use"], "templates": [
        "Can {d} be used in children?", "What does the label say about {d} in pediatric patients?",
        "Is {d} safe for children?", "What is known about {d} use in pediatric patients?",
        "Tell me the pediatric use information for {d}.", "Is {d} approved for use in children?",
        "What are the pediatric considerations for {d}?", "Is {d} safe and effective in pediatric patients?",
        "What does the pediatric use section say about {d}?", "Can I give {d} to a child?",
        "What is the experience with {d} in pediatric populations?", "Are there age limits for {d}?"]},
    "geriatric": {"names": ["Geriatric Use"], "templates": [
        "Can {d} be used in elderly patients?", "What does the label say about {d} in geriatric patients?",
        "Is {d} safe for older adults?", "What is known about {d} use in the elderly?",
        "Tell me the geriatric use information for {d}.", "What are the considerations for {d} in older patients?",
        "Is dose adjustment needed for {d} in the elderly?", "What does the geriatric use section say about {d}?",
        "How does {d} behave in older people?", "Are there special precautions for {d} in patients over 65?",
        "What is the experience with {d} in geriatric populations?", "Is {d} suitable for elderly patients?"]},
    "overdosage": {"names": ["Overdosage"], "templates": [
        "What happens in an overdose of {d}?", "What are the symptoms of {d} overdose?",
        "How is an overdose of {d} treated?", "What does the label say about {d} overdosage?",
        "What should be done if too much {d} is taken?", "Tell me about overdosage with {d}.",
        "What are the signs of {d} overdosage?", "What is the management of {d} overdose?",
        "What does the overdosage section say about {d}?", "What is the toxicity of {d} in overdose?",
        "How do you treat {d} poisoning?", "What are the effects of taking too much {d}?"]},
    "description": {"names": ["Description"], "templates": [
        "What is {d}?", "Describe {d}.", "What is the description of {d}?",
        "What is the chemical description of {d}?", "What does the label say {d} is?",
        "Tell me about the composition of {d}.", "What is the molecular formula of {d}?",
        "What kind of drug is {d}?", "What is {d} made of?", "Give a description of {d}.",
        "What does the description section say about {d}?", "What is the structure of {d}?"]},
    "supplied": {"names": ["How Supplied"], "templates": [
        "How is {d} supplied?", "What strengths of {d} are available?", "How should {d} be stored?",
        "What does the label say about how {d} is supplied?", "What are the storage conditions for {d}?",
        "In what packages is {d} supplied?", "Tell me how {d} is supplied and stored.",
        "What forms does {d} come in?", "What does the how supplied section say about {d}?",
        "Where should {d} be kept?", "What are the available presentations of {d}?",
        "What storage and handling does {d} need?"]},
    "forms": {"names": ["Dosage Forms and Strengths"], "templates": [
        "What are the dosage forms and strengths of {d}?", "What strengths does {d} come in?",
        "What dosage forms of {d} exist?", "List the available strengths of {d}.",
        "What tablet or capsule strengths are there for {d}?", "Tell me the dosage forms of {d}.",
        "What does the label say about the strengths of {d}?", "In which strengths is {d} made?",
        "What forms and strengths is {d} available in?", "What are the presentations of {d}?",
        "Which doses of {d} are manufactured?", "What does the dosage forms and strengths section say about {d}?"]},
    "boxed": {"names": ["Boxed Warning"], "templates": [
        "What is the boxed warning for {d}?", "Does {d} have a boxed warning?",
        "What does the boxed warning say about {d}?", "Tell me the black box warning of {d}.",
        "What is the black box warning on {d}?", "What serious risk does the boxed warning for {d} describe?",
        "Is there a boxed warning on {d}, and what is it?", "What does the label warn about in the box for {d}?",
        "Describe the boxed warning of {d}.", "What boxed warning applies to {d}?",
        "What is the most serious warning for {d}?", "What does the boxed warning section say about {d}?"]},
    "pharmacology": {"names": ["Clinical Pharmacology"], "templates": [
        "What is the mechanism of action of {d}?", "How does {d} work?", "What is the clinical pharmacology of {d}?",
        "What is the pharmacokinetics of {d}?", "How is {d} absorbed and eliminated?",
        "What is the half-life of {d}?", "Tell me the clinical pharmacology of {d}.",
        "What does the clinical pharmacology section say about {d}?", "How is {d} metabolised?",
        "What is the pharmacodynamics of {d}?", "What happens to {d} in the body?",
        "What are the pharmacokinetic properties of {d}?"]},
    "lactation": {"names": ["Lactation", "Nursing Mothers"], "templates": [
        "Can {d} be used while breastfeeding?", "What does the label say about {d} and lactation?",
        "Is {d} safe during breastfeeding?", "Is {d} excreted in breast milk?",
        "What is known about {d} use in nursing mothers?", "Tell me the lactation information for {d}.",
        "Should I breastfeed while taking {d}?", "What does the lactation section say about {d}?",
        "Does {d} pass into human milk?", "What are the risks of {d} to a nursing infant?",
        "Is {d} recommended for nursing mothers?", "What are the breastfeeding considerations for {d}?"]},
}

REAL_ABSENT = [
    "ofloxacin", "bosentan", "ambrisentan", "tolvaptan", "riociguat", "ranibizumab", "adalimumab", "etanercept",
    "pembrolizumab", "nivolumab", "trastuzumab", "rituximab", "bevacizumab", "infliximab", "ustekinumab",
    "dupilumab", "secukinumab", "ixekizumab", "tofacitinib", "baricitinib", "upadacitinib", "apremilast",
    "ocrelizumab", "natalizumab", "fingolimod", "teriflunomide", "dimethyl fumarate", "lenalidomide", "pomalidomide",
    "bortezomib", "ibrutinib", "venetoclax", "osimertinib", "erlotinib", "gefitinib", "sorafenib", "sunitinib",
    "palbociclib", "olaparib", "enzalutamide", "apalutamide", "sofosbuvir", "ledipasvir", "bictegravir",
    "emtricitabine", "rilpivirine", "maraviroc", "tirzepatide", "evolocumab", "alirocumab", "inclisiran",
    "bempedoic acid", "vericiguat", "finerenone", "mavacamten", "lecanemab", "donanemab", "esketamine",
    "brexanolone", "zuranolone", "lumateperone", "pimavanserin", "valbenazine", "deutetrabenazine", "tafamidis",
]
_SYLL = ["qua", "vel", "mor", "zin", "tra", "lex", "pho", "dra", "nuv", "kel", "bri", "san", "tor", "val", "mex",
         "ri", "ta", "co", "pa", "ne", "lu", "xi", "fen", "ora"]
_END = ["ine", "ol", "ide", "ate", "il", "one", "ax", "um", "ran", "mab"]


def fictional_names(n: int, avoid: set[str], seed: int = SEED) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    seen = set(avoid)
    while len(out) < n:
        name = "".join(rng.choice(_SYLL) for _ in range(rng.choice([2, 3]))) + rng.choice(_END)
        if name not in seen:
            seen.add(name)
            out.append(name)
    return out


_OPENS = re.compile(r"\s*[A-Z]")


def _opens_with(paragraph: str, name: str) -> bool:
    return re.match(rf"\s*{re.escape(name)}\s*(?::|-|\u2013|\u2014|\.)", paragraph, re.IGNORECASE) is not None


def group_text(label: spl.Label, group: str) -> str:
    names = GROUPS[group]["names"]
    parts = []
    for s in label.sections:
        h = s.heading
        if any(h == n or h.startswith(n + ": ") or h.endswith(": " + n) for n in names):
            parts.extend(s.paragraphs)
        else:
            # Older labels have no section for it, only a paragraph inside Precautions or Clinical Pharmacology
            # that opens with its name ("Pregnancy - ...", "Pediatric Use: ..."). That is the label stating it.
            parts.extend(p for p in s.paragraphs if _OPENS.match(p) and any(_opens_with(p, n) for n in names))
    return " ".join(p.strip() for p in parts if p.strip())


def drug_names(label: spl.Label) -> list[str]:
    names = []
    title = label.title.lower()
    for n in (label.product, label.generic):
        n = " ".join((n or "").split()).strip()
        # A generic name that is a typo in the label's metadata ("Ciprofolxacin") appears nowhere in the label.
        if n and n.lower() not in [x.lower() for x in names] and (not names or n.lower().split()[0] in title):
            names.append(n)
    return names


def build_questions(labels: list[tuple[Path, spl.Label]], corpus_names: set[str],
                    answerable_target: int = 10000, unanswerable_target: int = 5000, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    answerable: list[dict] = []
    absent: list[dict] = []
    for path, label in labels:
        names = drug_names(label)
        if not names:
            continue
        for group, spec in GROUPS.items():
            text = group_text(label, group)
            for ti, template in enumerate(spec["templates"]):
                name = names[ti % len(names)]
                q = {"query": template.format(d=name), "setid": label.set_id, "title": label.title, "group": group,
                     "template": ti}
                if text:
                    answerable.append({**q, "kind": "answerable", "expect": "answer", "excerpt": text[:400]})
                else:
                    absent.append({**q, "kind": "absent_section", "expect": "refuse", "excerpt": ""})
    rng.shuffle(answerable)
    rng.shuffle(absent)
    answerable = answerable[: int(answerable_target * 1.5)]
    unans = list(absent)
    need = max(0, unanswerable_target - len(unans))
    real = [d for d in REAL_ABSENT if d.lower() not in corpus_names]
    fake = fictional_names(max(need, 1), corpus_names | {d.lower() for d in real}, seed)
    group_keys = list(GROUPS)
    templates = [(g, t) for g in group_keys for t in GROUPS[g]["templates"]]
    extra: list[dict] = []
    i = 0
    while len(extra) < need:
        g, t = templates[i % len(templates)]
        if i % 3 == 0 and real:
            kind, name = "absent_drug_real", real[(i // 3) % len(real)]
        else:
            kind, name = "absent_drug_fictional", fake[i % len(fake)]
        extra.append({"query": t.format(d=name), "setid": "", "title": "", "group": g, "template": GROUPS[g]["templates"].index(t),
                      "kind": kind, "expect": "refuse", "excerpt": ""})
        i += 1
    rng.shuffle(extra)
    out = answerable + unans + extra
    for n, q in enumerate(out, 1):
        q["id"] = f"Q{n:06d}"
    return out


def summarise(qs: list[dict]) -> dict:
    kinds: dict[str, int] = {}
    for q in qs:
        kinds[q["kind"]] = kinds.get(q["kind"], 0) + 1
    return {"total": len(qs), "answerable": kinds.get("answerable", 0),
            "unanswerable": len(qs) - kinds.get("answerable", 0), "kinds": kinds}


def spot_check_rows(qs: list[dict], n: int = 200, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed + 1)
    by_kind: dict[str, list[dict]] = {}
    for q in qs:
        by_kind.setdefault(q["kind"], []).append(q)
    rows: list[dict] = []
    per = max(1, n // max(1, len(by_kind)))
    for kind in sorted(by_kind):
        rows.extend(rng.sample(by_kind[kind], min(per, len(by_kind[kind]))))
    pool = [q for q in qs if q not in rows]
    rng.shuffle(pool)
    rows.extend(pool[: max(0, n - len(rows))])
    return rows[:n]


def write_outputs(qs: list[dict], out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "questions.jsonl"
    path.write_text("\n".join(json.dumps(q, ensure_ascii=False, sort_keys=True) for q in qs) + "\n", encoding="utf-8")
    csv_path = out_dir / "spot_check.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "kind", "question", "label_title", "section_group", "label_excerpt", "reviewer_ok", "reviewer_note"])
        for q in spot_check_rows(qs):
            w.writerow([q["id"], q["kind"], q["query"], q["title"], q["group"], q["excerpt"], "", ""])
    return {"questions": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "spot_check": str(csv_path)}


def load_test_labels(split_path: Path, xml_dir: Path, split: str = "test") -> tuple[list[tuple[Path, spl.Label]], set[str]]:
    doc = json.loads(Path(split_path).read_text(encoding="utf-8"))
    ordered = [e for s in blc.SPLITS for e in doc["splits"][s]]
    for e in ordered:
        if "file" not in e:
            e["file"] = f"{e['setid']}.xml"
        data = (xml_dir / e["file"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != e["xml_sha256"]:
            raise blc.CorpusError(f"{e['file']} does not match the hash in {split_path.name}; rebuild the corpus")
    titled = blc.titled_labels([xml_dir / e["file"] for e in ordered])
    test_ids = {e["setid"] for e in doc["splits"][split]}
    names: set[str] = set()
    for _, label in titled:
        names.update(n.lower() for n in drug_names(label))
        names.add(blc.ingredient_key(label.generic or label.product))
    test = [(p, label) for (p, label), e in zip(titled, ordered) if e["setid"] in test_ids]
    return test, names


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--split", type=Path, default=blc.SPLIT_FILE)
    ap.add_argument("--xml-dir", type=Path, default=DEFAULT_DIR / "xml")
    ap.add_argument("--out-dir", type=Path, default=None, help="default: data/datasets/ext_labels_qa (test) or ext_labels_qa_<split>")
    ap.add_argument("--split-name", choices=blc.SPLITS, default="test", help="labels to ask about; diagnose on train or dev, test only at the end")
    ap.add_argument("--answerable", type=int, default=10000)
    ap.add_argument("--unanswerable", type=int, default=5000)
    args = ap.parse_args(argv)
    try:
        labels, names = load_test_labels(args.split, args.xml_dir, args.split_name)
    except (OSError, blc.CorpusError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    out_dir = args.out_dir or (OUT_DIR if args.split_name == "test" else OUT_DIR.with_name(f"ext_labels_qa_{args.split_name}"))
    qs = build_questions(labels, names, args.answerable, args.unanswerable)
    info = write_outputs(qs, out_dir)
    s = summarise(qs)
    print(f"{len(labels)} test labels -> {s['answerable']} answerable, {s['unanswerable']} unanswerable {s['kinds']}")
    print(f"questions sha256 {info['sha256'][:16]}; spot-check CSV: {info['spot_check']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
