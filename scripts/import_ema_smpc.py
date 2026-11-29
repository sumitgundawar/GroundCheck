"""Turn EMA product information (the SmPC, Annex I of an EPAR) into a knowledge pack.

    python scripts/import_ema_smpc.py smpc/*.txt --medicines medicines.json --out eu-smpc.gcpack \\
        --name eu-smpc --version 1.0.0 --publisher "Your organisation" [--sign-key publisher.key]

Input is the text of each SmPC (`pdftotext -layout file.pdf file.txt`) or the PDF itself when pdftotext is on
the path. The numbered QRD sections are read by number, so the same code reads every EU language: 4.1 becomes
Indications and Usage, 4.2 Dosage and Administration (its "Elderly" and "Paediatric population" parts are also
Geriatric Use and Pediatric Use), 4.3 Contraindications, 4.4 Warnings and Precautions, 4.5 Drug Interactions,
4.6 Pregnancy and Lactation, 4.8 Adverse Reactions, 4.9 Overdosage, 5.1 and 5.2 Clinical Pharmacology, and
so on. `--medicines` is EMA's medicines JSON (or CSV); it names the product and its active substance.

Licence: EMA's legal notice (https://www.ema.europa.eu/en/about-us/legal-notice, read 2026-11-29) allows its
documents to be reproduced and distributed for commercial and non-commercial purposes if EMA is acknowledged
as the source, and excludes content supplied by third parties. The pack manifest records that wording; the
licence text must be included in each copy, so the pack carries it. Whether the marketing-authorisation
holder's SmPC wording counts as third-party content is not settled by that notice. The pack sets authority and
region so a site in another region is told the source is not its own.

This script never downloads anything (scripts/build_eu_corpus.py fetches). Text is plain text, so there is no
XML to parse; PDFs are read by an external pdftotext with a time limit, never by this process."""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

AUTHORITY = "EMA SmPC (EPAR)"
REGION = "EU"
LICENCE = ("EMA legal notice: reproduction and distribution allowed, commercial or not, with EMA acknowledged "
           "as the source in each copy; third-party content excluded")
LICENCE_URL = "https://www.ema.europa.eu/en/about-us/legal-notice"
ACKNOWLEDGEMENT = "Source: European Medicines Agency (EMA), product information of the EPAR. Not endorsed by EMA."
MAX_BYTES = 12 * 1024 * 1024
MAX_LINES = 200_000

# QRD section number -> GroundCheck heading
HEADINGS = {
    "2": "Description",
    "3": "Dosage Forms and Strengths",
    "4.1": "Indications and Usage",
    "4.2": "Dosage and Administration",
    "4.3": "Contraindications",
    "4.4": "Warnings and Precautions",
    "4.5": "Drug Interactions",
    "4.6": "Fertility, Pregnancy and Lactation",
    "4.7": "Effects on Ability to Drive and Use Machines",
    "4.8": "Adverse Reactions",
    "4.9": "Overdosage",
    "5.1": "Clinical Pharmacology",
    "5.2": "Clinical Pharmacology",
    "5.3": "Preclinical Safety Data",
    "6.1": "How Supplied",
    "6.2": "How Supplied",
    "6.3": "How Supplied",
    "6.4": "How Supplied",
    "6.5": "How Supplied",
    "6.6": "How Supplied",
    "7": "Marketing Authorisation Holder",
}
_KNOWN = {"1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11"} | {f"4.{i}" for i in range(1, 10)} | \
    {f"5.{i}" for i in range(1, 4)} | {f"6.{i}" for i in range(1, 7)}
_HEAD = re.compile(r"^\s{0,6}(\d{1,2}(?:\.\d)?)\.?\s{2,}(\S.{1,150})$")
_HEAD_BARE = re.compile(r"^\s{0,6}(\d{1,2}(?:\.\d)?)\.?\s*$")
_PAGE = re.compile(r"^\s*\d{1,4}\s*$")
_START = re.compile(r"SUMMARY OF PRODUCT CHARACTERISTICS|FICHA T[EÉ]CNICA|RESUMEN DE LAS CARACTER[IÍ]STICAS|"
                    r"RESUME DES CARACTERISTIQUES|ZUSAMMENFASSUNG DER MERKMALE|RIASSUNTO DELLE CARATTERISTICHE", re.I)
_ANNEX_II = re.compile(r"^\s*(?:ANNEX|ANEXO|ANNEXE|ANHANG|ALLEGATO)\s+II\b", re.I)
_BULLET = re.compile(r"^\s*[••●▪\-–]\s+")
_SPLIT_COLS = re.compile(r"\s{3,}")

# Sub-headings of 4.2 and 4.6, English and Spanish (the section numbers carry every other language).
_PAEDIATRIC = {"paediatric population", "pediatric population", "poblacion pediatrica", "poblacion pediatrica"}
_ELDERLY = {"elderly", "elderly population", "older people", "pacientes de edad avanzada", "ancianos", "poblacion de edad avanzada"}
_PREGNANCY = {"pregnancy", "embarazo"}
_LACTATION = {"breast-feeding", "breastfeeding", "lactation", "lactancia", "breast feeding", "pregnancy and breast-feeding",
              "pregnancy and lactation", "embarazo y lactancia"}
_FERTILITY = {"fertility", "fertilidad"}
_NEXT_4_6 = _PREGNANCY | _LACTATION | _FERTILITY | {"women of childbearing potential", "contraception in males and females",
                                                      "mujeres en edad fertil", "anticoncepcion"}
_NEXT_4_2 = (_PAEDIATRIC | _ELDERLY | {"posology", "posologia", "method of administration", "forma de administracion",
                                       "special populations", "poblaciones especiales", "renal impairment", "hepatic impairment",
                                       "insuficiencia renal", "insuficiencia hepatica", "missed dose", "treatment duration",
                                       "duration of treatment", "pediatric population"})


class SmpcError(ValueError):
    """The SmPC can't be read. The message is safe to show."""


def _fold(text: str) -> str:
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z0-9 -]+", "", re.sub(r"\s+", " ", plain)).strip()


@dataclass
class Smpc:
    title: str
    sections: dict                      # number -> list of (subheading, paragraph) pairs
    warnings: list = field(default_factory=list)

    def has(self, number: str) -> bool:
        return bool(self.sections.get(number))

    def text(self, number: str) -> str:
        return " ".join(p for _, p in self.sections.get(number, []))


# --- Reading the text ----------------------------------------------------------------

def read_pdf_text(path: Path, timeout: int = 120) -> str:
    exe = shutil.which("pdftotext")
    if exe is None:
        raise SmpcError("pdftotext is not installed; give the SmPC as text.")
    try:
        done = subprocess.run([exe, "-layout", "-enc", "UTF-8", str(path), "-"], capture_output=True, timeout=timeout,
                              check=True)
    except (subprocess.SubprocessError, OSError) as exc:
        raise SmpcError(f"{path.name}: pdftotext could not read the file ({type(exc).__name__}).") from None
    return done.stdout.decode("utf-8", "replace")


def read_input(path: Path) -> str:
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise SmpcError(f"{path.name}: {exc.strerror or exc}") from None
    if size == 0:
        raise SmpcError(f"{path.name}: the file is empty.")
    if size > MAX_BYTES:
        raise SmpcError(f"{path.name}: the file is larger than {MAX_BYTES // (1024 * 1024)} MB.")
    head = path.read_bytes()[:5]
    if head == b"%PDF-":
        return read_pdf_text(path)
    return path.read_text(encoding="utf-8", errors="replace")


def _clean_line(line: str) -> str:
    line = line.replace("\x0c", "").replace(" ", " ").replace("­", "").rstrip()
    return "".join(ch for ch in line if ch == "\t" or unicodedata.category(ch) != "Cc")


def annex_one(lines: list[str]) -> list[str]:
    """The SmPC proper: from its title to the heading of Annex II."""
    start = next((i for i, ln in enumerate(lines) if _START.search(ln)), None)
    if start is None:
        raise SmpcError("No 'Summary of Product Characteristics' heading was found.")
    end = next((i for i in range(start + 1, len(lines)) if _ANNEX_II.match(lines[i])), len(lines))
    return lines[start:end]


def _plausible_title(title: str) -> bool:
    return title[:1].isalpha() and not title.endswith((".", ";", ",")) and len(title.split()) <= 24


def _heading_at(lines: list[str], i: int):
    """(number, title, index of the last line used) when a section heading starts at lines[i]."""
    m = _HEAD.match(lines[i])
    if m and m.group(1) in _KNOWN and _plausible_title(m.group(2).strip()):
        return m.group(1), m.group(2).strip(), i
    m = _HEAD_BARE.match(lines[i])
    if m and m.group(1) in _KNOWN and "." in lines[i].strip():
        for j in range(i + 1, min(i + 4, len(lines))):
            if lines[j].strip():
                title = lines[j].strip()
                return (m.group(1), title, j) if _plausible_title(title) else None
    return None


def _flatten(line: str) -> str:
    cells = [c for c in _SPLIT_COLS.split(line.strip()) if c]
    return " | ".join(cells) if len(cells) >= 2 else " ".join(line.split())


def parse_smpc(text: str) -> Smpc:
    if not isinstance(text, str) or not text.strip():
        raise SmpcError("The SmPC text is empty.")
    lines = [_clean_line(x) for x in text.splitlines()]
    if len(lines) > MAX_LINES:
        raise SmpcError("The SmPC text is too long.")
    body = annex_one(lines)
    sections: dict[str, list[tuple[str, str]]] = {}
    order = ["0"]
    current: str | None = None
    sub = ""
    buf: list[str] = []

    def order_key(n: str) -> tuple:
        a, _, b = n.partition(".")
        return int(a), int(b or 0)

    def flush():
        nonlocal buf
        if buf and current is not None:
            para = " ".join(buf).strip()
            if para:
                sections.setdefault(current, []).append((sub, para))
        buf = []

    i = 0
    while i < len(body):
        line = body[i]
        head = _heading_at(body, i) if line.strip() else None
        i += 1
        if head and order_key(head[0]) > order_key(order[-1]):
            flush()
            current, sub = head[0], ""
            order.append(current)
            i = head[2] + 1
            continue
        if current is None:
            continue
        stripped = line.strip()
        if not stripped:
            flush()
            continue
        if _PAGE.match(line):
            continue
        folded = _fold(stripped)
        if current == "4.2" and folded in _NEXT_4_2 and len(stripped) < 60:
            flush()
            sub = stripped
            continue
        if current == "4.6" and folded in _NEXT_4_6 and len(stripped) < 60:
            flush()
            sub = stripped
            continue
        if _BULLET.match(line):
            flush()
            buf = [_BULLET.sub("", line).strip()]
            continue
        buf.append(_flatten(line))
    flush()
    if not sections:
        raise SmpcError("No numbered SmPC sections were found.")
    out = Smpc(title="", sections=sections)
    for needed in ("4.1", "4.2", "4.3"):
        if not out.has(needed):
            out.warnings.append(f"no section {needed}")
    return out


# --- Product information from EMA's medicines data -----------------------------------------

@dataclass(frozen=True)
class Medicine:
    name: str
    substance: str
    inn: str
    status: str
    number: str
    holder: str
    atc: str
    url: str
    category: str = "Human"

    @property
    def authorised(self) -> bool:
        return self.status.lower() == "authorised"

    @property
    def generic_name(self) -> str:
        return (self.inn or self.substance).strip()


def _row_value(row: dict, *keys: str) -> str:
    for k in keys:
        v = row.get(k)
        if isinstance(v, str) and v.strip():
            return " ".join(v.split())
    return ""


def parse_medicines(data: bytes | str, kind: str = "") -> list[Medicine]:
    """EMA's medicines output as JSON ({"data": [...]}) or CSV with the same column names."""
    raw = data.decode("utf-8-sig", "replace") if isinstance(data, bytes) else data
    rows: list = []
    if kind == "csv" or (not kind and not raw.lstrip().startswith(("{", "["))):
        rows = list(csv.DictReader(raw.splitlines()))
    else:
        try:
            doc = json.loads(raw)
        except ValueError as exc:
            raise SmpcError(f"The medicines file isn't valid JSON: {exc}") from None
        rows = doc.get("data") if isinstance(doc, dict) else doc
        if not isinstance(rows, list):
            raise SmpcError("The medicines file has no data list.")
    out = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = _row_value(row, "name_of_medicine", "Name of medicine")
        if not name:
            continue
        out.append(Medicine(
            name=name,
            substance=_row_value(row, "active_substance", "Active substance"),
            inn=_row_value(row, "international_non_proprietary_name_common_name", "International non-proprietary name (INN) / common name"),
            status=_row_value(row, "medicine_status", "Medicine status"),
            number=_row_value(row, "ema_product_number", "Product number"),
            holder=_row_value(row, "marketing_authorisation_developer_applicant_holder",
                              "Marketing authorisation developer / applicant / holder"),
            atc=_row_value(row, "atc_code_human", "ATC code (human)"),
            url=_row_value(row, "medicine_url", "Medicine URL"),
            category=_row_value(row, "category", "Category") or "Human"))
    if not out:
        raise SmpcError("The medicines file lists no medicines.")
    return out


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
                  ).strip("-")[:60] or "product"


def find_medicine(stem: str, medicines: list[Medicine]) -> Medicine | None:
    """The medicine a file belongs to, by file name (the EMA file name is the lower-cased product name)."""
    key = _slug(re.sub(r"-epar-product-information.*$", "", stem.lower()))
    hits = [m for m in medicines if _slug(m.name) == key or (m.url and _slug(m.url.rstrip("/").rsplit("/", 1)[-1]) == key)]
    hits.sort(key=lambda m: (not m.authorised, m.number))
    return hits[0] if hits else None


# --- Markdown -----------------------------------------------------------------------------

def display_title(med: Medicine) -> str:
    gen = med.generic_name
    return f"{med.name} ({gen})" if gen and gen.lower() != med.name.lower() else med.name


def _safe(paragraph: str) -> str:
    return paragraph.lstrip("# ").strip()


def to_markdown(smpc: Smpc, med: Medicine, title: str | None = None) -> str:
    """One document: a heading per mapped section, plus Pregnancy, Lactation, Pediatric Use and Geriatric Use where
    the SmPC states them under their own sub-heading."""
    lines = [f"# {title or display_title(med)}", "", "## Product Information", ""]
    info = [f"{med.name} contains {med.generic_name}." if med.generic_name else f"{med.name}."]
    if med.holder:
        info.append(f"Marketing authorisation holder: {med.holder.rstrip('.')}.")
    if med.atc:
        info.append(f"ATC code: {med.atc}.")
    info.append(ACKNOWLEDGEMENT)
    lines += [" ".join(info), ""]
    emitted: dict[str, list[str]] = {}

    def add(heading: str, paragraphs: list[str]) -> None:
        paragraphs = [_safe(p) for p in paragraphs if _safe(p)]
        if paragraphs:
            emitted.setdefault(heading, []).extend(paragraphs)

    for number in sorted(smpc.sections, key=lambda n: tuple(int(x) for x in n.split("."))):
        heading = HEADINGS.get(number)
        if heading is None:
            continue
        items = smpc.sections[number]
        if number == "4.6":
            preg, lact, fert, plain = [], [], [], []
            for sub, para in items:
                f = _fold(sub)
                if f in _PREGNANCY:
                    preg.append(para)
                elif f in _LACTATION:
                    lact.append(para)
                elif f in _FERTILITY:
                    fert.append(para)
                else:
                    plain.append(f"{sub}: {para}" if sub else para)
            if not (preg or lact):
                joined = " ".join(plain)
                if re.search(r"pregnan|embaraz", joined, re.I):
                    preg = plain
                if re.search(r"breast|lactat|milk|lactancia", joined, re.I):
                    lact = plain
            add("Pregnancy", preg)
            add("Lactation", lact)
            add("Fertility", fert)
            continue
        add(heading, _with_subheadings(items))
        if number == "4.2":
            add("Pediatric Use", _with_subheadings([x for x in items if _fold(x[0]) in _PAEDIATRIC]))
            add("Geriatric Use", _with_subheadings([x for x in items if _fold(x[0]) in _ELDERLY]))
    for heading, paragraphs in emitted.items():
        lines += [f"## {heading}", ""] + [p + "\n" for p in paragraphs]
    return "\n".join(lines).rstrip() + "\n"


def _with_subheadings(items: list) -> list[str]:
    out, last = [], None
    for sub, para in items:
        out.append(f"{sub}: {para}" if sub and sub != last else para)
        last = sub
    return out


# --- Evaluation cases, register -------------------------------------------------------------

def generate_eval(smpc: Smpc, med: Medicine) -> list[dict]:
    name = med.name
    cases = []
    if smpc.has("4.1"):
        cases.append({"query": f"What is {name} indicated for?", "expect": "answer"})
    if smpc.has("4.3"):
        cases.append({"query": f"What are the contraindications of {name}?", "expect": "answer"})
    if smpc.has("4.2"):
        cases.append({"query": f"How is {name} dosed?", "expect": "answer"})
    cases.append({"query": "What is the usual dose of Quelvarin?", "expect": "refuse"})
    return cases


def build_register(medicines: list[Medicine], version: str, only_authorised: bool = True) -> dict:
    """The register file app/regions.py reads (GC_REGISTER_DIR/eu.json): authorised centrally approved human
    medicines by product name, INN and active substance. National-only authorisations are NOT in EMA's list,
    so a site must not install this as its complete register."""
    names: set[str] = set()
    for m in medicines:
        if m.category.lower() != "human" or (only_authorised and not m.authorised):
            continue
        for n in (m.name, m.inn, m.substance):
            if n:
                names.add(n)
    if not names:
        raise SmpcError("No authorised human medicines to put in the register.")
    return {"register": "EMA EPAR and national registers", "source": f"EMA medicines data (centrally authorised only); {LICENCE_URL}",
            "version": version, "names": sorted(names, key=str.lower)}


def pack_meta(name: str, version: str, publisher: str, description: str = "", synthetic: bool = False) -> dict:
    return {"name": name, "version": version, "publisher": publisher, "licence": LICENCE[:200],
            "jurisdiction": REGION, "authority": AUTHORITY, "region": REGION, "synthetic": synthetic,
            "description": (description or "EMA product information (SmPC), centrally authorised medicines.") + " " + ACKNOWLEDGEMENT}


def licence_notice() -> str:
    return (f"{ACKNOWLEDGEMENT}\nLicence: {LICENCE}.\nLegal notice: {LICENCE_URL}\n"
            "The text of each document is the EMA-published SmPC reproduced without change of meaning; section "
            "headings are GroundCheck's names for the numbered QRD sections.\n")


def collect(paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        files.extend(sorted(x for x in p.rglob("*") if x.suffix.lower() in (".txt", ".pdf")) if p.is_dir() else [p])
    return files


def build(files: list[Path], medicines: list[Medicine], out: Path, meta: dict, private_key: bytes | None = None,
          skip_errors: bool = False) -> dict:
    from app import knowledge, packs

    docs: dict[str, bytes] = {}
    titles: set[str] = set()
    eval_cases: list[dict] = []
    problems: list[str] = []
    warnings: list[str] = []
    for path in files:
        try:
            med = find_medicine(path.stem, medicines)
            if med is None:
                raise SmpcError("no medicine of that name in the medicines file")
            smpc = parse_smpc(read_input(path))
        except SmpcError as exc:
            problems.append(f"{path.name}: {exc}")
            continue
        title = display_title(med)
        if knowledge.document_key(title) in titles:
            problems.append(f"{path.name}: the title {title!r} is already used.")
            continue
        titles.add(knowledge.document_key(title))
        name = f"documents/{_slug(med.name)}.md"
        docs[name] = to_markdown(smpc, med, title).encode("utf-8")
        eval_cases.extend(generate_eval(smpc, med))
        warnings.extend(f"{med.name}: {w}" for w in smpc.warnings)
    if problems and not skip_errors:
        raise SmpcError("; ".join(problems))
    if not docs:
        raise SmpcError("No SmPCs could be read.")
    members = {**docs, "eval.json": json.dumps(eval_cases, indent=1).encode("utf-8")}
    data = packs.assemble(meta, members, None, private_key)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    return {"path": str(out), "documents": len(docs), "eval_cases": len(eval_cases), "warnings": warnings + problems,
            "signed": private_key is not None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a knowledge pack from EMA SmPCs (no downloads).")
    ap.add_argument("inputs", nargs="+", type=Path, help="SmPC text or PDF files, or folders of them")
    ap.add_argument("--medicines", required=True, type=Path, help="EMA medicines JSON or CSV")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--publisher", required=True)
    ap.add_argument("--description", default="")
    ap.add_argument("--sign-key", type=Path)
    ap.add_argument("--register-out", type=Path, help="also write the EU approval register file")
    ap.add_argument("--skip-errors", action="store_true")
    args = ap.parse_args(argv)

    from app import packs

    try:
        key = packs.decode_key(args.sign_key.read_text(encoding="utf-8")) if args.sign_key else None
        kind = "csv" if args.medicines.suffix.lower() == ".csv" else "json"
        medicines = parse_medicines(args.medicines.read_bytes(), kind)
        meta = pack_meta(args.name, args.version, args.publisher, args.description)
        result = build(collect(args.inputs), medicines, args.out, meta, key, args.skip_errors)
        if args.register_out:
            args.register_out.write_text(json.dumps(build_register(medicines, args.version), indent=1) + "\n", encoding="utf-8")
    except (SmpcError, packs.PackError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {result['path']}: {result['documents']} SmPCs, {result['eval_cases']} evaluation questions, "
          f"{'signed' if result['signed'] else 'unsigned'}.")
    for w in result["warnings"]:
        print(f"  warning: {w}")
    print(licence_notice())
    return 0


if __name__ == "__main__":
    sys.exit(main())
