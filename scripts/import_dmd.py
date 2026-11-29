"""Turn the NHS dictionary of medicines and devices (dm+d) into a UK name and strength pack and approval register.

    python scripts/import_dmd.py dmd_release_dir/ --out uk-dmd.gcpack --name uk-dmd --version 1.0.0 \\
        --publisher "Your organisation" --licence "..." [--register-out uk.json] [--sign-key publisher.key]

Input is a folder (or files) from a dm+d release: the VTM, VMP, AMP, ingredient and lookup XML files
(f_vtm2_*.xml, f_vmp2_*.xml, f_amp2_*.xml, f_ingredient2_*.xml, f_lookup2_*.xml). The release comes from NHS
TRUD, which needs an account, so this script never downloads anything. Read the licence on the TRUD item
before distributing anything built from it. The element names follow the dm+d data model as published; this
importer has been exercised on a small synthetic file of that shape, not on a real release.

Each virtual therapeutic moiety (the ingredient, e.g. paracetamol) becomes one document listing its virtual
medicinal products with their strengths, forms and routes and its branded products. That is a list of what
exists, not dosing advice: dm+d has no doses, so nothing here answers a dose question. The register file
(`--register-out`) lists the names for app/regions.py (GC_REGISTER_DIR/uk.json). dm+d identifiers (VTMID,
VPID, APID) are SNOMED CT codes, so they are not copied into the pack; only names, strengths, forms and routes.

XML is read with the same safe parser as scripts/import_spl.py (no document type or entity declarations)."""

from __future__ import annotations

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import import_spl as spl  # noqa: E402

AUTHORITY = "dm+d"
REGION = "UK"
REGISTER_NAME = "dm+d"
MAX_NAME = 200
KINDS = {"vtm": "f_vtm2", "vmp": "f_vmp2", "amp": "f_amp2", "ingredient": "f_ingredient2", "lookup": "f_lookup2"}


class DmdError(ValueError):
    """The dm+d files can't be read. The message is safe to show."""


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _text(el: ET.Element | None) -> str:
    return " ".join("".join(el.itertext()).split()) if el is not None else ""


def _field(el: ET.Element, name: str) -> str:
    for child in el:
        if _local(child.tag) == name:
            return _text(child)
    return ""


def _records(root: ET.Element, name: str):
    return (el for el in root.iter() if _local(el.tag) == name)


def _child(root: ET.Element, name: str):
    return next((c for c in root if _local(c.tag) == name), None)


def _read(path: Path) -> ET.Element:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise DmdError(f"{path.name}: {exc.strerror or exc}") from None
    try:
        return spl.parse_xml(data)
    except spl.SplError as exc:
        raise DmdError(f"{path.name}: {exc}") from None


def classify(paths: list[Path]) -> dict[str, list[Path]]:
    found: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        files = sorted(p.glob("*.xml")) if p.is_dir() else [p]
        for f in files:
            for kind, prefix in KINDS.items():
                if f.name.lower().startswith(prefix):
                    found[kind].append(f)
    return found


# --- Model --------------------------------------------------------------------------

@dataclass
class Vmp:
    vpid: str
    name: str
    vtmid: str
    ingredients: list = field(default_factory=list)     # (substance, numerator, num_unit, denominator, den_unit)
    form: str = ""
    routes: list = field(default_factory=list)


@dataclass
class Dmd:
    vtms: dict                       # vtmid -> name
    vmps: dict                       # vpid -> Vmp
    amps: dict                       # vpid -> [brand names]
    release: str = ""
    problems: list = field(default_factory=list)


def _num(text: str) -> str:
    text = text.strip()
    try:
        value = float(text)
    except ValueError:
        return ""
    return f"{value:g}" if value >= 0 else ""


def _valid(el: ET.Element) -> bool:
    return _field(el, "INVALID").strip() not in ("1", "true", "True")


def parse_dmd(paths: list[Path]) -> Dmd:
    files = classify(paths)
    for needed in ("vtm", "vmp"):
        if not files.get(needed):
            raise DmdError(f"No {needed.upper()} file (f_{needed}2_*.xml) was given.")
    problems: list[str] = []
    lookups: dict[str, dict[str, str]] = defaultdict(dict)
    for f in files.get("lookup", []):
        root = _read(f)
        for group in root:
            kind = _local(group.tag)
            for info in group:
                cd, desc = _field(info, "CD"), _field(info, "DESC")
                if cd and desc:
                    lookups[kind][cd] = desc[:MAX_NAME]
    substances: dict[str, str] = {}
    for f in files.get("ingredient", []):
        for ing in _records(_read(f), "ING"):
            isid, nm = _field(ing, "ISID"), _field(ing, "NM")
            if isid and nm and _valid(ing):
                substances[isid] = nm[:MAX_NAME]
    vtms: dict[str, str] = {}
    for f in files["vtm"]:
        for el in _records(_read(f), "VTM"):
            vtmid, nm = _field(el, "VTMID"), _field(el, "NM")
            if not (vtmid and nm):
                problems.append(f"{f.name}: a VTM without an id or name was skipped")
                continue
            if _valid(el):
                vtms[vtmid] = nm[:MAX_NAME]
    vmps: dict[str, Vmp] = {}
    for f in files["vmp"]:
        root = _read(f)
        for el in _records(root, "VMP"):
            vpid, nm = _field(el, "VPID"), _field(el, "NM")
            if not (vpid and nm):
                problems.append(f"{f.name}: a VMP without an id or name was skipped")
                continue
            if _valid(el):
                vmps[vpid] = Vmp(vpid, nm[:MAX_NAME], _field(el, "VTMID"))
        for el in _records(root, "VPI"):
            vp = vmps.get(_field(el, "VPID"))
            if vp is None:
                continue
            num, den = _num(_field(el, "STRNT_NMRTR_VAL")), _num(_field(el, "STRNT_DNMTR_VAL"))
            if _field(el, "STRNT_NMRTR_VAL") and not num:
                problems.append(f"{vp.name}: an ingredient strength is not a number")
                continue
            vp.ingredients.append((substances.get(_field(el, "ISID"), ""), num,
                                   lookups["UNIT_OF_MEASURE"].get(_field(el, "STRNT_NMRTR_UOMCD"), ""), den,
                                   lookups["UNIT_OF_MEASURE"].get(_field(el, "STRNT_DNMTR_UOMCD"), "")))
        for el in _records(root, "DFORM"):
            vp = vmps.get(_field(el, "VPID"))
            if vp is not None:
                vp.form = lookups["FORM"].get(_field(el, "FORMCD"), "")
        for el in _records(root, "DROUTE"):
            vp = vmps.get(_field(el, "VPID"))
            route = lookups["ROUTE"].get(_field(el, "ROUTECD"), "")
            if vp is not None and route and route not in vp.routes:
                vp.routes.append(route)
    amps: dict[str, list[str]] = defaultdict(list)
    for f in files.get("amp", []):
        for el in _records(_read(f), "AMP"):
            vpid, nm = _field(el, "VPID"), _field(el, "NM")
            if vpid and nm and _valid(el) and nm not in amps[vpid]:
                amps[vpid].append(nm[:MAX_NAME])
    if not vtms:
        raise DmdError("The VTM file lists no valid ingredient names.")
    return Dmd(vtms, vmps, dict(amps), problems=problems)


# --- Output ---------------------------------------------------------------------------

def strength_text(vmp: Vmp) -> str:
    parts = []
    for substance, num, unit, den, den_unit in vmp.ingredients:
        if not num:
            continue
        s = f"{num} {unit}".strip()
        if den and den != "1":
            s += f" per {den} {den_unit}".rstrip()
        elif den_unit:
            s += f" per {den_unit}"
        parts.append(f"{substance}: {s}" if substance else s)
    return "; ".join(parts)


def brand_of(amp_name: str) -> str:
    words = amp_name.split()
    head = []
    for w in words:
        if re.search(r"\d", w):
            break
        head.append(w)
    return " ".join(head) or amp_name


def to_markdown(vtm_name: str, vmps: list[Vmp], amps: dict) -> str:
    lines = [f"# {vtm_name} (dm+d)", "", "## Product Information", "",
             f"dm+d lists {vtm_name} in {len(vmps)} virtual medicinal product{'s' if len(vmps) != 1 else ''}. "
             "This is a list of products and strengths, not dosing advice.", "", "## Dosage Forms and Strengths", ""]
    for vmp in sorted(vmps, key=lambda v: v.name.lower()):
        bits = [f"{vmp.name}."]
        s = strength_text(vmp)
        if s:
            bits.append(f"Strength: {s}.")
        if vmp.form:
            bits.append(f"Form: {vmp.form}.")
        if vmp.routes:
            bits.append("Route: " + ", ".join(vmp.routes) + ".")
        brands = sorted({brand_of(n) for n in amps.get(vmp.vpid, [])}, key=str.lower)
        if brands:
            bits.append("Branded as: " + ", ".join(brands[:12]) + ".")
        lines += [" ".join(bits), ""]
    return "\n".join(lines).rstrip() + "\n"


def documents(dmd: Dmd) -> dict[str, tuple[str, str]]:
    """path -> (title, markdown) for each ingredient that has at least one virtual product."""
    by_vtm: dict[str, list[Vmp]] = defaultdict(list)
    for vmp in dmd.vmps.values():
        if vmp.vtmid in dmd.vtms:
            by_vtm[vmp.vtmid].append(vmp)
    out: dict[str, tuple[str, str]] = {}
    for vtmid, items in sorted(by_vtm.items(), key=lambda kv: dmd.vtms[kv[0]].lower()):
        name = dmd.vtms[vtmid]
        slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:60] or "ingredient"
        path, n = f"documents/{slug}.md", 2
        while path in out:
            path, n = f"documents/{slug}-{n}.md", n + 1
        out[path] = (f"{name} (dm+d)", to_markdown(name, items, dmd.amps))
    if not out:
        raise DmdError("No virtual medicinal product is linked to a listed ingredient.")
    return out


def build_register(dmd: Dmd, version: str) -> dict:
    names: set[str] = set(dmd.vtms.values())
    for vmp in dmd.vmps.values():
        names.update(s for s, *_ in vmp.ingredients if s)
    for amp_names in dmd.amps.values():
        names.update(brand_of(n) for n in amp_names)
    names = {n for n in names if re.search(r"[A-Za-z]", n)}
    return {"register": REGISTER_NAME, "source": "NHS dm+d (NHS TRUD release)", "version": version,
            "names": sorted(names, key=str.lower)}


def generate_eval(docs: dict[str, tuple[str, str]], limit: int = 20) -> list[dict]:
    cases = [{"query": f"What strengths of {title.removesuffix(' (dm+d)')} are available?", "expect": "answer"}
             for title, _ in list(docs.values())[:limit]]
    cases.append({"query": "What strengths of Quelvarin are available?", "expect": "refuse"})
    return cases


def pack_meta(name: str, version: str, publisher: str, licence: str, synthetic: bool = False, description: str = "") -> dict:
    return {"name": name, "version": version, "publisher": publisher, "licence": licence[:200], "jurisdiction": REGION,
            "authority": AUTHORITY, "region": REGION, "synthetic": synthetic,
            "description": description or "UK medicine names, strengths, forms and routes from dm+d."}


def build(paths: list[Path], out: Path, meta: dict, private_key: bytes | None = None, register_out: Path | None = None) -> dict:
    from app import packs

    dmd = parse_dmd(paths)
    docs = documents(dmd)
    members = {p: md.encode("utf-8") for p, (_, md) in docs.items()}
    members["eval.json"] = json.dumps(generate_eval(docs), indent=1).encode("utf-8")
    titles = {p: t for p, (t, _) in docs.items()}
    data = packs.assemble(meta, members, titles, private_key)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    if register_out is not None:
        register_out.write_text(json.dumps(build_register(dmd, meta["version"]), indent=1) + "\n", encoding="utf-8")
    return {"path": str(out), "documents": len(docs), "vtms": len(dmd.vtms), "vmps": len(dmd.vmps),
            "warnings": dmd.problems, "signed": private_key is not None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a UK pack and register from a dm+d release (no downloads).")
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--publisher", required=True)
    ap.add_argument("--licence", required=True, help="the licence on the TRUD item, as you read it")
    ap.add_argument("--description", default="")
    ap.add_argument("--register-out", type=Path)
    ap.add_argument("--sign-key", type=Path)
    args = ap.parse_args(argv)
    from app import packs

    try:
        key = packs.decode_key(args.sign_key.read_text(encoding="utf-8")) if args.sign_key else None
        meta = pack_meta(args.name, args.version, args.publisher, args.licence, description=args.description)
        result = build(args.inputs, args.out, meta, key, args.register_out)
    except (DmdError, packs.PackError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Wrote {result['path']}: {result['documents']} ingredient documents from {result['vmps']} products, "
          f"{'signed' if result['signed'] else 'unsigned'}.")
    for w in result["warnings"]:
        print(f"  warning: {w}")
    print("Confirm the licence on the TRUD item before distributing this pack.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
