"""Build a Canadian approval register from Health Canada Drug Product Database (DPD) JSON.

    python scripts/import_dpd.py --ingredients activeingredient.json --products drugproduct.json \\
        --version 2026-12-01 --out ca.json

The two inputs are the JSON the DPD web service returns (https://health-products.canada.ca/api/drug/):
activeingredient (drug_code, ingredient_name) and drugproduct (drug_code, class_name, brand_name), each a list
or one object. The DPD data is published under the Open Government Licence - Canada (dataset record
https://open.canada.ca/data/en/dataset/bf55e42a-63cb-4556-bfd8-44f26e5a36fe, read 2026-12-01). This script
never downloads anything. Only products of class "Human" count: the service also returns veterinary products,
and a veterinary-only ingredient is not a medicine this register approves for people. The register lists
names (ingredients and brands) for app/regions.py, to be placed at GC_REGISTER_DIR/ca.json. It says a name is
in the database, not that a product is currently marketed or safe."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

REGISTER_NAME = "Health Canada DPD"


class DpdError(ValueError):
    """The DPD files can't be read. The message is safe to show."""


def _rows(path: Path, need: tuple[str, ...]) -> list[dict]:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise DpdError(f"{path}: {exc}") from exc
    rows = [data] if isinstance(data, dict) else data
    if not (isinstance(rows, list) and rows and all(isinstance(r, dict) for r in rows)):
        raise DpdError(f"{path}: expected a list of objects")
    for key in need:
        if not all(key in r for r in rows):
            raise DpdError(f"{path}: every row needs {key}")
    return rows


def _names(raw) -> set[str]:
    if not isinstance(raw, str):
        return set()
    text = re.sub(r"\s+", " ", raw).strip().lower()
    base = re.sub(r"\s*\(.*?\)", "", text).strip()
    return {n for n in (text, base) if re.search(r"[a-z]", n)}


def build_register(ingredients: list[dict], products: list[dict], version: str) -> dict:
    human = {r["drug_code"]: r for r in products if r.get("class_name") == "Human"}
    names: set[str] = set()
    for row in ingredients:
        if row["drug_code"] in human:
            names |= _names(row["ingredient_name"])
    for row in human.values():
        names |= _names(row.get("brand_name"))
    if not names:
        raise DpdError("No human product with an ingredient was found.")
    return {"register": REGISTER_NAME, "source": "Health Canada Drug Product Database (OGL-Canada)",
            "version": version, "names": sorted(names)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build a Canadian register from DPD JSON (no downloads).")
    ap.add_argument("--ingredients", type=Path, required=True)
    ap.add_argument("--products", type=Path, required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    try:
        reg = build_register(_rows(args.ingredients, ("drug_code", "ingredient_name")),
                             _rows(args.products, ("drug_code", "class_name")), args.version)
    except DpdError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    args.out.write_text(json.dumps(reg, indent=1) + "\n", encoding="utf-8")
    print(f"{len(reg['names'])} names written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
