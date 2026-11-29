"""Fetch a modest set of EMA SmPCs and build the EU source pack with a product-level split.

    python scripts/build_eu_corpus.py [--products 150] [--sign]

Steps: read EMA's medicines JSON, choose authorised human medicines (one per active substance, in a
deterministic order), download each product's English product-information PDF, read Annex I with
scripts/import_ema_smpc.py, split the products train / dev / test by active substance (the same bucket rule as
the US label split, with its own salt), and write

    data/datasets/ema_smpc/            medicines.json, pdf/, txt/, eu-smpc-{all,train,dev,test}.gcpack  (gitignored)
    eval/benchmarks/eu_labels_split.json   the split (committed, no label text)
    eval/benchmarks/ema_smpc.manifest.json licence wording read from EMA's legal notice and the file hashes

Only EMA documents are fetched (EMA's legal notice allows reuse with acknowledgement; see import_ema_smpc.py).
Requests are spaced out and retried politely; a product whose PDF cannot be fetched is skipped and recorded."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import import_ema_smpc as ema  # noqa: E402

DEFAULT_DIR = ROOT / "data" / "datasets" / "ema_smpc"
SPLIT_FILE = ROOT / "eval" / "benchmarks" / "eu_labels_split.json"
MANIFEST = ROOT / "eval" / "benchmarks" / "ema_smpc.manifest.json"
MEDICINES_URL = "https://www.ema.europa.eu/en/documents/report/medicines-output-medicines_json-report_en.json"
PDF_URL = "https://www.ema.europa.eu/en/documents/product-information/{slug}-epar-product-information_en.pdf"
SPLITS = ("train", "dev", "test")
BUCKETS = {"train": 60, "dev": 80, "test": 100}
SPLIT_SALT = "gc-eu-split-v1"
USER_AGENT = "groundcheck-research/0.1"
MAX_PDF = 12 * 1024 * 1024
SALT_WORDS = {"hydrochloride", "hcl", "sodium", "potassium", "calcium", "magnesium", "besilate", "maleate", "tartrate",
              "mesilate", "succinate", "fumarate", "sulfate", "sulphate", "phosphate", "acetate", "citrate", "dihydrate",
              "monohydrate", "hydrobromide", "bromide", "chloride", "disodium", "medoxomil", "mofetil"}


class CorpusError(RuntimeError):
    pass


def http_get(url: str, retries: int = 4, limit: int = MAX_PDF * 2) -> bytes:
    delay = 3.0
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read(limit + 1)
            if len(data) > limit:
                raise CorpusError(f"{url}: larger than {limit // (1024 * 1024)} MB")
            return data
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise CorpusError(f"{url}: HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            if attempt + 1 < retries:
                time.sleep(delay)
                delay *= 2
                continue
            raise CorpusError(f"{url}: {exc}") from None
    raise CorpusError(f"{url}: gave up")


def substance_key(med: ema.Medicine) -> str:
    words = re.findall(r"[a-z0-9]+", med.generic_name.lower())
    core = [w for w in words if w not in SALT_WORDS]
    return " ".join(core or words)


def split_of(key: str) -> str:
    bucket = int(hashlib.sha256(f"{SPLIT_SALT}:{key}".encode()).hexdigest()[:8], 16) % 100
    return next(s for s in SPLITS if bucket < BUCKETS[s])


def url_slug(med: ema.Medicine) -> str:
    tail = med.url.rstrip("/").rsplit("/", 1)[-1] if med.url else ""
    return re.sub(r"[^a-z0-9-]", "", tail.lower()) or ema._slug(med.name)


def choose(medicines: list[ema.Medicine], n: int) -> list[ema.Medicine]:
    """Authorised human medicines, one per substance, in an order fixed by the product name."""
    pool = [m for m in medicines if m.category.lower() == "human" and m.authorised and m.generic_name and m.url]
    pool.sort(key=lambda m: hashlib.sha256(f"gc-eu-pick:{m.name}".encode()).hexdigest())
    seen, out = set(), []
    for m in pool:
        key = substance_key(m)
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(m)
        if len(out) >= n:
            break
    return out


def assign_splits(entries: list[dict]) -> dict[str, list[dict]]:
    out = {s: [] for s in SPLITS}
    for e in entries:
        out[split_of(e["substance"])].append(e)
    seen: dict[str, str] = {}
    for s, items in out.items():
        for e in items:
            if seen.setdefault(e["substance"], s) != s:
                raise CorpusError(f"{e['substance']} appears in two splits")
    return out


def fetch_all(medicines: list[ema.Medicine], want: int, out_dir: Path, pause: float = 1.5, get=None) -> tuple[list[dict], list[str]]:
    get = get or http_get
    (out_dir / "pdf").mkdir(parents=True, exist_ok=True)
    (out_dir / "txt").mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    skipped: list[str] = []
    for med in medicines:
        if len(entries) >= want:
            break
        slug = url_slug(med)
        pdf, txt = out_dir / "pdf" / f"{slug}.pdf", out_dir / "txt" / f"{slug}.txt"
        try:
            if not pdf.exists():
                data = get(PDF_URL.format(slug=slug))
                if not data.startswith(b"%PDF-"):
                    raise CorpusError("not a PDF")
                pdf.write_bytes(data)
                time.sleep(pause)
            if not txt.exists():
                txt.write_text(ema.read_pdf_text(pdf), encoding="utf-8")
            smpc = ema.parse_smpc(txt.read_text(encoding="utf-8"))
            if not all(smpc.has(n) for n in ("4.1", "4.2", "4.3")):
                raise CorpusError("missing 4.1, 4.2 or 4.3")
        except (CorpusError, ema.SmpcError, OSError) as exc:
            skipped.append(f"{med.name}: {exc}")
            continue
        entries.append({"slug": slug, "product": med.name, "substance": substance_key(med), "inn": med.generic_name,
                        "ema_number": med.number, "pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                        "file": f"txt/{slug}.txt"})
    return entries, skipped


def write_split(entries: list[dict], splits: dict[str, list[dict]], skipped: list[str], pack_sha: str) -> None:
    doc = {"format": 1, "name": "eu_labels_split", "salt": SPLIT_SALT,
           "rule": "bucket = sha256(salt:substance)[:8] % 100; train < 60, dev < 80, test otherwise",
           "source": "EMA centrally authorised human medicines, English SmPC (Annex I of the EPAR product information)",
           "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "pack_sha256": pack_sha,
           "skipped": skipped,
           "splits": {s: [{k: e[k] for k in ("slug", "product", "substance", "ema_number", "pdf_sha256")} for e in items]
                      for s, items in splits.items()}}
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_FILE.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


def write_manifest(entries: list[dict], medicines_sha: str, pack_sha: str, licence_text: str) -> None:
    files = sorted(({"path": e["file"], "sha256": e["pdf_sha256"], "note": "sha256 of the source PDF"} for e in entries),
                   key=lambda f: f["path"])
    overall = hashlib.sha256("\n".join(f"{f['path']}:{f['sha256']}" for f in files).encode()).hexdigest()
    doc = {"name": "ema_smpc", "url": "https://www.ema.europa.eu/en/medicines", "version": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
           "sha256": overall, "licence": "EMA legal notice: reuse with acknowledgement of EMA, third-party content excluded",
           "licence_text": licence_text, "licence_source_url": ema.LICENCE_URL, "licence_verified": True,
           "licence_check": "legal_notice_page_read_2026-11-29", "tier": "A",
           "retrieved_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "files": files,
           "medicines_json_sha256": medicines_sha, "pack_sha256": pack_sha,
           "note": "English SmPCs of centrally authorised medicines. The notice excludes content supplied by third parties and "
                   "does not say whether the marketing-authorisation holder's SmPC wording is such content; confirm before "
                   "redistributing the pack outside this repository."}
    MANIFEST.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


LEGAL_NOTICE_SUMMARY = (
    "Source: https://www.ema.europa.eu/en/about-us/legal-notice (read 2026-11-29). Information and documents made "
    "available on EMA's webpages may be reproduced and distributed, in whole or in part, in any means or format, for "
    "non-commercial and commercial purposes, provided EMA is always acknowledged as the source of the material; the "
    "acknowledgement must be included in each copy. Citations need no permission if the source is acknowledged. The "
    "permissions do not apply to content supplied by third parties, nor to photos or other materials not under EMA's "
    "copyright. The EMA logo may not be used without written permission.")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--products", type=int, default=150)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--pause", type=float, default=1.5)
    ap.add_argument("--sign-key", type=Path)
    args = ap.parse_args(argv)
    from app import packs

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    try:
        med_path = out / "medicines.json"
        if not med_path.exists():
            med_path.write_bytes(http_get(MEDICINES_URL, limit=40 * 1024 * 1024))
        medicines = ema.parse_medicines(med_path.read_bytes())
        entries, skipped = fetch_all(choose(medicines, args.products * 2), args.products, out, args.pause)
        if not entries:
            raise CorpusError("no SmPC could be fetched and read")
        splits = assign_splits(entries)
        key = packs.decode_key(args.sign_key.read_text(encoding="utf-8")) if args.sign_key else None
        by_name = {m.name: m for m in medicines}
        pack_sha = ""
        for name, items in {"all": entries, **splits}.items():
            if not items:
                continue
            files = [out / e["file"] for e in items]
            meta = ema.pack_meta(f"eu-smpc-{name}", "1.0.0", "GroundCheck evaluation",
                                 "EMA SmPCs for local evaluation (centrally authorised, English).")
            result = ema.build(files, [by_name[e["product"]] for e in items if e["product"] in by_name], out / f"eu-smpc-{name}.gcpack", meta, key)
            if name == "all":
                pack_sha = hashlib.sha256((out / "eu-smpc-all.gcpack").read_bytes()).hexdigest()
            print(f"{name}: {result['documents']} SmPCs")
        write_split(entries, splits, skipped, pack_sha)
        write_manifest(entries, hashlib.sha256(med_path.read_bytes()).hexdigest(), pack_sha, LEGAL_NOTICE_SUMMARY)
    except (CorpusError, ema.SmpcError, packs.PackError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"{len(entries)} products, {len(skipped)} skipped; wrote {SPLIT_FILE.name} and {MANIFEST.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
