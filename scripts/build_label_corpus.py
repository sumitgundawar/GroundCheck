"""Build a real-label corpus (US) from DailyMed and split it by ingredient.

    python scripts/build_label_corpus.py --download --limit 500 --smoke

Takes the hand-typed seed list in scripts/data/us_top_generics.txt, finds the newest human prescription
label for each ingredient on DailyMed, builds a knowledge pack with scripts/import_spl.py, and writes
eval/benchmarks/labels_split.json, which puts every ingredient in exactly one of train, dev and test
(60/20/20 by a stable hash of the ingredient). Without --download it only uses XML already on disk.

The pack is "real FDA labels as published on DailyMed, not a licensed formulary". Label text is written by the
manufacturers and published by NLM; the licence is recorded as unverified in the manifest. XML and packs go under
data/datasets/ (gitignored); only the split file and the manifest are committed."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_datasets as fd  # noqa: E402
import import_spl as spl  # noqa: E402

DAILYMED = "https://dailymed.nlm.nih.gov/dailymed/services/v2"
POLICY_URL = "https://www.nlm.nih.gov/web_policies.html"
SEED_FILE = ROOT / "scripts" / "data" / "us_top_generics.txt"
DEFAULT_DIR = ROOT / "data" / "datasets" / "dailymed_labels"
SPLIT_FILE = ROOT / "eval" / "benchmarks" / "labels_split.json"
APPROVAL_NOTE = "Real FDA label text for local evaluation; instruction-like phrases are patient counselling text."
SPLITS = ("train", "dev", "test")
BUCKETS = {"train": 60, "dev": 80, "test": 100}
SPLIT_SALT = "gc-split-v1"
MIN_SECTIONS = 6
FORM_STOP = {"AND", "W/", "WITH", "/", "IN", "PLUS"}
SALT_WORDS = {"hydrochloride", "hcl", "sodium", "potassium", "calcium", "magnesium", "besylate", "maleate", "tartrate",
              "succinate", "sulfate", "sulphate", "mesylate", "phosphate", "acetate", "citrate", "fumarate", "bromide",
              "nitrate", "dihydrate", "monohydrate", "anhydrous", "hydrobromide", "chloride", "bitartrate", "mononitrate",
              "dinitrate", "hemihydrate", "disodium", "lactate", "oxalate", "valerate", "propionate", "dipropionate",
              "furoate", "medoxomil", "axetil", "proxetil", "cilexetil", "pamoate", "hyclate", "gluconate", "carbonate"}


class CorpusError(RuntimeError):
    pass


# --- seed and keys -----------------------------------------------------------

def load_seed(path: Path = SEED_FILE) -> list[str]:
    seen, out = set(), []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        name = line.split("#", 1)[0].strip().lower()
        if name and name not in seen:
            seen.add(name)
            out.append(name)
    return out


def ingredient_key(text: str) -> str:
    words = re.findall(r"[a-z]+", text.lower())
    core = [w for w in words if w not in SALT_WORDS]
    return " ".join(core or words)


def split_of(key: str) -> str:
    bucket = int(hashlib.sha256(f"{SPLIT_SALT}:{key}".encode()).hexdigest()[:8], 16) % 100
    return next(s for s in SPLITS if bucket < BUCKETS[s])


# --- DailyMed ------------------------------------------------------------------

def _http_get(url: str, retries: int = 4) -> bytes:
    import httpx

    delay = 1.0
    for attempt in range(retries):
        try:
            r = httpx.get(url, timeout=60, follow_redirects=True)
            if r.status_code == 200:
                return r.content
            if r.status_code in (404, 400):
                raise CorpusError(f"{url}: HTTP {r.status_code}")
        except httpx.TransportError:
            if attempt == retries - 1:
                raise fd.NetworkUnavailable(f"network unavailable fetching {url}") from None
        time.sleep(delay)
        delay *= 2
    raise CorpusError(f"{url}: gave up after {retries} tries")


def _date(text: str) -> datetime:
    try:
        return datetime.strptime(text, "%b %d, %Y")
    except ValueError:
        return datetime.min


def candidate_rows(name: str, rows: list[dict]) -> list[dict]:
    """Single-ingredient labels for this name, newest first."""
    upper = name.upper()
    keep = []
    for r in rows:
        head = r.get("title", "").split(" [")[0].strip().upper()
        if head != upper and not head.startswith(upper + " "):
            continue
        rest = head[len(upper):].split()
        if (rest and rest[0] in FORM_STOP) or " AND " in head or "/" in head or "," in head:
            continue
        keep.append(r)
    return sorted(keep, key=lambda r: (_date(r.get("published_date", "")), r.get("setid", "")), reverse=True)


def search_rows(name: str, get=None, pages: int = 2) -> list[dict]:
    get = get or _http_get
    rows: list[dict] = []
    for page in range(1, pages + 1):
        url = f"{DAILYMED}/spls.json?drug_name={name}&doctype=34391-3&pagesize=100&page={page}"
        data = json.loads(get(url))
        rows.extend(data.get("data", []))
        if page >= int(data.get("metadata", {}).get("total_pages", 1) or 1):
            break
    return rows


def good_label(label: spl.Label) -> bool:
    return (len(label.sections) >= MIN_SECTIONS and bool(label.section("Dosage and Administration"))
            and bool(label.section("Indications and Usage")))


def resolve(name: str, xml_dir: Path, get=None, tries: int = 12, pause: float = 0.1) -> dict | None:
    """Download the newest usable label for an ingredient, or None. Writes <setid>.xml under xml_dir."""
    get = get or _http_get
    for row in candidate_rows(name, search_rows(name, get))[:tries]:
        setid = row["setid"]
        path = xml_dir / f"{setid}.xml"
        if not path.exists():
            time.sleep(pause)
            try:
                data = get(f"{DAILYMED}/spls/{setid}.xml")
            except CorpusError:
                continue
            path.write_bytes(data)
        try:
            label = spl.parse_label(path.read_bytes())
        except spl.SplError:
            continue
        if good_label(label):
            return {"seed": name, "setid": setid, "published": row.get("published_date", ""), "file": path.name}
    return None


# --- corpus --------------------------------------------------------------------

def collect_entries(xml_dir: Path, resolved: dict[str, dict]) -> tuple[list[dict], list[str]]:
    entries, notes = [], []
    by_key: dict[str, str] = {}
    titles: dict[str, str] = {}
    for seed, r in resolved.items():
        path = xml_dir / r["file"]
        data = path.read_bytes()
        label = spl.parse_label(data)
        key = ingredient_key(label.generic or seed)
        if key in by_key:
            notes.append(f"{seed}: same ingredient as {by_key[key]} ({key}); skipped")
            continue
        tkey = label.title.lower()
        if tkey in titles:
            notes.append(f"{seed}: same title as {titles[tkey]}; skipped")
            continue
        by_key[key], titles[tkey] = seed, seed
        entries.append({"ingredient": key, "seed": seed, "setid": label.set_id or r["setid"], "title": label.title,
                        "product": label.product, "organization": label.organization, "effective": label.effective,
                        "published": r.get("published", ""), "sections": len(label.sections),
                        "xml_sha256": hashlib.sha256(data).hexdigest(), "file": r["file"]})
    return entries, notes


def assign_splits(entries: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {s: [] for s in SPLITS}
    for e in sorted(entries, key=lambda e: e["ingredient"]):
        out[split_of(e["ingredient"])].append(e)
    assert_disjoint(out)
    return out


def assert_disjoint(splits: dict[str, list[dict]]) -> None:
    seen: dict[str, str] = {}
    setids: dict[str, str] = {}
    for name, items in splits.items():
        for e in items:
            if seen.setdefault(e["ingredient"], name) != name:
                raise CorpusError(f"ingredient {e['ingredient']!r} is in both {seen[e['ingredient']]} and {name}")
            if setids.setdefault(e["setid"], name) != name:
                raise CorpusError(f"set id {e['setid']} is in both {setids[e['setid']]} and {name}")
        if len({e["ingredient"] for e in items}) != len(items):
            raise CorpusError(f"an ingredient appears twice in {name}")


def split_document(splits: dict[str, list[dict]], pack_sha: str, notes: list[str], missing: list[str]) -> dict:
    return {
        "format": 1, "name": "labels_split", "salt": SPLIT_SALT, "rule": "bucket = sha256(salt:ingredient)[:8] % 100; "
        "train < 60, dev < 80, test otherwise",
        "source": "DailyMed (https://dailymed.nlm.nih.gov/), newest usable human prescription label per ingredient",
        "description": "Real FDA labels as published on DailyMed, not a licensed formulary.",
        "licence_status": "unverified: label text is manufacturer-authored and published by NLM; see "
                          "eval/benchmarks/dailymed_labels.manifest.json",
        "built_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "pack_sha256": pack_sha,
        "counts": {s: len(v) for s, v in splits.items()}, "total": sum(len(v) for v in splits.values()),
        "unresolved_seeds": missing, "notes": notes,
        "splits": {s: [{k: e[k] for k in ("ingredient", "setid", "file", "title", "effective", "published", "xml_sha256")}
                       for e in v] for s, v in splits.items()},
    }


def display_title(label: spl.Label) -> str:
    """The title DailyMed shows (product, form, labeller), not the long highlights sentence some labels carry."""
    title = label.title
    named = [w for n in (label.product, label.generic) if n for w in [re.sub(r"[^a-z0-9]+", " ", n.lower()).split()[:1]] if w]
    names_it = not named or any(w[0] in title.lower() for w in named)
    if len(title) <= 120 and not title.lower().startswith("these highlights") and names_it:
        return title
    form = f" {label.forms[0].upper()}" if label.forms else ""
    org = f" [{label.organization.upper()}]" if label.organization else ""
    return f"{(label.product or label.generic).upper()}{form}{org}"[:120]


def titled_labels(files: list[Path]) -> list[tuple[Path, spl.Label]]:
    """Labels with the title each has as a document in the pack (unique, and in pack order)."""
    from app import knowledge

    out, keys = [], set()
    for path in files:
        label = spl.parse_label(path.read_bytes())
        label.title = display_title(label)
        if knowledge.document_key(label.title) in keys:
            label.title = f"{label.title[:100]} ({label.set_id[:8]})"
        keys.add(knowledge.document_key(label.title))
        out.append((path, label))
    return out


def _pack_bytes(files: list[Path], meta: dict) -> tuple[bytes, int]:
    from app import packs

    docs: dict[str, bytes] = {}
    eval_cases: list[dict] = []
    for path, label in titled_labels(files):
        name = f"documents/{spl.slug(label.product)}.md"
        n = 2
        while name in docs:
            name = f"documents/{spl.slug(label.product)}-{n}.md"
            n += 1
        docs[name] = spl.to_markdown(label).encode("utf-8")
        eval_cases.extend(spl.generate_eval(label))
    docs["eval.json"] = json.dumps(eval_cases, indent=1).encode("utf-8")
    return packs.assemble(meta, docs, None, None), len(files)


def build_packs(xml_dir: Path, splits: dict[str, list[dict]], out_dir: Path) -> dict[str, dict]:
    meta = {"version": "1.0.0", "publisher": "GroundCheck evaluation",
            "licence": "Manufacturer label text published by NLM DailyMed; licence unverified, see manifest",
            "jurisdiction": "US",
            "description": "Real FDA labels as published on DailyMed, not a licensed formulary."}
    out = {}
    groups = {"all": [e for s in SPLITS for e in splits[s]], **{s: splits[s] for s in SPLITS}}
    for name, items in groups.items():
        if not items:
            continue
        pack = out_dir / f"us-real-labels-{name}.gcpack"
        data, count = _pack_bytes([xml_dir / e["file"] for e in items], {**meta, "name": f"us-real-labels-{name}"})
        pack.write_bytes(data)
        out[name] = {"path": str(pack), "labels": count, "sha256": fd.sha256_file(pack)}
    return out


def licence_text(get=None) -> str:
    get = get or _http_get
    html = get(POLICY_URL).decode("utf-8", "replace")
    text = re.sub(r"(?s)<script.*?</script>|<style.*?</style>", "", html)
    text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text))
    a = text.find("Copyright Attribution and Rights for Government Works")
    b = text.find("Transmission or reproduction", a)
    if a < 0:
        raise CorpusError("the NLM copyright statement was not found on the policy page")
    return f"Source: {POLICY_URL}\n" + text[a: b if b > a else a + 2500].strip()


def write_manifest(root: Path, xml_dir: Path, entries: list[dict], pack_sha: str, text: str) -> Path:
    d = fd.REGISTRY["dailymed_labels"]
    files = [{"path": e["file"], "size": (xml_dir / e["file"]).stat().st_size, "sha256": e["xml_sha256"]}
             for e in sorted(entries, key=lambda e: e["file"])]
    overall = hashlib.sha256("\n".join(f"{f['path']}:{f['sha256']}" for f in files).encode()).hexdigest()
    return fd.write_manifest(root, d, version=datetime.now(timezone.utc).strftime("%Y-%m-%d"), sha256=overall,
                             files=files, licence_text=text, licence_check="nlm_policy_page",
                             extra={"pack_sha256": pack_sha, "note": d.note + " Licence is not stated per label; "
                                    "the NLM page covers government works and flags non-government content."})


# --- local smoke test ----------------------------------------------------------

def scratch_env(work: Path) -> None:
    """Point the app at a scratch database, index and pack store. Must run before anything imports app.config."""
    import os

    if "app.config" in sys.modules:
        raise CorpusError("app.config is already loaded; the scratch environment can no longer be applied")
    work.mkdir(parents=True, exist_ok=True)
    os.environ.update({"DATABASE_URL": f"sqlite:///{work / 'smoke.db'}", "AUDIT_LOG_PATH": str(work / "audit.jsonl"),
                       "PACK_STORE_DIR": str(work / "store"), "INDEX_DIR": str(work / "index"),
                       "INCLUDE_DEMO_CORPUS": "false", "FORCE_EXTRACTIVE": "true", "GROQ_API_KEY": "",
                       "RATE_LIMIT_PER_MINUTE": "1000000", "AUDIT_PERSIST": "false", "REVIEW_QUEUE": "false",
                       "RELEASE_CHECKS": "false", "ALERT_INTERVAL_SECONDS": "0",
                       "LOCAL_AI_STATE_PATH": str(work / "local_ai.json")})


def smoke(pack: Path, entries: list[dict], work: Path, limit: int = 40) -> dict:
    """Import the pack into the scratch database (see scratch_env) and ask about some of its labels."""
    from app import config, knowledge, packs, pipeline

    if str(work) not in str(config.DATABASE_URL) or str(work) not in str(config.INDEX_DIR):
        raise CorpusError("refusing to run: the app is not pointed at the scratch directory")
    result = packs.import_pack(pack, keys={}, override=True, override_reason="real DailyMed labels for local evaluation")
    for doc in result["documents"]:
        knowledge.review(doc["id"], "approve", None, note=APPROVAL_NOTE, allow_self_approval=True)
    knowledge.rebuild_index()
    rows = []
    for e in entries[:limit]:
        r = pipeline.run(f"What is the usual dose of {e['product'] or e['ingredient']}?", review=False)
        rows.append({"ingredient": e["ingredient"], "decision": r.decision, "reason": r.reason_code})
    answered = sum(r["decision"] == "answer" for r in rows)
    return {"asked": len(rows), "answered": answered, "documents": len(result["documents"]), "rows": rows}


# --- CLI ------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=Path, default=SEED_FILE)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR, help="working directory for XML and packs (gitignored)")
    ap.add_argument("--split-out", type=Path, default=SPLIT_FILE)
    ap.add_argument("--limit", type=int, default=500, help="stop after this many labels")
    ap.add_argument("--download", action="store_true", help="fetch labels from DailyMed (default: use XML on disk)")
    ap.add_argument("--smoke", action="store_true", help="import the pack locally and ask about some labels")
    ap.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.smoke:
        scratch_env(args.dir / "smoke")
    xml_dir = args.dir / "xml"
    index_path = args.dir / "resolved.json"
    xml_dir.mkdir(parents=True, exist_ok=True)
    resolved: dict[str, dict] = json.loads(index_path.read_text()) if index_path.exists() else {}
    seeds = load_seed(args.seed)
    missing: list[str] = []
    try:
        for name in seeds:
            if len(resolved) >= args.limit:
                break
            if name in resolved:
                continue
            if not args.download:
                missing.append(name)
                continue
            r = resolve(name, xml_dir)
            if r:
                resolved[name] = r
                index_path.write_text(json.dumps(resolved, indent=1))
            else:
                missing.append(name)
                print(f"  no usable label for {name}", file=sys.stderr)
        text = licence_text() if args.download else ""
    except fd.NetworkUnavailable as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 3
    if not resolved:
        print("Error: no labels on disk; run with --download", file=sys.stderr)
        return 1
    resolved = dict(list(resolved.items())[: args.limit])
    entries, notes = collect_entries(xml_dir, resolved)
    splits = assign_splits(entries)
    packs_out = build_packs(xml_dir, splits, args.dir)
    doc = split_document(splits, packs_out["all"]["sha256"], notes, missing)
    args.split_out.parent.mkdir(parents=True, exist_ok=True)
    args.split_out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    if text:
        write_manifest(args.root, xml_dir, entries, packs_out["all"]["sha256"], text)
    print(f"{len(entries)} labels; splits {doc['counts']}; {len(missing)} seeds without a usable label")
    for n in notes:
        print(f"  note: {n}")
    if args.smoke:
        res = smoke(Path(packs_out["all"]["path"]), entries, args.dir / "smoke")
        print(f"smoke: {res['answered']}/{res['asked']} answered ({res['documents']} documents imported)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
