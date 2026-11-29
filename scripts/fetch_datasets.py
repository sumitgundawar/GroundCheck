"""Fetch external datasets with a licence manifest for each.

    python scripts/fetch_datasets.py --tier A --dry-run      # list what would be fetched, with licences
    python scripts/fetch_datasets.py pubmedqa medhallu pubhealth
    python scripts/fetch_datasets.py all --tier B            # local evaluation sets only

Tiers: A open and commercial use allowed (data/datasets/, manifest committed in eval/benchmarks/);
B research or non-commercial only (data/external/, manifest kept beside the data, never committed);
C credentialed or DUA, which only the user can obtain (instructions are printed, nothing is fetched).

The licence is checked against the dataset card before any data is downloaded. A card that disagrees
with the registry, or a non-commercial licence in tier A, stops the fetch. Nothing is written when the
network is unavailable."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOOL_VERSION = 1

COMMERCIAL_OK = {"cc0-1.0", "cc0", "public-domain", "mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause",
                 "cc-by-2.0", "cc-by-3.0", "cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0", "odbl", "odc-by",
                 "ogl-uk-3.0", "ogl-canada-2.0"}
_NONCOMMERCIAL = re.compile(r"(^|[-_ ])nc([-_ ]|$)|non-?commercial|research[- ]only|academic", re.I)
LICENCE_TEXT_MAX = 20000


class FetchError(RuntimeError):
    pass


class LicenceError(FetchError):
    pass


class NetworkUnavailable(FetchError):
    pass


@dataclass(frozen=True)
class Dataset:
    name: str
    tier: str
    kind: str                       # hf | openfda | git | script | manual
    url: str
    licence: str
    licence_ids: tuple[str, ...]    # normalised ids the registry expects on the source card
    licence_source_url: str
    licence_verified: bool          # confirmed from a source page (see .tracker/ml_plan.md section 1b)
    source: str = ""                # HF repo id, git url
    revision: str = ""              # branch or ref to use instead of main
    extra_urls: tuple[str, ...] = ()
    card_pattern: str = ""          # when the card has no licence field: text it must contain
    note: str = ""
    instructions: str = ""


def _hf(name, repo, ids, licence, verified, url=None, **kw):
    return Dataset(name, kw.pop("tier", "A"), "hf", url or f"https://huggingface.co/datasets/{repo}", licence,
                   tuple(ids), url or f"https://huggingface.co/datasets/{repo}", verified, source=repo, **kw)


REGISTRY: dict[str, Dataset] = {d.name: d for d in [
    Dataset("openfda_labels", "A", "openfda", "https://download.open.fda.gov/drug/label/",
            "CC0-1.0", ("cc0-1.0",), "https://open.fda.gov/terms/", True,
            note="Mostly CC0 1.0. Marked third-party works and GMDN content are excluded."),
    _hf("pubmedqa", "qiaojin/PubMedQA", ["mit"], "MIT", True),
    _hf("medhallu", "UTAustin-AIHealth/MedHallu", [], "MIT", True, card_pattern=r"\*\*License:\*\*\s*\[?MIT"),
    _hf("pubhealth", "ImperialCollegeLondon/health_fact", ["mit"], "MIT", True, revision="refs/convert/parquet",
        note="The repository holds a loading script only; data is read from the Hub parquet conversion."),
    _hf("mnli", "nyu-mll/multi_nli", ["cc-by-3.0", "cc-by-sa-3.0", "mit", "other"],
        "Mixed by genre (OANC and others); see the card", False,
        note="Licence is mixed and includes 'other'. Confirm before any shipped weights use it."),
    _hf("snli", "stanfordnlp/snli", ["cc-by-sa-4.0"], "CC-BY-SA-4.0", False),
    _hf("fewnerd", "DFKI-SLT/few-nerd", ["cc-by-sa-4.0"], "CC-BY-SA-4.0", True,
        note="Share-alike applies to the data only."),
    _hf("nemotron_pii", "nvidia/Nemotron-PII", ["cc-by-4.0"], "CC-BY-4.0", True),
    _hf("medmcqa", "openlifescienceai/medmcqa", ["apache-2.0"], "Apache-2.0", True),
    _hf("injections", "deepset/prompt-injections", ["apache-2.0"], "Apache-2.0", True,
        note="Only 662 rows."),
    _hf("gandalf_ignore", "Lakera/gandalf_ignore_instructions", ["mit"], "MIT", True),
    _hf("mosscap", "Lakera/mosscap_prompt_injection", ["mit"], "MIT", True),
    _hf("jailbreak_cls", "jackhhao/jailbreak-classification", ["apache-2.0"], "Apache-2.0", True),
    _hf("wild_jailbreak", "TrustAIRLab/in-the-wild-jailbreak-prompts", ["mit"], "MIT", True),
    _hf("neuralchemy_pi", "neuralchemy/Prompt-injection-dataset", ["apache-2.0"], "Apache-2.0", True),
    _hf("clinc", "clinc_oos", ["cc-by-3.0"], "CC-BY-3.0", False),
    Dataset("dailymed_labels", "A", "script", "https://dailymed.nlm.nih.gov/dailymed/", "Public domain (US Government)",
            ("public-domain",), "https://dailymed.nlm.nih.gov/dailymed/app-support-web-services.cfm", False,
            note="Built by scripts/build_label_corpus.py, which writes its own manifest."),
    Dataset("synthea", "A", "manual", "https://github.com/synthetichealth/synthea/releases", "Apache-2.0",
            ("apache-2.0",), "https://github.com/synthetichealth/synthea/releases", False,
            instructions="java -jar synthea-with-dependencies.jar -p 10000 --exporter.fhir.export true "
                         "(release from github.com/synthetichealth/synthea/releases)"),
    _hf("scifact", "allenai/scifact", ["cc-by-nc-2.0"], "CC-BY-NC-2.0", True, tier="B", revision="refs/convert/parquet"),
    _hf("healthver", "dwadden/healthver_entailment", ["cc-by-nc-2.0"], "CC-BY-NC-2.0", True, tier="B",
        extra_urls=("https://scifact.s3.us-west-2.amazonaws.com/longchecker/latest/data.tar.gz",),
        note="Script-based dataset; the data is the tarball its loading script names."),
    _hf("ai4privacy", "ai4privacy/pii-masking-400k", ["other"],
        "Custom licence: academic and non-commercial only, no derivatives or redistribution", True, tier="B",
        url="https://huggingface.co/datasets/ai4privacy/pii-masking-400k/blob/main/license.md"),
    Dataset("medquad", "B", "git", "https://github.com/abachaa/MedQuAD", "Unverified (MedlinePlus answers are copyrighted)",
            ("unverified",), "https://huggingface.co/datasets/lavita/MedQuAD", False,
            source="https://github.com/abachaa/MedQuAD"),
    Dataset("mimic_iv_note", "C", "manual", "https://physionet.org/content/mimic-iv-note/", "PhysioNet credentialed",
            ("physionet-credentialed",), "https://physionet.org/content/mimic-iv-note/", False,
            instructions="Complete the CITI 'Data or Specimens Only Research' course, sign the PhysioNet DUA and "
                         "request access at https://physionet.org/content/mimic-iv-note/ (about 1-2 weeks)."),
    Dataset("n2c2", "C", "manual", "https://portal.dbmi.hms.harvard.edu/projects/n2c2-nlp/", "n2c2 DUA",
            ("n2c2-dua",), "https://portal.dbmi.hms.harvard.edu/projects/n2c2-nlp/", False,
            instructions="Register at the DBMI Data Portal and sign the n2c2 data use agreement (about 1-2 weeks)."),
    Dataset("umls_rxnorm_full", "C", "manual", "https://uts.nlm.nih.gov/uts/signup-login", "UMLS licence",
            ("umls",), "https://uts.nlm.nih.gov/uts/signup-login", False,
            instructions="Create a UMLS Terminology Services account (free, 1-3 business days) and download RxNorm full."),
]}


# --- policy ------------------------------------------------------------------

def normalise_licence(value: str) -> str:
    return re.sub(r"\s+", "-", str(value).strip().lower())


def is_noncommercial(licence: str) -> bool:
    return bool(_NONCOMMERCIAL.search(licence))


def data_dir(root: Path, tier: str, name: str) -> Path:
    sub = "datasets" if tier == "A" else "external"
    return Path(root) / "data" / sub / name


def manifest_path(root: Path, tier: str, name: str) -> Path:
    if tier == "A":
        return Path(root) / "eval" / "benchmarks" / f"{name}.manifest.json"
    return Path(root) / "data" / "external" / "manifests" / f"{name}.manifest.json"


def _inside(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def check_destination(root: Path, tier: str, dest: Path) -> None:
    """Tier B and C data may only live under data/external/, tier A under data/datasets/."""
    allowed = Path(root) / "data" / ("datasets" if tier == "A" else "external")
    if tier not in ("A", "B", "C"):
        raise FetchError(f"unknown tier {tier!r}")
    if not _inside(allowed, Path(root)):
        raise FetchError(f"{allowed} resolves outside the repository tree")
    if not _inside(Path(dest), allowed):
        raise FetchError(f"tier {tier} data may only be placed under {allowed}, not {dest}")
    if tier != "A" and _inside(Path(dest), Path(root) / "eval"):
        raise FetchError("tier B/C data never goes in the repository")


def check_gitignored(root: Path, path: Path) -> None:
    """Tier B/C locations must be ignored by git, so the data can never be committed by accident."""
    if not (Path(root) / ".git").exists():
        return
    r = subprocess.run(["git", "-C", str(root), "check-ignore", "-q", str(path / "x")], capture_output=True)
    if r.returncode != 0:
        raise FetchError(f"{path} is not ignored by git; add it to .gitignore before fetching tier B/C data")


def check_registry_entry(d: Dataset, allow_unverified: bool = False) -> None:
    if d.tier == "A":
        for lid in d.licence_ids:
            if is_noncommercial(lid) or is_noncommercial(d.licence):
                raise LicenceError(f"{d.name}: a non-commercial licence ({d.licence}) cannot be tier A")
        ok = d.licence_verified and all(lid in COMMERCIAL_OK for lid in d.licence_ids)
        if not ok and not allow_unverified:
            raise LicenceError(f"{d.name}: licence ({d.licence}) is not verified as open for commercial use; "
                               f"confirm it, then pass --allow-unverified")
    if d.tier == "C" or d.kind == "manual":
        raise FetchError(f"{d.name} cannot be fetched by this script")


def check_card(d: Dataset, card_licences: list[str], card_text: str) -> str:
    """Compare the source card with the registry. Returns how the licence was confirmed."""
    got = {normalise_licence(x) for x in card_licences}
    if got:
        extra = got - set(d.licence_ids)
        if extra:
            raise LicenceError(f"{d.name}: the card names licence(s) {sorted(extra)} that the registry does not "
                               f"expect ({sorted(d.licence_ids)}); not fetching")
        if d.tier == "A":
            for g in got:
                if is_noncommercial(g):
                    raise LicenceError(f"{d.name}: card licence {g} is non-commercial")
        return "card_field"
    if d.card_pattern:
        if re.search(d.card_pattern, card_text or "", re.I):
            return "card_text"
        raise LicenceError(f"{d.name}: no licence on the card and the expected text was not found; not fetching")
    raise LicenceError(f"{d.name}: the card gives no licence; not fetching")


# --- hashing and manifests -----------------------------------------------------

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_tree(directory: Path) -> tuple[str, list[dict]]:
    files = []
    base = Path(directory)
    for p in sorted(base.rglob("*")):
        rel = p.relative_to(base)
        if p.is_file() and ".git" not in rel.parts and ".cache" not in rel.parts:
            files.append({"path": rel.as_posix(), "size": p.stat().st_size, "sha256": sha256_file(p)})
    overall = hashlib.sha256("\n".join(f"{f['path']}:{f['sha256']}" for f in files).encode()).hexdigest()
    return overall, files


def write_manifest(root: Path, d: Dataset, *, version: str, sha256: str, files: list[dict], licence_text: str,
                   licence_check: str, retrieved_at: str | None = None, extra: dict | None = None) -> Path:
    path = manifest_path(root, d.tier, d.name)
    manifest = {
        "name": d.name, "url": d.url, "version": version, "sha256": sha256, "licence": d.licence,
        "licence_text": licence_text[:LICENCE_TEXT_MAX], "licence_source_url": d.licence_source_url,
        "licence_verified": d.licence_verified, "licence_check": licence_check, "tier": d.tier,
        "retrieved_at": retrieved_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": files, "note": d.note, "tool_version": TOOL_VERSION, **(extra or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def validate_manifest(m: dict) -> list[str]:
    problems = []
    for k in ("name", "url", "version", "sha256", "licence", "licence_text", "tier", "retrieved_at"):
        if not m.get(k):
            problems.append(f"missing {k}")
    if m.get("tier") not in ("A", "B", "C"):
        problems.append("bad tier")
    if m.get("sha256") and not re.fullmatch(r"[0-9a-f]{64}", str(m["sha256"])):
        problems.append("sha256 is not a hex digest")
    if m.get("tier") == "A" and is_noncommercial(str(m.get("licence", ""))):
        problems.append("tier A with a non-commercial licence")
    return problems


# --- network (replaced in tests) ---------------------------------------------

def _hf_info(repo: str, revision: str | None):
    from huggingface_hub import HfApi

    return HfApi().dataset_info(repo, revision=revision or None)


def _hf_download_file(repo: str, filename: str, revision: str | None, local_dir: Path | None = None) -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(repo, filename, repo_type="dataset", revision=revision or None,
                                local_dir=str(local_dir) if local_dir else None))


def _hf_snapshot(repo: str, revision: str | None, local_dir: Path) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo, repo_type="dataset", revision=revision or None, local_dir=str(local_dir))


def _http_json(url: str) -> dict:
    import httpx

    r = httpx.get(url, timeout=60, follow_redirects=True)
    r.raise_for_status()
    return r.json()


def _http_download(url: str, dest: Path) -> None:
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    with httpx.stream("GET", url, timeout=120, follow_redirects=True) as r:
        r.raise_for_status()
        with dest.open("wb") as fh:
            for chunk in r.iter_bytes(1 << 20):
                fh.write(chunk)


def _git_clone(url: str, dest: Path) -> str:
    subprocess.run(["git", "clone", "--depth", "1", url, str(dest)], check=True, capture_output=True)
    return subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], check=True, capture_output=True,
                          text=True).stdout.strip()


def _network_error(exc: Exception) -> bool:
    names = {c.__name__ for c in type(exc).__mro__}
    return bool(names & {"ConnectError", "ConnectTimeout", "ReadTimeout", "TimeoutException", "NetworkError",
                         "OfflineModeIsEnabled", "LocalEntryNotFoundError", "ConnectionError", "Timeout",
                         "URLError", "gaierror"})


# --- fetchers ----------------------------------------------------------------

def _card_licences(info) -> list[str]:
    data = getattr(info, "card_data", None)
    value = getattr(data, "license", None) if data is not None else None
    if value is None and isinstance(data, dict):
        value = data.get("license")
    if not value:
        return []
    return [value] if isinstance(value, str) else [str(v) for v in value]


def _fetch_hf(root: Path, d: Dataset, stage: Path) -> tuple[str, str, str]:
    rev = d.revision or None
    info = _hf_info(d.source, None)
    readme = ""
    try:
        readme = _hf_download_file(d.source, "README.md", None, stage / "_card").read_text(encoding="utf-8", errors="replace")
    except Exception:
        pass
    check = check_card(d, _card_licences(info), readme)
    licence_text = f"Card licence: {_card_licences(info) or 'none in metadata'}\nCard: {d.url}\n"
    for sib in getattr(info, "siblings", None) or []:
        if re.match(r"licen[sc]e", Path(sib.rfilename).name, re.I):
            p = _hf_download_file(d.source, sib.rfilename, None, stage / "_card")
            licence_text += "\n--- " + sib.rfilename + " ---\n" + p.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"(?im)^.*licen[sc]e[^\n]*(\n[^\n]*){0,2}", readme) if not _card_licences(info) else None
    if m:
        licence_text += "\n--- card excerpt ---\n" + m.group(0)
    shutil.rmtree(stage / "_card", ignore_errors=True)
    data_stage = stage / "data"
    if not d.extra_urls:
        _hf_snapshot(d.source, rev, data_stage)
    for url in d.extra_urls:
        _http_download(url, data_stage / url.rsplit("/", 1)[-1])
    version = str(_hf_info(d.source, rev).sha) if rev else str(info.sha)
    return version, licence_text, check


def _fetch_openfda(root: Path, d: Dataset, stage: Path, parts: int | None) -> tuple[str, str, str]:
    meta = _http_json("https://api.fda.gov/download.json")
    label = meta["results"]["drug"]["label"]
    terms = meta.get("meta", {})
    licence_text = "\n".join(f"{k}: {terms[k]}" for k in ("disclaimer", "terms", "license", "last_updated") if k in terms)
    if "cc0" not in json.dumps(terms).lower() and "open.fda.gov/license" not in json.dumps(terms).lower():
        raise LicenceError("openfda: download.json does not point to the expected licence page; not fetching")
    partitions = label["partitions"]
    chosen = partitions if parts is None else partitions[:parts]
    (stage / "data").mkdir(parents=True, exist_ok=True)
    for p in chosen:
        _http_download(p["file"], stage / "data" / p["file"].rsplit("/", 1)[-1])
    return str(label.get("export_date") or terms.get("last_updated") or ""), licence_text, "download_json"


def _fetch_git(root: Path, d: Dataset, stage: Path) -> tuple[str, str, str]:
    sha = _git_clone(d.source, stage / "data")
    shutil.rmtree(stage / "data" / ".git", ignore_errors=True)
    return sha, f"Licence unverified. Source: {d.licence_source_url}", "unverified"


def fetch(name: str, root: Path = ROOT, *, dry_run: bool = False, allow_unverified: bool = False,
          force: bool = False, parts: int | None = 1) -> dict:
    d = REGISTRY[name]
    dest = data_dir(root, d.tier, name)
    check_destination(root, d.tier, dest)
    if dry_run:
        return {"name": name, "tier": d.tier, "licence": d.licence, "verified": d.licence_verified,
                "dest": str(dest), "action": "manual" if d.kind == "manual" else "fetch"}
    if d.kind == "manual":
        return {"name": name, "tier": d.tier, "action": "manual", "instructions": d.instructions}
    check_registry_entry(d, allow_unverified)
    if d.tier != "A":
        check_gitignored(root, dest)
    mpath = manifest_path(root, d.tier, name)
    if mpath.exists() and dest.exists() and not force:
        return {"name": name, "tier": d.tier, "action": "present", "manifest": str(mpath)}
    if d.kind == "script":
        raise FetchError(f"{name} is built by its own script: {d.note}")
    parent = dest.parent
    parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=parent))
    try:
        try:
            if d.kind == "hf":
                version, text, check = _fetch_hf(root, d, stage)
            elif d.kind == "openfda":
                version, text, check = _fetch_openfda(root, d, stage, parts)
            elif d.kind == "git":
                version, text, check = _fetch_git(root, d, stage)
            else:
                raise FetchError(f"unknown kind {d.kind}")
        except FetchError:
            raise
        except Exception as exc:
            if _network_error(exc):
                raise NetworkUnavailable(f"{name}: network unavailable ({type(exc).__name__}: {exc})") from None
            raise
        overall, files = hash_tree(stage / "data")
        if not files:
            raise FetchError(f"{name}: nothing was downloaded")
        if dest.exists():
            shutil.rmtree(dest)
        (stage / "data").replace(dest)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    path = write_manifest(root, d, version=version, sha256=overall, files=files, licence_text=text,
                          licence_check=check)
    return {"name": name, "tier": d.tier, "action": "fetched", "files": len(files), "sha256": overall,
            "manifest": str(path)}


def select(names: list[str], tier: str | None) -> list[str]:
    if not names or names == ["all"]:
        chosen = list(REGISTRY)
    else:
        unknown = [n for n in names if n not in REGISTRY]
        if unknown:
            raise FetchError(f"unknown dataset(s): {', '.join(unknown)}; known: {', '.join(REGISTRY)}")
        chosen = names
    if tier:
        chosen = [n for n in chosen if REGISTRY[n].tier == tier]
    return chosen


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch datasets with licence manifests.")
    ap.add_argument("datasets", nargs="*", help="dataset names, or 'all' (default)")
    ap.add_argument("--tier", choices=["A", "B", "C"])
    ap.add_argument("--dry-run", action="store_true", help="list datasets and licences; fetch nothing")
    ap.add_argument("--allow-unverified", action="store_true",
                    help="fetch a tier A dataset whose licence the registry has not verified")
    ap.add_argument("--force", action="store_true", help="fetch again even if present")
    ap.add_argument("--all-parts", action="store_true", help="openfda: every partition (default: the first)")
    ap.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)
    try:
        names = select(args.datasets, args.tier)
    except FetchError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    code = 0
    for n in names:
        d = REGISTRY[n]
        try:
            r = fetch(n, args.root, dry_run=args.dry_run, allow_unverified=args.allow_unverified,
                      force=args.force, parts=None if args.all_parts else 1)
        except NetworkUnavailable as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 3
        except FetchError as exc:
            print(f"Refused: {exc}", file=sys.stderr)
            code = 1
            continue
        if args.dry_run:
            mark = "verified" if d.licence_verified else "UNVERIFIED"
            print(f"[{d.tier}] {n:16} {d.licence}  ({mark})  -> {r['dest']}")
        elif r["action"] == "manual":
            print(f"[{d.tier}] {n}: manual. {r.get('instructions', '')}")
        else:
            print(f"[{d.tier}] {n}: {r['action']}" + (f", {r['files']} files, sha256 {r['sha256'][:12]}" if 'files' in r else ""))
    return code


if __name__ == "__main__":
    sys.exit(main())
