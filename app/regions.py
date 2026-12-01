"""Region profiles: the names, units and identifier formats a site works in.

A profile is a data file in app/data/regions/ (US, UK, EU, IN, AU, CA). It is selected per
site, or for the whole installation, and it supports region profiles; it is not
a statement of compliance with any law or approval by any body.

Region logic may only add evidence or make a result stricter:

- A drug-name synonym joins two names of the same single ingredient, so a
  question about acetaminophen can find a source that says paracetamol. Salts,
  esters and combinations are never merged, and a name can belong to only one
  ingredient (checked when the file loads).
- A laboratory conversion is exact and explicit. A number without a unit, or in
  a unit that is not listed for that analyte, is not converted: the caller
  treats it as missing, never as a guess.
- Identifier detectors (app/deid_regions.py) run for every region."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import unicodedata
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from . import config

log = logging.getLogger(__name__)

REGION_DIR = config.DATA_DIR / "regions"
PII_FORMATS = frozenset({
    "ssn", "mrn", "npi", "mbi", "nhs_number", "chi_number", "hc_number", "ni_number", "uk_postcode", "iban",
    "de_idnr", "fr_nir", "es_dni", "es_nie", "it_codice_fiscale", "nl_bsn", "be_insz",
    "in_aadhaar", "in_pan", "au_medicare", "au_tfn", "au_ihi", "ca_sin", "ca_bc_phn", "ca_ohip"})
DATE_ORDERS = ("DMY", "MDY", "YMD")
_REQUIRED = ("code", "name", "drug_synonyms", "preferred_names", "lab_units", "date_order", "decimal_separator",
             "pii_formats", "source_authority", "approval_register", "claim_wording")
_FORBIDDEN_CLAIMS = re.compile(r"complian|certif|\bapproved\b|cleared|accredit|endorse", re.IGNORECASE)
_WORD = re.compile(r"[^\W\d_](?:[^\W\d_]|['’-])*")


class RegionError(ValueError):
    """A region profile or one of its data files is invalid."""


# --- Units ------------------------------------------------------------------

@dataclass(frozen=True)
class Units:
    analytes: dict
    aliases: dict

    def unit_key(self, analyte: str, unit) -> str | None:
        """The listed spelling of a unit for this analyte, or None when the
        unit is missing, ambiguous or not listed."""
        spec = self.analytes.get(analyte)
        if spec is None or not isinstance(unit, str):
            return None
        raw = unit.strip().replace("µ", "u").replace("μ", "u").replace(" ", "").lower()
        if not raw:
            return None
        key = self.aliases.get(raw)
        if key is None:
            key = next((k for k in spec["units"] if k.lower() == raw), None)
        return key if key in spec["units"] else None

    def convert(self, analyte: str, value, unit, to: str | None = None) -> float | None:
        """value in `to` (default the analyte's canonical unit), or None when
        the value is not a finite non-negative number or the unit is missing or
        not listed for that analyte."""
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        value = float(value)
        if not math.isfinite(value) or value < 0:
            return None
        spec = self.analytes.get(analyte)
        src = self.unit_key(analyte, unit)
        dst = spec["canonical"] if (spec and to is None) else self.unit_key(analyte, to)
        if spec is None or src is None or dst is None:
            return None
        a, b = spec["units"][src], spec["units"][dst]
        canonical = value * a["mul"] + a["add"]
        out = (canonical - b["add"]) / b["mul"]
        return out if out >= 0 else None


@lru_cache(maxsize=1)
def units() -> Units:
    try:
        data = json.loads((REGION_DIR / "units.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RegionError(f"units.json: {exc}") from exc
    analytes = data.get("analytes")
    if not isinstance(analytes, dict) or not analytes:
        raise RegionError("units.json: no analytes")
    for name, spec in analytes.items():
        table = spec.get("units") if isinstance(spec, dict) else None
        if not isinstance(table, dict) or spec.get("canonical") not in table:
            raise RegionError(f"units.json: {name} needs units including its canonical unit")
        for unit, f in table.items():
            if not (isinstance(f.get("mul"), (int, float)) and f["mul"] > 0 and isinstance(f.get("add"), (int, float))):
                raise RegionError(f"units.json: {name} {unit} needs a positive mul and a numeric add")
        canon = table[spec["canonical"]]
        if canon["mul"] != 1 or canon["add"] != 0:
            raise RegionError(f"units.json: {name} canonical unit must have mul 1 and add 0")
    aliases = {k.lower(): v for k, v in (data.get("aliases") or {}).items()}
    return Units(analytes, aliases)


def convert_lab(analyte: str, value, unit, to: str | None = None) -> float | None:
    return units().convert(analyte, value, unit, to)


# --- Synonyms ---------------------------------------------------------------

@dataclass(frozen=True)
class Synonyms:
    groups: dict            # name -> frozenset of every name for the same ingredient (including itself)
    ingredient: dict        # name -> RxNorm ingredient id ("" when unknown)

    def of(self, word: str) -> frozenset[str]:
        group = self.groups.get(word.lower())
        return group - {word.lower()} if group else frozenset()

    def same(self, a: str, b: str) -> bool:
        a, b = a.lower(), b.lower()
        return a == b or b in self.groups.get(a, ())


def parse_synonyms(text: str, source: str = "synonyms.tsv") -> Synonyms:
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    cuis: dict[str, set[str]] = {}
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        cols = line.split("\t")
        if len(cols) < 4:
            raise RegionError(f"{source}:{n}: expected name_a, name_b, kind, rxcui")
        a, b, kind, cui = (c.strip().lower() if i < 2 else c.strip() for i, c in enumerate(cols[:4]))
        if not (_WORD.fullmatch(a) and _WORD.fullmatch(b)):
            raise RegionError(f"{source}:{n}: names must be single words")
        if a == b:
            raise RegionError(f"{source}:{n}: {a} listed as its own synonym")
        if cui and not cui.isdigit():
            raise RegionError(f"{source}:{n}: rxcui must be digits")
        for name in (a, b):
            parent.setdefault(name, name)
            cuis.setdefault(name, set())
        parent[find(a)] = find(b)
        if cui:
            cuis[a].add(cui)
            cuis[b].add(cui)
    members: dict[str, set[str]] = {}
    for name in parent:
        members.setdefault(find(name), set()).add(name)
    groups, ingredient = {}, {}
    for root, names in members.items():
        ids = set().union(*(cuis[x] for x in names))
        if len(ids) > 1:
            raise RegionError(f"{source}: {sorted(names)} map to different ingredients {sorted(ids)}")
        frozen = frozenset(names)
        for name in names:
            groups[name] = frozen
            ingredient[name] = next(iter(ids), "")
    return Synonyms(groups, ingredient)


@lru_cache(maxsize=4)
def _synonyms(filename: str) -> Synonyms:
    path = REGION_DIR / filename
    try:
        return parse_synonyms(path.read_text(encoding="utf-8"), filename)
    except OSError as exc:
        raise RegionError(f"{filename}: {exc}") from exc


# --- Identifier catalogue -----------------------------------------------------------

PII_BASES = ("reserved_unissued", "published_example", "constructed_unissued", "random_valid")
_GOLD_KINDS = frozenset({"SSN", "ID", "NHS NUMBER", "POSTCODE"})
_CATALOG_REGIONS = frozenset({"US", "UK", "EU", "IN", "AU", "CA"})


def _check_sources(items, where: str) -> None:
    if not isinstance(items, list):
        raise RegionError(f"{where}: sources must be a list")
    for src in items:
        if not (isinstance(src, dict) and str(src.get("url", "")).startswith("https://")
                and src.get("tier") in ("primary", "secondary")):
            raise RegionError(f"{where}: each source needs an https url and a tier of primary or secondary")


def validate_pii_catalog(data) -> dict:
    if not isinstance(data, dict) or not isinstance(data.get("formats"), dict):
        raise RegionError("pii_formats.json: needs a formats object")
    formats = data["formats"]
    if set(formats) != set(PII_FORMATS):
        raise RegionError(f"pii_formats.json: formats must be exactly {sorted(PII_FORMATS)}; "
                          f"missing {sorted(set(PII_FORMATS) - set(formats))}, extra {sorted(set(formats) - set(PII_FORMATS))}")
    for name, spec in formats.items():
        where = f"pii_formats.json: {name}"
        if not isinstance(spec, dict):
            raise RegionError(f"{where} must be an object")
        for key in ("label", "gold_kind", "regions", "basis", "basis_note", "checksum", "needs_label", "cues", "forms", "sources"):
            if key not in spec:
                raise RegionError(f"{where}: missing {key}")
        if spec["basis"] not in PII_BASES:
            raise RegionError(f"{where}: basis must be one of {PII_BASES}")
        if spec["gold_kind"] not in _GOLD_KINDS:
            raise RegionError(f"{where}: gold_kind must be one of {sorted(_GOLD_KINDS)}")
        if not (isinstance(spec["regions"], list) and spec["regions"] and set(spec["regions"]) <= _CATALOG_REGIONS):
            raise RegionError(f"{where}: regions must be a non-empty list of {sorted(_CATALOG_REGIONS)}")
        if not isinstance(spec["needs_label"], bool):
            raise RegionError(f"{where}: needs_label must be true or false")
        for key in ("cues", "forms"):
            if not (isinstance(spec[key], list) and spec[key] and all(isinstance(x, str) and x for x in spec[key])):
                raise RegionError(f"{where}: {key} must be a non-empty list of text")
        if not (isinstance(spec["basis_note"], str) and len(spec["basis_note"]) > 20):
            raise RegionError(f"{where}: basis_note must explain the basis")
        _check_sources(spec["sources"], where)
        if spec["basis"] in ("reserved_unissued", "published_example") and not spec["sources"] and name != "mrn":
            raise RegionError(f"{where}: a reserved or published basis must cite a source")
    for name, spec in (data.get("contacts") or {}).items():
        _check_sources(spec.get("sources"), f"pii_formats.json: contacts.{name}")
    return data


@lru_cache(maxsize=1)
def pii_catalog() -> dict:
    """How each identifier format is generated for synthetic text, and why a generated value is not a real one."""
    try:
        data = json.loads((REGION_DIR / "pii_formats.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RegionError(f"pii_formats.json: {exc}") from exc
    return validate_pii_catalog(data)


# --- Registers and source authority -------------------------------------------

def _norm_name(text) -> str:
    if not isinstance(text, str):
        return ""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return " ".join(re.findall(r"[a-z0-9]+", plain.lower()))


@dataclass(frozen=True)
class Register:
    """The medicines a region's approval register lists, by ingredient or product name."""

    name: str
    source: str
    version: str
    names: frozenset


def register_dir() -> Path:
    raw = os.environ.get("GC_REGISTER_DIR")
    return Path(raw) if raw else REGION_DIR / "registers"


def parse_register(data, expected: str, source: str = "register") -> Register:
    if not isinstance(data, dict):
        raise RegionError(f"{source}: must be an object")
    if data.get("register") != expected:
        raise RegionError(f"{source}: register must be {expected!r}, not {data.get('register')!r}")
    for key in ("source", "version"):
        if not (isinstance(data.get(key), str) and data[key].strip()):
            raise RegionError(f"{source}: {key} must say where the list came from and which release")
    names = data.get("names")
    if not (isinstance(names, list) and names and all(isinstance(n, str) and _norm_name(n) for n in names)):
        raise RegionError(f"{source}: names must be a non-empty list of medicine names")
    return Register(expected, data["source"], data["version"], frozenset(_norm_name(n) for n in names))


@lru_cache(maxsize=16)
def _register(code: str, directory: str) -> Register | None:
    path = Path(directory) / f"{code.lower()}.json"
    if not path.is_file():
        return None
    try:
        return parse_register(json.loads(path.read_text(encoding="utf-8")), _load(code).approval_register, path.name)
    except (OSError, ValueError) as exc:
        log.error("register for %s ignored (%s)", code, exc)
        return None


def register_for(code: str) -> Register | None:
    """The register loaded for a region, or None when none was supplied or the file is invalid."""
    return _register(code.upper(), str(register_dir()))


# --- Profiles ---------------------------------------------------------------

@dataclass(frozen=True)
class Profile:
    code: str
    name: str
    synonyms: Synonyms
    preferred_names: dict
    lab_units: dict
    date_order: str
    decimal_separator: str
    pii_formats: tuple
    source_authority: tuple
    approval_register: str
    claim_wording: str
    notes: tuple = ()
    also_accepts: tuple = ()
    raw: dict = field(default_factory=dict, compare=False, hash=False)

    def register(self) -> Register | None:
        return register_for(self.code)

    def register_status(self, drug) -> str:
        """`registered`, `not_registered` or `unknown`. Unknown when no register is
        loaded or there is no name: that never blocks anything. A medicine is
        registered when it, or another name of the same ingredient, is listed."""
        reg = self.register()
        key = _norm_name(drug)
        if reg is None or not key:
            return "unknown"
        names = {key} | {_norm_name(n) for n in self.synonyms.of(key)} if " " not in key else {key}
        return "registered" if names & reg.names else "not_registered"

    def source_regions(self, record) -> frozenset:
        """Region codes a source record claims: its own `region`, and the region of the
        authority named in `authority` when that is one a profile lists."""
        found = set()
        if isinstance(record, dict):
            region = record.get("region")
            if isinstance(region, str) and re.fullmatch(r"[A-Za-z]{2,3}", region.strip()):
                found.add(region.strip().upper())
            code = authority_region(record.get("authority"))
            if code:
                found.add(code)
        return frozenset(found)

    def foreign_regions(self, record) -> frozenset:
        """Regions a source claims that are not this profile's. Empty when the source names none."""
        return frozenset(c for c in self.source_regions(record) if c != self.code and c not in self.also_accepts)

    def synonyms_of(self, word: str) -> frozenset[str]:
        return self.synonyms.of(word)

    def preferred(self, word: str) -> str:
        return self.preferred_names.get(word.lower(), word.lower())

    def covers(self, term: str, vocab) -> bool:
        """Whether a source that uses another name for the same ingredient
        covers this term. Never true for a name with no listed synonym."""
        return bool(self.synonyms.of(term) & vocab) if self.synonyms.groups else False

    def expand_query(self, text: str) -> str:
        """The text with the other names of each ingredient it mentions
        appended, preferred name first. Unchanged when there is nothing to add."""
        seen = {w.group(0).lower() for w in _WORD.finditer(text)}
        extra: list[str] = []
        for word in sorted(seen):
            names = self.synonyms.of(word)
            if not names:
                continue
            pref = self.preferred(word)
            ordered = sorted(names, key=lambda n: (n != pref, n))
            extra.extend(n for n in ordered if n not in seen and n not in extra)
        return f"{text} {' '.join(extra)}" if extra else text

    def convert(self, analyte: str, value, unit, to: str | None = None) -> float | None:
        return convert_lab(analyte, value, unit, to)

    def display(self, analyte: str, value, unit) -> tuple[float, str] | None:
        """The value in this region's unit for the analyte, or None when the
        unit is missing or not listed, or the region has no unit for it."""
        target = self.lab_units.get(analyte)
        out = convert_lab(analyte, value, unit, target) if target else None
        return None if out is None else (out, target)


def _validate(data: dict, source: str) -> Profile:
    missing = [k for k in _REQUIRED if k not in data]
    if missing:
        raise RegionError(f"{source}: missing {', '.join(missing)}")
    code = data["code"]
    if not (isinstance(code, str) and re.fullmatch(r"[A-Z]{2,3}", code)):
        raise RegionError(f"{source}: code must be 2 or 3 capital letters")
    if source.lower().removesuffix(".json") != code.lower():
        raise RegionError(f"{source}: code {code} does not match the file name")
    if data["date_order"] not in DATE_ORDERS:
        raise RegionError(f"{source}: date_order must be one of {DATE_ORDERS}")
    if data["decimal_separator"] not in (".", ","):
        raise RegionError(f"{source}: decimal_separator must be . or ,")
    formats = data["pii_formats"]
    if not (isinstance(formats, list) and formats and all(f in PII_FORMATS for f in formats)
            and len(set(formats)) == len(formats)):
        raise RegionError(f"{source}: pii_formats must be distinct known formats {sorted(PII_FORMATS)}")
    authority = data["source_authority"]
    if not (isinstance(authority, list) and authority and all(isinstance(a, str) and a for a in authority)):
        raise RegionError(f"{source}: source_authority must be a list of names")
    if not (isinstance(data["approval_register"], str) and data["approval_register"]):
        raise RegionError(f"{source}: approval_register must be a name")
    for key in ("claim_wording", "name", "approval_register"):
        if _FORBIDDEN_CLAIMS.search(data[key]):
            raise RegionError(f"{source}: {key} must not claim compliance, certification or approval")
    if "supports region profiles" not in data["claim_wording"]:
        raise RegionError(f"{source}: claim_wording must say 'supports region profiles'")
    table = units()
    lab = data["lab_units"]
    if not isinstance(lab, dict):
        raise RegionError(f"{source}: lab_units must be an object")
    for analyte, unit in lab.items():
        spec = table.analytes.get(analyte)
        if spec is None or unit not in spec["units"]:
            raise RegionError(f"{source}: lab_units {analyte}={unit} is not in units.json")
    extra = data.get("also_accepts") or []
    if not (isinstance(extra, list) and all(isinstance(c, str) and re.fullmatch(r"[A-Z]{2,3}", c) for c in extra)):
        raise RegionError(f"{source}: also_accepts must be a list of region codes")
    synonyms = _synonyms(data["drug_synonyms"]) if data["drug_synonyms"] else Synonyms({}, {})
    preferred = data["preferred_names"]
    if not isinstance(preferred, dict):
        raise RegionError(f"{source}: preferred_names must be an object")
    for variant, choice in preferred.items():
        if not (isinstance(variant, str) and isinstance(choice, str)):
            raise RegionError(f"{source}: preferred_names must map names to names")
        if variant != choice and not synonyms.same(variant, choice):
            raise RegionError(f"{source}: preferred name {variant} -> {choice} is not a listed synonym pair")
    return Profile(code=code, name=data["name"], synonyms=synonyms,
                   preferred_names={k.lower(): v.lower() for k, v in preferred.items()},
                   lab_units=dict(lab), date_order=data["date_order"], decimal_separator=data["decimal_separator"],
                   pii_formats=tuple(formats), source_authority=tuple(authority),
                   approval_register=data["approval_register"], claim_wording=data["claim_wording"],
                   notes=tuple(data.get("notes") or ()),
                   also_accepts=tuple(c.upper() for c in (data.get("also_accepts") or ())), raw=data)


def available() -> list[str]:
    return sorted(p.stem.upper() for p in REGION_DIR.glob("*.json") if p.stem not in ("units", "pii_formats"))


def load(code: str) -> Profile:
    return _load((code or "").strip().upper() if isinstance(code, str) or code is None else "")


@lru_cache(maxsize=8)
def _load(code: str) -> Profile:
    if not re.fullmatch(r"[A-Z]{2,3}", code) or code == "UNITS":
        raise RegionError(f"unknown region {code!r}; available: {', '.join(available())}")
    path = REGION_DIR / f"{code.lower()}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise RegionError(f"unknown region {code!r}; available: {', '.join(available())}") from None
    except (OSError, ValueError) as exc:
        raise RegionError(f"{path.name}: {exc}") from exc
    return _validate(data, path.name)


@lru_cache(maxsize=1)
def _authority_index() -> dict:
    index: dict[str, str] = {}
    for code in available():
        try:
            profile = load(code)
        except RegionError:
            continue
        for label in profile.source_authority:
            index.setdefault(_norm_name(label), profile.code)
    return index


def authority_region(label) -> str | None:
    """The region whose profile lists this source authority, or None when no profile does."""
    return _authority_index().get(_norm_name(label))


def default_code() -> str:
    return (os.environ.get("GC_REGION") or "US").strip().upper()


def _site_map() -> dict[str, str]:
    out = {}
    for item in (os.environ.get("GC_SITE_REGIONS") or "").split(","):
        key, _, code = item.partition("=")
        if key.strip() and code.strip():
            out[key.strip().lower()] = code.strip().upper()
    return out


def site_regions_configured() -> bool:
    return bool(_site_map())


@lru_cache(maxsize=8)
def _default(raw: str | None) -> Profile:
    try:
        return load((raw or "US").strip().upper())
    except RegionError as exc:
        log.warning("GC_REGION is invalid (%s); using US", exc)
        return load("US")


def default_profile() -> Profile:
    return _default(os.environ.get("GC_REGION") or None)


def profile_for(site=None) -> Profile:
    """The profile for a site: its own region if it names one, else the
    GC_SITE_REGIONS entry for its key, else GC_REGION, else US. `site` may be a
    key, a dict, an object with key/region attributes, or None."""
    region, key = None, None
    if isinstance(site, str):
        key = site
    elif isinstance(site, dict):
        region, key = site.get("region"), site.get("key")
    elif site is not None:
        region, key = getattr(site, "region", None), getattr(site, "key", None)
    candidates = [region, _site_map().get(key.strip().lower()) if isinstance(key, str) else None]
    for code in candidates:
        if isinstance(code, str) and code.strip():
            try:
                return load(code)
            except RegionError as exc:
                log.warning("site region ignored (%s)", exc)
    return default_profile()


_current: ContextVar[Profile | None] = ContextVar("gc_region_profile", default=None)


def current() -> Profile:
    return _current.get() or default_profile()


@contextmanager
def use(profile: Profile | None):
    token = _current.set(profile)
    try:
        yield profile
    finally:
        _current.reset(token)


def reset_caches() -> None:
    _load.cache_clear()
    _default.cache_clear()
    _synonyms.cache_clear()
    _register.cache_clear()
    pii_catalog.cache_clear()
    _authority_index.cache_clear()
    units.cache_clear()
