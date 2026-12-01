"""Region profiles: schema validation, drug synonyms, laboratory units, profile selection."""

from __future__ import annotations

import json
import math
import re
import shutil
import threading
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from app import regions

DATA = Path(__file__).resolve().parent.parent / "app" / "data" / "regions"
FORBIDDEN = re.compile(r"complian|certif|approved by|cleared|accredit|endorse|HIPAA|GDPR", re.IGNORECASE)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for name in ("GC_REGION", "GC_SITE_REGIONS"):
        monkeypatch.delenv(name, raising=False)
    regions.reset_caches()
    yield
    regions.reset_caches()


@pytest.fixture()
def workdir(tmp_path, monkeypatch):
    target = tmp_path / "regions"
    shutil.copytree(DATA, target)
    monkeypatch.setattr(regions, "REGION_DIR", target)
    regions.reset_caches()
    return target


def edit(path: Path, **changes):
    data = json.loads(path.read_text())
    for key, value in changes.items():
        if value is KeyError:
            data.pop(key)
        else:
            data[key] = value
    path.write_text(json.dumps(data))
    regions.reset_caches()


def raw_rows():
    rows = []
    for line in (DATA / "synonyms.tsv").read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.startswith("#"):
            rows.append(line.split("\t"))
    return rows


# --- Loader and schema --------------------------------------------------------------------

def test_the_profiles_load_and_say_what_they_support():
    assert regions.available() == ["AU", "CA", "EU", "IN", "UK", "US"]
    for code in regions.available():
        p = regions.load(code)
        assert p.code == code
        assert p.claim_wording == f"supports region profiles ({code})"
        assert p.date_order in regions.DATE_ORDERS
        assert p.pii_formats and set(p.pii_formats) <= regions.PII_FORMATS
        assert p.synonyms.groups


def test_profile_contents_match_the_regions():
    us, uk, eu = (regions.load(c) for c in ("US", "UK", "EU"))
    assert us.date_order == "MDY" and uk.date_order == "DMY" and eu.date_order == "DMY"
    assert us.lab_units["glucose"] == "mg/dL" and uk.lab_units["glucose"] == "mmol/L"
    assert us.lab_units["hba1c"] == "%" and uk.lab_units["hba1c"] == "mmol/mol"
    assert "bun" in us.lab_units and "urea" in uk.lab_units and "urea" not in us.lab_units
    assert {"nhs_number", "chi_number", "hc_number", "ni_number"} <= set(uk.pii_formats)
    assert {"fr_nir", "es_dni", "es_nie", "it_codice_fiscale", "nl_bsn", "be_insz", "de_idnr", "iban"} <= set(eu.pii_formats)
    assert {"ssn", "npi", "mbi"} <= set(us.pii_formats)
    assert "dm+d" in uk.source_authority and uk.approval_register == "dm+d"
    assert us.preferred("paracetamol") == "acetaminophen" and uk.preferred("acetaminophen") == "paracetamol"
    assert uk.preferred("epinephrine") == "adrenaline"


@pytest.mark.parametrize("code", ["XX", "", "u", "units", "../us", "USA1", None])
def test_unknown_or_malformed_region_codes_are_refused(code):
    with pytest.raises(regions.RegionError):
        regions.load(code)


def test_code_is_case_insensitive():
    assert regions.load("uk") is regions.load("UK")


@pytest.mark.parametrize("field", ["code", "name", "drug_synonyms", "preferred_names", "lab_units", "date_order",
                                   "decimal_separator", "pii_formats", "source_authority", "approval_register",
                                   "claim_wording"])
def test_every_field_is_required(workdir, field):
    edit(workdir / "uk.json", **{field: KeyError})
    with pytest.raises(regions.RegionError, match=field):
        regions.load("UK")


@pytest.mark.parametrize("changes", [
    {"code": "uk"}, {"code": "GBR1"}, {"code": "US"},
    {"date_order": "DDMM"}, {"date_order": ""},
    {"decimal_separator": ";"}, {"decimal_separator": ""},
    {"pii_formats": []}, {"pii_formats": ["made_up"]}, {"pii_formats": ["iban", "iban"]}, {"pii_formats": "iban"},
    {"source_authority": []}, {"source_authority": [""]}, {"source_authority": "MHRA"},
    {"approval_register": ""}, {"approval_register": "NHS approved register"},
    {"claim_wording": "HIPAA compliant"}, {"claim_wording": "UK region"}, {"claim_wording": "supports region profiles, certified"},
    {"name": "GDPR compliant United Kingdom"},
    {"lab_units": {"glucose": "furlongs"}}, {"lab_units": {"unobtainium": "mmol/L"}}, {"lab_units": []},
    {"preferred_names": {"paracetamol": "ibuprofen"}}, {"preferred_names": []}, {"preferred_names": {"a": 1}},
    {"drug_synonyms": "missing.tsv"},
])
def test_invalid_profiles_are_refused(workdir, changes):
    edit(workdir / "uk.json", **changes)
    with pytest.raises(regions.RegionError):
        regions.load("UK")


def test_a_profile_may_have_no_synonym_file(workdir):
    edit(workdir / "uk.json", drug_synonyms="", preferred_names={})
    p = regions.load("UK")
    assert p.synonyms_of("paracetamol") == frozenset()
    assert p.expand_query("acetaminophen dose") == "acetaminophen dose"
    assert not p.covers("acetaminophen", {"paracetamol"})


def test_malformed_json_is_a_region_error(workdir):
    (workdir / "uk.json").write_text("{not json")
    regions.reset_caches()
    with pytest.raises(regions.RegionError):
        regions.load("UK")


def test_data_files_make_no_compliance_claims():
    for path in list(DATA.glob("*.json")) + [DATA / "synonyms.tsv"]:
        text = path.read_text(encoding="utf-8")
        assert not FORBIDDEN.search(text), f"{path.name}: {FORBIDDEN.search(text).group(0)}"


def test_data_files_cite_their_sources():
    header = "".join(l for l in (DATA / "synonyms.tsv").read_text().splitlines(True) if l.startswith("#"))
    for source in ("RxNorm", "rxnav.nlm.nih.gov", "United_States_Adopted_Name", "British_Approved_Name", "2026-11-28"):
        assert source in header
    units = json.loads((DATA / "units.json").read_text())
    assert any("ngsp.org" in s for s in units["_sources"]) and any("labcorp" in s for s in units["_sources"])


# --- Units ------------------------------------------------------------------------------

U = regions.convert_lab


@pytest.mark.parametrize("analyte,value,unit,to,expected", [
    ("glucose", 100, "mg/dL", None, 5.551),
    ("glucose", 5.551, "mmol/L", "mg/dL", 100.0),
    ("glucose", 126, "mg/dL", "mmol/L", 6.99426),
    ("glucose", 7, "mmol/L", "mg/dL", 126.1034),
    ("creatinine", 1.0, "mg/dL", None, 88.4),
    ("creatinine", 1.2, "mg/dL", "umol/L", 106.08),
    ("creatinine", 0.106, "mmol/L", "umol/L", 106.0),
    ("creatinine", 106, "umol/L", "mg/dL", 1.19910),
    ("cholesterol", 200, "mg/dL", None, 5.172),
    ("cholesterol", 5.2, "mmol/L", "mg/dL", 201.08),
    ("bilirubin", 1.0, "mg/dL", None, 17.104),
    ("bilirubin", 34.208, "umol/L", "mg/dL", 2.0),
    ("urea", 30, "mg/dL", None, 4.995),
    ("bun", 14, "mg/dL", None, 4.998),
    ("haemoglobin", 14, "g/dL", "g/L", 140.0),
    ("haemoglobin", 130, "g/L", "g/dL", 13.0),
    ("hba1c", 6.5, "%", "mmol/mol", 47.52996),
    ("hba1c", 7.0, "%", None, 52.99519),
    ("hba1c", 48, "mmol/mol", "%", 6.54304),
])
def test_conversions_are_exact(analyte, value, unit, to, expected):
    assert U(analyte, value, unit, to) == pytest.approx(expected, rel=2e-5)


def test_ngsp_master_equation_holds():
    for ifcc in (20, 31, 42, 48, 53, 64, 75, 97, 120):
        ngsp = U("hba1c", ifcc, "mmol/mol", "%")
        assert ngsp == pytest.approx(0.09148 * ifcc + 2.152, abs=1e-4)


def test_factors_agree_with_their_molar_mass_basis():
    table = regions.units()
    for name, spec in table.analytes.items():
        if "molar_mass" not in spec:
            continue
        derived = spec["scale_basis"] / spec["molar_mass"]
        listed = spec["units"]["mg/dL"]["mul"]
        assert listed == pytest.approx(derived, rel=1e-3), name


def test_the_labcorp_factors_are_reproduced():
    assert U("glucose", 1, "mg/dL") == pytest.approx(0.0555, rel=2e-3)
    assert U("creatinine", 1, "mg/dL") == pytest.approx(88.4, rel=1e-6)
    assert U("cholesterol", 1, "mg/dL") == pytest.approx(0.0259, rel=2e-3)
    assert U("bilirubin", 1, "mg/dL") == pytest.approx(17.1, rel=1e-3)
    assert U("bun", 1, "mg/dL") == pytest.approx(0.357, rel=1e-6)
    assert U("haemoglobin", 1, "g/dL") == 10


def test_urea_and_bun_are_never_mixed_up():
    bun, urea = U("bun", 14, "mg/dL"), U("urea", 30, "mg/dL")
    assert bun == pytest.approx(urea, rel=5e-3)
    assert U("urea", 14, "mg/dL") != pytest.approx(U("bun", 14, "mg/dL"), rel=0.5)


@pytest.mark.parametrize("unit", ["mg/dL", "mg/dl", "MG/DL", " mg/dl ", "mg / dL", "mg/100mL", "mg/100 mL", "mg%"])
def test_mass_unit_spellings(unit):
    assert U("creatinine", 1, unit) == pytest.approx(88.4)


@pytest.mark.parametrize("unit", ["umol/L", "µmol/L", "μmol/L", "UMOL/L", "micromol/L", "micromoles/L", "mcmol/L", "umol/l"])
def test_micromolar_unit_spellings(unit):
    assert U("creatinine", 100, unit) == 100


@pytest.mark.parametrize("analyte,value,unit", [
    ("creatinine", 1.2, None), ("creatinine", 1.2, ""), ("creatinine", 1.2, "   "),
    ("creatinine", 1.2, "mg/L"), ("creatinine", 1.2, "mg"), ("creatinine", 1.2, "ng/mL"), ("creatinine", 1.2, "%"),
    ("creatinine", 1.2, "mmol"), ("creatinine", 1.2, "umol"), ("creatinine", 1.2, "mol/L"), ("creatinine", 1.2, 5),
    ("glucose", 5.5, None), ("glucose", 5.5, "%"), ("glucose", 5.5, "g/L"), ("glucose", 5.5, "mg/L"),
    ("hba1c", 6.5, "mg/dL"), ("hba1c", 6.5, None), ("hba1c", 6.5, "mmol/L"),
    ("haemoglobin", 14, "mmol/L"), ("haemoglobin", 14, "mg/dL"), ("cholesterol", 5, "g/L"),
    ("urea", 5, "mg/L"), ("bun", 5, "umol/L"), ("bilirubin", 1, "mg/L"),
    ("potassium", 4, "mmol/L"), ("", 4, "mmol/L"), (None, 4, "mmol/L"),
])
def test_an_unlabelled_or_unlisted_unit_is_never_converted(analyte, value, unit):
    assert U(analyte, value, unit) is None


@pytest.mark.parametrize("value", [None, "1.2", "", True, False, [], {}, float("nan"), float("inf"), float("-inf"), -1, -0.001])
def test_values_that_are_not_finite_non_negative_numbers_are_refused(value):
    assert U("creatinine", value, "mg/dL") is None


def test_zero_and_the_smallest_values():
    assert U("glucose", 0, "mg/dL") == 0
    assert U("creatinine", 0, "umol/L", "mg/dL") == 0
    assert U("hba1c", 0, "%") is None          # below the equation's intercept: not a real result
    assert U("hba1c", 2.0, "%") is None
    assert U("hba1c", 2.2, "%") == pytest.approx((2.2 - 2.152) / 0.09148, rel=1e-6)


def test_a_target_unit_that_is_not_listed_gives_none():
    assert U("glucose", 5, "mmol/L", "g/L") is None
    assert U("glucose", 5, "mmol/L", "") is None
    assert U("hba1c", 5, "mmol/mol", "mg/dL") is None


ALL_UNITS = [(a, u) for a, spec in regions.units().analytes.items() for u in spec["units"]]


@pytest.mark.parametrize("analyte,unit", ALL_UNITS)
def test_every_listed_unit_round_trips(analyte, unit):
    canonical = regions.units().analytes[analyte]["canonical"]
    for value in (0.5, 1, 7.3, 100, 2500):
        there = U(analyte, value, unit, canonical)
        if there is None:
            assert analyte == "hba1c"
            continue
        back = U(analyte, there, canonical, unit)
        assert back == pytest.approx(value, rel=0.005)
        assert back == pytest.approx(value, rel=1e-9)


@given(st.floats(min_value=0.01, max_value=5000, allow_nan=False), st.sampled_from(ALL_UNITS))
@settings(max_examples=200, deadline=None)
def test_round_trip_property_and_monotonic(value, pair):
    analyte, unit = pair
    canonical = regions.units().analytes[analyte]["canonical"]
    there = U(analyte, value, unit, canonical)
    if there is None:
        return
    assert U(analyte, there, canonical, unit) == pytest.approx(value, rel=1e-9)
    bigger = U(analyte, value * 1.01, unit, canonical)
    assert bigger is not None and bigger > there


def test_units_file_is_validated(workdir):
    path = workdir / "units.json"
    good = json.loads(path.read_text())
    for mutate in (
        lambda d: d["analytes"]["glucose"]["units"].pop("mmol/L"),
        lambda d: d["analytes"]["glucose"]["units"]["mg/dL"].update(mul=0),
        lambda d: d["analytes"]["glucose"]["units"]["mg/dL"].update(mul=-1),
        lambda d: d["analytes"]["glucose"]["units"]["mmol/L"].update(mul=2),
        lambda d: d["analytes"]["glucose"]["units"]["mg/dL"].pop("add"),
        lambda d: d.update(analytes={}),
        lambda d: d["analytes"].update(bad="x"),
    ):
        data = json.loads(json.dumps(good))
        mutate(data)
        path.write_text(json.dumps(data))
        regions.reset_caches()
        with pytest.raises(regions.RegionError):
            regions.units()
    path.write_text("nope")
    regions.reset_caches()
    with pytest.raises(regions.RegionError):
        regions.units()


def test_profile_display_uses_the_profile_unit():
    us, uk = regions.load("US"), regions.load("UK")
    assert uk.display("creatinine", 1.0, "mg/dL") == (pytest.approx(88.4), "umol/L")
    assert us.display("creatinine", 88.4, "umol/L") == (pytest.approx(1.0), "mg/dL")
    assert us.display("glucose", 5.551, "mmol/L") == (pytest.approx(100.0), "mg/dL")
    assert uk.display("hba1c", 6.5, "%") == (pytest.approx(47.52996, rel=2e-5), "mmol/mol")
    assert us.display("creatinine", 1.0, None) is None
    assert uk.display("bun", 14, "mg/dL") is None      # the UK profile reports urea, not BUN
    assert us.display("urea", 5, "mmol/L") is None
    assert uk.display("potassium", 4, "mmol/L") is None


# --- Synonyms ---------------------------------------------------------------------------

def test_the_seed_is_large_and_every_row_is_checked_against_rxnorm():
    rows = raw_rows()
    assert len(rows) >= 100
    for cols in rows:
        assert len(cols) == 6, cols
        a, b, kind, cui, rx_name, check = cols
        assert a == a.lower() and b == b.lower() and a != b
        assert re.fullmatch(r"[a-z][a-z'-]*", a) and re.fullmatch(r"[a-z][a-z'-]*", b)
        assert cui.isdigit() and rx_name and check in ("both", "one")
        assert kind in {"inn_usan", "ban_usan", "inn_ban", "inn_oldban", "oldban_inn", "usan_inn", "usan_oldban", "ban_inn",
                        "inn_oldname", "inn_common", "spelling"}


def test_no_name_maps_to_two_ingredients_and_no_ingredient_to_two_groups():
    by_name: dict[str, set[str]] = {}
    for a, b, _, cui, *_ in raw_rows():
        by_name.setdefault(a, set()).add(cui)
        by_name.setdefault(b, set()).add(cui)
    assert all(len(v) == 1 for v in by_name.values()), {k: v for k, v in by_name.items() if len(v) > 1}
    syn = regions.load("US").synonyms
    by_cui: dict[str, set[frozenset]] = {}
    for name, cui in by_name.items():
        by_cui.setdefault(next(iter(cui)), set()).add(syn.groups[name])
    assert all(len(v) == 1 for v in by_cui.values())
    for name, group in syn.groups.items():
        assert {syn.ingredient[n] for n in group} == {syn.ingredient[name]}


def test_every_expansion_stays_inside_one_ingredient():
    syn = regions.load("UK").synonyms
    for name in syn.groups:
        for other in syn.of(name):
            assert syn.ingredient[other] == syn.ingredient[name] != ""


@pytest.mark.parametrize("a,b", [
    ("carbimazole", "thiamazole"), ("carbimazole", "methimazole"), ("amfetamine", "dexamfetamine"),
    ("amphetamine", "dextroamphetamine"), ("methylergometrine", "ergometrine"), ("methylergonovine", "ergonovine"),
    ("nicotinamide", "niacin"), ("niacinamide", "niacin"), ("adrenaline", "noradrenaline"), ("epinephrine", "norepinephrine"),
    ("cefalexin", "cefradine"), ("cephalexin", "cephradine"), ("ephedrine", "pseudoephedrine"),
    ("levothyroxine", "liothyronine"), ("prednisone", "prednisolone"), ("hydralazine", "hydroxyzine"),
    ("salbutamol", "terbutaline"), ("amoxicillin", "ampicillin"), ("flucloxacillin", "cloxacillin"),
    ("dothiepin", "doxepin"), ("oestradiol", "estriol"), ("oestradiol", "oestrone"), ("sulfate", "hydrochloride"),
    ("sulfate", "phosphate"), ("sulfasalazine", "sulfadiazine"), ("sulfamethoxazole", "sulfadiazine"),
    ("tetracaine", "lidocaine"), ("lidocaine", "prilocaine"), ("phenobarbital", "pentobarbital"),
    ("pentobarbital", "secobarbital"), ("amobarbital", "pentobarbital"), ("paracetamol", "ibuprofen"),
    ("methicillin", "meticillin2"), ("glycerol", "nitroglycerin"), ("colecalciferol", "ergocalciferol"),
    ("hydroxyurea", "hydroxychloroquine"), ("chlorpheniramine", "chlorpromazine"), ("cyclosporine", "cyclophosphamide"),
    ("dexamfetamine", "lisdexamfetamine"), ("thiamazole", "propylthiouracil"), ("mesalazine", "sulfasalazine"),
])
def test_different_drugs_are_never_merged(a, b):
    for code in ("US", "UK", "EU"):
        syn = regions.load(code).synonyms
        assert not syn.same(a, b)
        assert b not in syn.of(a) and a not in syn.of(b)


@pytest.mark.parametrize("salt", ["hydrochloride", "sodium", "potassium", "acetate", "phosphate", "tartrate", "maleate",
                                  "succinate", "citrate", "bromide", "mesylate", "besylate", "fumarate", "nitrate",
                                  "calcium", "magnesium", "hydrobromide", "disodium", "monohydrate", "anhydrous",
                                  "extended-release", "tablets", "xr", "injection", "ointment", "cream", "oral"])
def test_salts_and_forms_have_no_synonyms(salt):
    assert regions.load("US").synonyms_of(salt) == frozenset()


def test_known_pairs_resolve_both_ways_and_case_insensitively():
    syn = regions.load("UK").synonyms
    for a, b in [("paracetamol", "acetaminophen"), ("adrenaline", "epinephrine"), ("salbutamol", "albuterol"),
                 ("pethidine", "meperidine"), ("glibenclamide", "glyburide"), ("furosemide", "frusemide"),
                 ("ciclosporin", "cyclosporine"), ("ciclosporin", "cyclosporin"), ("cyclosporine", "cyclosporin"),
                 ("rifampicin", "rifampin"), ("lidocaine", "lignocaine"), ("sulfate", "sulphate"),
                 ("aciclovir", "acyclovir"), ("noradrenaline", "norepinephrine"), ("levothyroxine", "thyroxine")]:
        assert syn.same(a, b) and syn.same(b, a) and syn.same(a.upper(), b.title())
        assert b in syn.of(a) and a in syn.of(b)
    assert regions.load("UK").synonyms.same("paracetamol", "paracetamol")
    assert not syn.same("paracetamol", "zzzz")
    assert syn.of("zzzz") == frozenset() and syn.of("") == frozenset()


def test_the_group_of_three_is_closed():
    syn = regions.load("US").synonyms
    assert syn.groups["cyclosporin"] == frozenset({"ciclosporin", "cyclosporine", "cyclosporin"})


def test_adrenaline_family_reflects_the_bnf_note():
    assert regions.load("UK").preferred("epinephrine") == "adrenaline"
    assert regions.load("US").preferred("adrenaline") == "epinephrine"


@pytest.mark.parametrize("text,match", [
    ("a\tb\tinn_usan", "expected name_a"),
    ("a b\tc\tinn_usan\t1", "single words"),
    ("a\ta\tinn_usan\t1", "own synonym"),
    ("a\tb\tinn_usan\tabc", "digits"),
    ("a\tb\tx\t1\na\tc\tx\t2", "different ingredients"),
    ("a\tb\tx\t1\nb\tc\tx\t\nc\td\tx\t2", "different ingredients"),
    ("a\tb\tx\t1\nc\td\tx\t2\nb\tc\tx\t", "different ingredients"),
    ("1a\tb\tx\t1", "single words"),
    ("a\t\tx\t1", "single words"),
])
def test_synonym_files_are_validated(text, match):
    with pytest.raises(regions.RegionError, match=match):
        regions.parse_synonyms(text)


def test_synonym_parsing_basics():
    syn = regions.parse_synonyms("# comment\n\nA\tB\tx\t7\nb\tc\tx\t\nd\te\tx\t\n")
    assert syn.of("a") == {"b", "c"} and syn.of("c") == {"a", "b"} and syn.of("d") == {"e"}
    assert syn.ingredient["c"] == "7" and syn.ingredient["d"] == ""
    assert syn.same("a", "c") and not syn.same("a", "d")


# --- Query expansion ----------------------------------------------------------------------

def test_expansion_adds_the_regional_name_first():
    uk = regions.load("UK")
    out = uk.expand_query("What is the acetaminophen dose for adults?")
    assert out.startswith("What is the acetaminophen dose for adults?")
    assert "paracetamol" in out.split()
    assert regions.load("US").expand_query("paracetamol dose").split()[-1] == "acetaminophen"


def test_expansion_is_a_no_op_without_a_listed_name():
    uk = regions.load("UK")
    for q in ["What is the dose of Caloradine?", "", "   ", "12345", "a b c"]:
        assert uk.expand_query(q) == q


def test_expansion_does_not_repeat_names_already_in_the_question():
    uk = regions.load("UK")
    q = "acetaminophen or paracetamol dose"
    assert uk.expand_query(q) == q


def test_expansion_handles_several_medicines_and_punctuation():
    out = regions.load("UK").expand_query("Is albuterol, with acetaminophen; and meperidine ok?")
    for word in ("salbutamol", "paracetamol", "pethidine"):
        assert word in out.split()


def test_expansion_of_a_salt_form_adds_only_the_same_ingredient_and_spelling():
    out = regions.load("UK").expand_query("albuterol sulfate inhaler")
    added = set(out.split()) - {"albuterol", "sulfate", "inhaler"}
    assert added == {"salbutamol", "sulphate"}


@given(st.text(alphabet=st.characters(blacklist_categories=("Cs",)), max_size=80))
@settings(max_examples=150, deadline=None)
def test_expansion_only_ever_appends(text):
    out = regions.load("UK").expand_query(text)
    assert out.startswith(text)
    if out != text:
        added = out[len(text):].split()
        syn = regions.load("UK").synonyms
        for word in added:
            assert word in syn.groups


def test_covers_is_directional_evidence_for_the_same_ingredient_only():
    uk = regions.load("UK")
    assert uk.covers("acetaminophen", {"paracetamol", "dose"})
    assert uk.covers("paracetamol", {"acetaminophen"})
    assert not uk.covers("acetaminophen", {"dose", "ibuprofen"})
    assert not uk.covers("carbimazole", {"thiamazole"})
    assert not uk.covers("acetaminophen", set())
    assert not uk.covers("unknownword", {"paracetamol"})


# --- Profile selection --------------------------------------------------------------------

def test_default_is_us_and_environment_overrides(monkeypatch):
    assert regions.default_profile().code == "US" and regions.current().code == "US"
    monkeypatch.setenv("GC_REGION", "uk")
    assert regions.default_profile().code == "UK" and regions.profile_for(None).code == "UK"
    monkeypatch.setenv("GC_REGION", "EU")
    assert regions.current().code == "EU"


def test_an_invalid_default_region_falls_back_to_us(monkeypatch, caplog):
    monkeypatch.setenv("GC_REGION", "ATLANTIS")
    assert regions.default_profile().code == "US"


def test_site_mapping(monkeypatch):
    monkeypatch.setenv("GC_REGION", "US")
    monkeypatch.setenv("GC_SITE_REGIONS", " st-marys = UK , berlin=EU,bad=NOPE,=UK,onlykey")
    assert regions.site_regions_configured()
    assert regions.profile_for("st-marys").code == "UK"
    assert regions.profile_for("ST-MARYS").code == "UK"
    assert regions.profile_for({"key": "berlin"}).code == "EU"
    assert regions.profile_for("bad").code == "US"
    assert regions.profile_for("elsewhere").code == "US"
    assert regions.profile_for("onlykey").code == "US"

    class Site:
        key, region = "berlin", None

    assert regions.profile_for(Site()).code == "EU"
    Site.region = "UK"
    assert regions.profile_for(Site()).code == "UK"
    assert regions.profile_for({"key": "berlin", "region": "uk"}).code == "UK"
    assert regions.profile_for({"region": "nonsense"}).code == "US"
    assert regions.profile_for(12345).code == "US"


def test_no_site_mapping_by_default():
    assert not regions.site_regions_configured()
    assert regions.profile_for("anything").code == "US"


def test_use_sets_and_restores_the_active_profile_per_thread():
    uk = regions.load("UK")
    seen = {}
    with regions.use(uk):
        assert regions.current() is uk
        t = threading.Thread(target=lambda: seen.update(other=regions.current().code))
        t.start()
        t.join()
        with regions.use(regions.load("EU")):
            assert regions.current().code == "EU"
        assert regions.current() is uk
    assert seen["other"] == "US"
    assert regions.current().code == "US"
    with pytest.raises(RuntimeError):
        with regions.use(uk):
            raise RuntimeError
    assert regions.current().code == "US"


def test_profile_objects_are_immutable():
    p = regions.load("UK")
    with pytest.raises(Exception):
        p.code = "XX"
    assert not math.isnan(len(p.pii_formats))
