import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "fetch_datasets.py"
spec = importlib.util.spec_from_file_location("fetch_datasets", SCRIPT)
fd = importlib.util.module_from_spec(spec)
sys.modules["fetch_datasets"] = fd
spec.loader.exec_module(fd)


@pytest.fixture()
def root(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("data/datasets/\ndata/external/\n")
    return tmp_path


class FakeHub:
    def __init__(self, licences=("mit",), readme="# card", siblings=(), sha="abc123"):
        self.licences, self.readme, self.siblings, self.sha = licences, readme, siblings, sha
        self.snapshots = 0

    def info(self, repo, revision):
        card = SimpleNamespace(license=list(self.licences)) if self.licences else SimpleNamespace(license=None)
        return SimpleNamespace(sha=self.sha, card_data=card,
                               siblings=[SimpleNamespace(rfilename=s) for s in self.siblings])

    def file(self, repo, filename, revision, local_dir=None):
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.readme if filename == "README.md" else "LICENCE TEXT HERE")
        return p

    def snapshot(self, repo, revision, local_dir):
        self.snapshots += 1
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "train.parquet").write_bytes(b"rows")
        (Path(local_dir) / ".cache").mkdir()
        (Path(local_dir) / ".cache" / "x").write_text("ignored")


def install(monkeypatch, hub):
    monkeypatch.setattr(fd, "_hf_info", hub.info)
    monkeypatch.setattr(fd, "_hf_download_file", hub.file)
    monkeypatch.setattr(fd, "_hf_snapshot", hub.snapshot)


# --- registry ----------------------------------------------------------------

def test_registry_tiers_and_licences_are_consistent():
    for d in fd.REGISTRY.values():
        assert d.tier in "ABC" and d.licence and d.licence_source_url and d.url
        if d.tier == "A":
            assert not fd.is_noncommercial(d.licence), d.name
            assert not any(fd.is_noncommercial(x) for x in d.licence_ids), d.name
            if d.licence_verified:
                assert all(x in fd.COMMERCIAL_OK for x in d.licence_ids), d.name
        if any(fd.is_noncommercial(x) for x in d.licence_ids):
            assert d.tier != "A", d.name


def test_known_licences_match_the_plan():
    r = fd.REGISTRY
    for n in ("pubmedqa", "medhallu", "pubhealth", "nemotron_pii", "fewnerd", "medmcqa", "injections", "openfda_labels"):
        assert r[n].tier == "A"
    for n in ("scifact", "healthver", "ai4privacy", "medquad"):
        assert r[n].tier == "B"
    for n in ("mimic_iv_note", "n2c2", "umls_rxnorm_full"):
        assert r[n].tier == "C"


@pytest.mark.parametrize("lic,nc", [("cc-by-nc-2.0", True), ("CC-BY-NC-SA-4.0", True), ("non-commercial", True),
                                     ("Academic use only", True), ("cc-by-4.0", False), ("mit", False),
                                     ("apache-2.0", False), ("cc-by-sa-4.0", False), ("cc0-1.0", False)])
def test_noncommercial_detection(lic, nc):
    assert fd.is_noncommercial(lic) is nc


def test_selection():
    assert set(fd.select([], "C")) == {"mimic_iv_note", "n2c2", "umls_rxnorm_full"}
    assert fd.select(["pubmedqa", "scifact"], "A") == ["pubmedqa"]
    assert fd.select(["all"], None) == list(fd.REGISTRY)
    with pytest.raises(fd.FetchError):
        fd.select(["nope"], None)


# --- destinations ------------------------------------------------------------

def test_tier_b_and_c_refused_outside_external(root):
    for tier in "BC":
        for bad in (root / "data" / "datasets" / "x", root / "eval" / "benchmarks" / "x", root / "x",
                    root / "data" / "external" / ".." / "datasets" / "x", Path("/tmp/x")):
            with pytest.raises(fd.FetchError):
                fd.check_destination(root, tier, bad)
        fd.check_destination(root, tier, root / "data" / "external" / "x")
    with pytest.raises(fd.FetchError):
        fd.check_destination(root, "A", root / "data" / "external" / "x")
    fd.check_destination(root, "A", root / "data" / "datasets" / "x")
    with pytest.raises(fd.FetchError):
        fd.check_destination(root, "Z", root / "data" / "datasets" / "x")


def test_symlink_escape_is_caught(root, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    (root / "data").mkdir()
    (root / "data" / "external").symlink_to(outside)
    with pytest.raises(fd.FetchError):
        fd.check_destination(root, "B", root / "data" / "external" / "scifact")


def test_destinations_derived_from_tier(root):
    assert fd.data_dir(root, "A", "x") == root / "data" / "datasets" / "x"
    assert fd.data_dir(root, "B", "x") == root / "data" / "external" / "x"
    assert fd.manifest_path(root, "A", "x") == root / "eval" / "benchmarks" / "x.manifest.json"
    assert fd.manifest_path(root, "B", "x") == root / "data" / "external" / "manifests" / "x.manifest.json"
    assert fd.manifest_path(root, "C", "x").parts[-3:-1] == ("external", "manifests")


def test_tier_b_refused_when_not_gitignored(tmp_path, monkeypatch):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    install(monkeypatch, FakeHub(licences=("cc-by-nc-2.0",)))
    with pytest.raises(fd.FetchError, match="not ignored"):
        fd.fetch("scifact", tmp_path)
    assert not (tmp_path / "data" / "external" / "scifact").exists()


# --- fetching and manifests --------------------------------------------------

def test_fetch_tier_a_writes_manifest(root, monkeypatch):
    install(monkeypatch, FakeHub())
    r = fd.fetch("pubmedqa", root)
    assert r["action"] == "fetched"
    dest = root / "data" / "datasets" / "pubmedqa"
    assert (dest / "train.parquet").read_bytes() == b"rows"
    m = json.loads((root / "eval" / "benchmarks" / "pubmedqa.manifest.json").read_text())
    assert fd.validate_manifest(m) == []
    assert m["tier"] == "A" and m["licence"] == "MIT" and m["version"] == "abc123" and len(m["sha256"]) == 64
    assert m["licence_check"] == "card_field" and "mit" in m["licence_text"]
    assert [f["path"] for f in m["files"]] == ["train.parquet"]
    assert m["files"][0]["sha256"] == fd.sha256_file(dest / "train.parquet")
    assert fd.fetch("pubmedqa", root)["action"] == "present"


def test_fetch_tier_b_manifest_stays_outside_repo_tree(root, monkeypatch):
    install(monkeypatch, FakeHub(licences=("cc-by-nc-2.0",)))
    fd.fetch("scifact", root)
    assert (root / "data" / "external" / "scifact" / "train.parquet").exists()
    assert (root / "data" / "external" / "manifests" / "scifact.manifest.json").exists()
    assert not (root / "eval" / "benchmarks" / "scifact.manifest.json").exists()
    assert not (root / "data" / "datasets" / "scifact").exists()
    out = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "-uall"], capture_output=True, text=True).stdout
    assert "scifact" not in out


def test_licence_text_copied_from_license_file(root, monkeypatch):
    install(monkeypatch, FakeHub(licences=("other",), siblings=("LICENSE", "README.md")))
    fd.fetch("ai4privacy", root)
    m = json.loads((root / "data" / "external" / "manifests" / "ai4privacy.manifest.json").read_text())
    assert "LICENCE TEXT HERE" in m["licence_text"]


def test_card_licence_mismatch_stops_before_download(root, monkeypatch):
    hub = FakeHub(licences=("cc-by-nc-4.0",))
    install(monkeypatch, hub)
    with pytest.raises(fd.LicenceError):
        fd.fetch("pubmedqa", root)
    assert hub.snapshots == 0
    assert not (root / "data" / "datasets" / "pubmedqa").exists()
    assert not (root / "eval" / "benchmarks" / "pubmedqa.manifest.json").exists()
    assert not any(p.name.startswith(".pubmedqa") for p in (root / "data" / "datasets").iterdir())


def test_card_with_extra_licence_refused(root, monkeypatch):
    hub = FakeHub(licences=("mit", "cc-by-nc-4.0"))
    install(monkeypatch, hub)
    with pytest.raises(fd.LicenceError):
        fd.fetch("pubmedqa", root)
    assert hub.snapshots == 0


def test_card_without_licence_refused(root, monkeypatch):
    hub = FakeHub(licences=())
    install(monkeypatch, hub)
    with pytest.raises(fd.LicenceError, match="no licence"):
        fd.fetch("pubmedqa", root)
    assert hub.snapshots == 0


def test_card_text_licence_accepted_and_rejected(root, monkeypatch):
    install(monkeypatch, FakeHub(licences=(), readme="- **License:** [MIT License](https://x)\nmore"))
    assert fd.fetch("medhallu", root)["action"] == "fetched"
    m = json.loads((root / "eval" / "benchmarks" / "medhallu.manifest.json").read_text())
    assert m["licence_check"] == "card_text" and "MIT License" in m["licence_text"]
    install(monkeypatch, FakeHub(licences=(), readme="- **License:** CC BY-NC"))
    with pytest.raises(fd.LicenceError):
        fd.fetch("medhallu", root, force=True)


def test_unverified_tier_a_needs_flag(root, monkeypatch):
    hub = FakeHub(licences=("cc-by-sa-4.0",))
    install(monkeypatch, hub)
    with pytest.raises(fd.LicenceError, match="allow-unverified"):
        fd.fetch("snli", root)
    assert hub.snapshots == 0
    assert fd.fetch("snli", root, allow_unverified=True)["action"] == "fetched"
    m = json.loads((root / "eval" / "benchmarks" / "snli.manifest.json").read_text())
    assert m["licence_verified"] is False


def test_noncommercial_tier_a_never_allowed(root, monkeypatch):
    bad = fd.Dataset("evil", "A", "hf", "u", "CC-BY-NC-4.0", ("cc-by-nc-4.0",), "u", True, source="x/y")
    monkeypatch.setitem(fd.REGISTRY, "evil", bad)
    install(monkeypatch, FakeHub(licences=("cc-by-nc-4.0",)))
    with pytest.raises(fd.LicenceError, match="non-commercial"):
        fd.fetch("evil", root, allow_unverified=True)


def test_tier_c_and_manual_are_not_fetched(root, monkeypatch):
    hub = FakeHub()
    install(monkeypatch, hub)
    r = fd.fetch("mimic_iv_note", root)
    assert r["action"] == "manual" and "PhysioNet" in r["instructions"]
    assert fd.fetch("synthea", root)["action"] == "manual"
    assert hub.snapshots == 0
    assert not (root / "data").exists()


def test_dry_run_touches_nothing_and_needs_no_network(root, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")

    for n in ("_hf_info", "_hf_download_file", "_hf_snapshot", "_http_json", "_http_download"):
        monkeypatch.setattr(fd, n, boom)
    for n in fd.REGISTRY:
        r = fd.fetch(n, root, dry_run=True)
        assert r["licence"] if "licence" in r else r["action"]
    assert not (root / "data").exists() and not (root / "eval").exists()


def test_offline_leaves_nothing_behind(root, monkeypatch):
    import httpx

    def down(*a, **k):
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(fd, "_hf_info", down)
    with pytest.raises(fd.NetworkUnavailable):
        fd.fetch("pubmedqa", root)
    assert not (root / "eval" / "benchmarks" / "pubmedqa.manifest.json").exists()
    assert not (root / "data" / "datasets" / "pubmedqa").exists()
    assert list((root / "data" / "datasets").iterdir()) == []


def test_offline_during_download_leaves_nothing(root, monkeypatch):
    import httpx

    install(monkeypatch, FakeHub())

    def partial(repo, revision, local_dir):
        Path(local_dir).mkdir(parents=True, exist_ok=True)
        (Path(local_dir) / "half.parquet").write_bytes(b"x")
        raise httpx.ReadTimeout("slow")

    monkeypatch.setattr(fd, "_hf_snapshot", partial)
    with pytest.raises(fd.NetworkUnavailable):
        fd.fetch("pubmedqa", root)
    assert list((root / "data" / "datasets").iterdir()) == []
    assert not (root / "eval" / "benchmarks" / "pubmedqa.manifest.json").exists()


def test_cli_offline_exit_code(root, monkeypatch, capsys):
    import httpx

    monkeypatch.setattr(fd, "_hf_info", lambda *a, **k: (_ for _ in ()).throw(httpx.ConnectError("x")))
    assert fd.main(["pubmedqa", "--root", str(root)]) == 3
    assert "network unavailable" in capsys.readouterr().err


def test_cli_dry_run_lists_every_tier_a_dataset_with_licence(capsys):
    assert fd.main(["--tier", "A", "--dry-run"]) == 0
    out = capsys.readouterr().out
    for n, d in fd.REGISTRY.items():
        if d.tier == "A":
            assert n in out and d.licence in out
    assert "scifact" not in out


def test_cli_unknown_dataset(capsys):
    assert fd.main(["nope"]) == 2


def test_cli_refusal_exit_code(root, monkeypatch, capsys):
    install(monkeypatch, FakeHub(licences=("cc-by-nc-4.0",)))
    assert fd.main(["pubmedqa", "--root", str(root)]) == 1
    assert "Refused" in capsys.readouterr().err


def test_openfda_manifest_and_licence_check(root, monkeypatch):
    meta = {"meta": {"disclaimer": "Do not rely", "terms": "https://open.fda.gov/terms/",
                     "license": "https://open.fda.gov/license/", "last_updated": "2026-11-20"},
            "results": {"drug": {"label": {"export_date": "2026-11-20", "partitions": [
                {"file": "https://download.open.fda.gov/drug/label/drug-label-0001-of-0002.json.zip"},
                {"file": "https://download.open.fda.gov/drug/label/drug-label-0002-of-0002.json.zip"}]}}}}
    got = []
    monkeypatch.setattr(fd, "_http_json", lambda url: meta)
    monkeypatch.setattr(fd, "_http_download", lambda url, dest: (got.append(url), Path(dest).parent.mkdir(parents=True, exist_ok=True), Path(dest).write_bytes(b"zip")))
    fd.fetch("openfda_labels", root)
    assert len(got) == 1
    m = json.loads((root / "eval" / "benchmarks" / "openfda_labels.manifest.json").read_text())
    assert m["version"] == "2026-11-20" and "open.fda.gov/license" in m["licence_text"]
    fd.fetch("openfda_labels", root, force=True, parts=None)
    assert len(got) == 3
    meta["meta"]["license"] = "https://example.com/proprietary"
    meta["meta"]["terms"] = "https://example.com/terms"
    with pytest.raises(fd.LicenceError):
        fd.fetch("openfda_labels", root, force=True)


def test_validate_manifest():
    good = {"name": "n", "url": "u", "version": "v", "sha256": "a" * 64, "licence": "MIT", "licence_text": "t",
            "tier": "A", "retrieved_at": "now"}
    assert fd.validate_manifest(good) == []
    assert "missing licence_text" in fd.validate_manifest({**good, "licence_text": ""})
    assert fd.validate_manifest({**good, "sha256": "xyz"})
    assert fd.validate_manifest({**good, "tier": "D"})
    assert fd.validate_manifest({**good, "licence": "CC-BY-NC-4.0"})


def test_committed_manifests_are_valid_and_tier_a_only():
    bench = SCRIPT.parent.parent / "eval" / "benchmarks"
    for p in bench.glob("*.manifest.json"):
        m = json.loads(p.read_text())
        assert fd.validate_manifest(m) == [], p.name
        assert m["tier"] == "A", f"{p.name}: only tier A manifests are committed"


def test_hash_tree_is_order_independent_and_content_sensitive(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "x").write_text("1")
    (tmp_path / "b").write_text("2")
    h1, files = fd.hash_tree(tmp_path)
    assert [f["path"] for f in files] == ["a/x", "b"]
    (tmp_path / "b").write_text("3")
    assert fd.hash_tree(tmp_path)[0] != h1
