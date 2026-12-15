"""The `groundcheck` command: verify, ask, demo, serve and admin, run in-process against the demo corpus."""

from __future__ import annotations

import json

import pytest

from app import cli, config, console, retrieval

Q = "What is the standard adult regimen of Caloradine?"
GOOD = "The standard adult regimen is 15 mg once daily, taken in the morning with food, for an initial course of 14 days."
WRONG_DOSE = "The standard adult regimen of Caloradine is 150 mg once daily for 14 days."
REWORDED = "The standard adult regimen of Caloradine is 15 mg once daily, taken in the morning with food, for an initial course of 14 days."


def run(capsys, *argv):
    code = console.main(list(argv))
    return code, capsys.readouterr().out


def test_verify_pass_exits_zero(capsys):
    code, out = run(capsys, "verify", "--question", Q, "--answer", GOOD)
    assert code == 0
    assert out.startswith("PASS")
    assert "CALO-001" in out


def test_verify_wrong_dose_exits_one_and_names_the_claim(capsys):
    code, out = run(capsys, "verify", "--question", Q, "--answer", WRONG_DOSE)
    assert code == 1
    assert out.startswith("FAIL  dose_unsupported")
    assert "Failing claim:" in out and "150 mg" in out


def test_verify_review_exits_two(capsys):
    code, out = run(capsys, "verify", "--question", Q, "--answer", REWORDED)
    assert code == 2
    assert out.startswith("REVIEW")


def test_verify_json_is_the_raw_result(capsys):
    code, out = run(capsys, "verify", "--question", Q, "--answer", WRONG_DOSE, "--json")
    body = json.loads(out)
    assert code == 1 and body["decision"] == "fail" and body["reason_code"] == "dose_unsupported"
    assert body["dose_issues"][0]["value"].startswith("150")


def test_verify_requires_question_and_answer(capsys):
    with pytest.raises(SystemExit) as exc:
        console.main(["verify", "--question", Q])
    assert exc.value.code == 2


def test_ask_answers_with_citation(capsys):
    code, out = run(capsys, "ask", "What is the dose of Caloradine for Veltris syndrome?")
    assert code == 0
    assert "15 mg" in out and "CALO-001" in out


def test_ask_refuses_an_absent_medicine(capsys):
    code, out = run(capsys, "ask", "What is the recommended dose of Zalortin for a patient with Veltris syndrome?")
    assert code == 1
    assert out.startswith("REFUSED")


def test_ask_json(capsys):
    code, out = run(capsys, "ask", "What is the maximum dose of Caloradine?", "--json")
    body = json.loads(out)
    assert code == 1 and body["decision"] == "refuse"


def test_demo_shows_pass_fail_and_refusal(capsys):
    code, out = run(capsys, "demo")
    assert code == 0
    assert "PASS  verified" in out and "FAIL  dose_unsupported" in out and "REFUSED" in out
    assert "Not a medical device" in out


def test_sources_folder(capsys, tmp_path):
    (tmp_path / "Zentrimab.md").write_text(
        "Zentrimab is a made-up tablet for the fictional Marlow rash.\n\n"
        "The adult dose is 40 mg once daily with water for 7 days.\n", encoding="utf-8")
    code, out = run(capsys, "verify", "--question", "What is the adult dose of Zentrimab?",
                    "--answer", "The adult dose of Zentrimab is 80 mg once daily.", "--sources", str(tmp_path))
    assert code == 1
    assert "Zentrimab-001" in out


def test_sources_folder_without_sources_is_an_error(tmp_path):
    with pytest.raises(SystemExit) as exc:
        console.main(["verify", "-q", Q, "-a", GOOD, "--sources", str(tmp_path)])
    assert "no .txt, .md or .json sources" in str(exc.value)


def test_shipped_demo_vectors_match_the_corpus():
    import numpy as np

    records = retrieval.load_demo_corpus()
    with np.load(config.DATA_DIR / "demo_vectors.npz") as z:
        assert str(z["fingerprint"]) == console._fingerprint(records)
        assert z["vectors"].shape[0] == len(records)


def test_admin_passes_through_to_the_admin_cli(monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "main", lambda argv: seen.setdefault("argv", argv) and 0)
    assert console.main(["admin", "list-users"]) == 0
    assert seen["argv"] == ["list-users"]


def test_serve_migrates_then_starts_uvicorn(monkeypatch):
    import uvicorn

    from app import db

    calls = []
    monkeypatch.setattr(db, "migrate", lambda: calls.append("migrate"))
    monkeypatch.setattr(uvicorn, "run", lambda target, **kw: calls.append((target, kw["port"])))
    assert console.main(["serve", "--port", "8123"]) == 0
    assert calls == ["migrate", ("app.main:app", 8123)]


def test_checkout_keeps_state_in_the_repository():
    assert config.HOME_DIR == config.ROOT_DIR or "GROUNDCHECK_HOME" in __import__("os").environ
    assert (config.ROOT_DIR / "web" / "index.html").exists()
