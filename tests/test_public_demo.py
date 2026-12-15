"""Public try-it mode: the page, the example outcomes, the closed endpoints, the per-client allowance."""

from __future__ import annotations

import importlib
import re
import sys

import pytest
from fastapi.testclient import TestClient

from app import audit, config, public_demo

ASK_OUTCOMES = {
    "Cited answer": ("answer", None),
    "Drug interaction": ("answer", None),
    "Medicine not in the sources": ("refuse", "term_not_covered"),
    "No stated maximum": ("refuse", "limit_not_stated"),
    "Children not covered": ("refuse", "population_not_covered"),
    "Out of scope": ("refuse", "no_relevant_source"),
}
CHECK_OUTCOMES = {
    "Correct and cited": ("pass", "verified"),
    "Wrong dose": ("fail", "dose_unsupported"),
    "Dropped a warning": ("fail", "claim_ungrounded"),
    "Invented side effect": ("fail", "claim_ungrounded"),
    "Answers a different question": ("review", "no_relevant_source"),
    "Wording a person should check": ("review", "claim_unverified"),
}


@pytest.fixture(scope="module")
def client():
    """The app as it is built with PUBLIC_DEMO on, beside the one other tests use."""
    saved_module = sys.modules.pop("app.main", None)
    saved_flag = config.PUBLIC_DEMO
    config.PUBLIC_DEMO = True
    try:
        main = importlib.import_module("app.main")
        yield TestClient(main.app)
    finally:
        config.PUBLIC_DEMO = saved_flag
        sys.modules.pop("app.main", None)
        if saved_module is not None:
            sys.modules["app.main"] = saved_module


@pytest.fixture(autouse=True)
def fresh_allowance(monkeypatch):
    monkeypatch.setattr(config, "DEMO_RATE_PER_MINUTE", 1000)
    monkeypatch.setattr(config, "DEMO_RATE_PER_HOUR", 10000)
    public_demo.allowance.reset()
    yield
    public_demo.allowance.reset()


def test_page_is_served_at_root_and_try(client):
    for path in ("/", "/try"):
        r = client.get(path)
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert "Synthetic demo data. Not medical advice." in r.text
        assert "https://groundcheckhealth.com" in r.text
        assert "https://github.com/sumitgundawar/GroundCheck" in r.text
        assert 'role="tab"' in r.text


def test_page_loads_nothing_from_other_sites(client):
    html = client.get("/").text
    external = set(re.findall(r'(?:src|href)="(https?://[^"]+)"', html))
    assert external <= {"https://groundcheckhealth.com", "https://github.com/sumitgundawar/GroundCheck"}
    for path in ("/try.css", "/try.js", "/styles.css", "/theme.js", "/assets/logo.svg",
                 "/fonts/atkinson-hyperlegible-next-latin.woff2"):
        assert client.get(path).status_code == 200, path


def test_examples_cover_both_tabs(client):
    data = client.get("/api/demo/examples").json()
    assert {e["label"] for e in data["ask"]} == set(ASK_OUTCOMES)
    assert {e["label"] for e in data["check"]} == set(CHECK_OUTCOMES)


def test_ask_examples_have_the_outcome_shown_on_the_chip(client):
    for ex in client.get("/api/demo/examples").json()["ask"]:
        r = client.post("/api/demo/ask", json={"question": ex["question"]})
        assert r.status_code == 200, ex
        body = r.json()
        decision, code = ASK_OUTCOMES[ex["label"]]
        assert (body["decision"], body["reason_code"]) == (decision, code), ex["label"]
        if decision == "answer":
            assert body["answer"] and body["claims"] and all(c["sources"] for c in body["claims"])
            assert "release check" not in body["answer"]
        else:
            assert body["reason"] and not body["answer"]


def test_check_examples_have_the_outcome_shown_on_the_chip(client):
    for ex in client.get("/api/demo/examples").json()["check"]:
        r = client.post("/api/demo/check", json={"question": ex["question"], "answer": ex["answer"]})
        assert r.status_code == 200, ex
        body = r.json()
        decision, code = CHECK_OUTCOMES[ex["label"]]
        assert (body["decision"], body["reason_code"]) == (decision, code), ex["label"]
        if decision == "fail":
            assert body["unsupported"] and any(not c["grounded"] for c in body["claims"])
    wrong = client.post("/api/demo/check", json={"question": "What is the starting dose of Caloradine?",
                                                 "answer": "Caloradine is started at 150 mg once daily."}).json()
    assert [d["value"] for d in wrong["dose_issues"]] == ["150 mg"]


def test_nothing_is_recorded(client):
    before = audit.store.count()
    client.post("/api/demo/ask", json={"question": "What is the maximum dose of Caloradine?"})
    client.post("/api/demo/check", json={"question": "What is Mendel solution used for?",
                                         "answer": "Mendel solution is a fictional preparation used for persistent orrin deficiency."})
    assert audit.store.count() == before


@pytest.mark.parametrize("path", [
    "/api/ask", "/api/audit", "/api/users", "/api/sources", "/api/keys", "/api/health", "/api/settings",
    "/api/imaging", "/api/training/setup", "/api/models", "/api/ehr/config", "/api/auth/me", "/api/reviews",
    "/api/incidents", "/api/governance/report", "/api/formulary", "/api/v1/usage", "/cds-services", "/metrics",
    "/docs", "/openapi.json", "/index.html", "/app.js", "/data/groundcheck.db",
])
def test_everything_else_is_404_for_reads(client, path):
    assert client.get(path).status_code == 404


@pytest.mark.parametrize("path", [
    "/api/ask", "/api/v1/ask", "/api/v1/verify", "/api/auth/login", "/api/auth/first-admin", "/api/users",
    "/api/sources", "/api/index/rebuild", "/api/imaging/upload", "/api/training/runs", "/api/ehr/notes",
    "/api/keys", "/api/incidents", "/api/local-ai/pull", "/cds-services/groundcheck",
])
def test_everything_else_is_404_for_writes(client, path):
    assert client.post(path, json={}).status_code == 404


@pytest.mark.parametrize("method", ["put", "patch", "delete"])
def test_other_methods_are_404(client, method):
    assert getattr(client, method)("/api/demo/ask").status_code == 404
    assert getattr(client, method)("/api/users/1").status_code == 404


def test_inputs_are_bounded(client):
    assert client.post("/api/demo/ask", json={"question": "x" * 401}).status_code == 422
    assert client.post("/api/demo/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/demo/check", json={"question": "What is the dose?", "answer": "y" * 1501}).status_code == 422
    assert client.post("/api/demo/check", json={"question": "What is the dose?"}).status_code == 422


def test_rate_limit_is_per_client_and_strict(client, monkeypatch):
    monkeypatch.setattr(config, "DEMO_RATE_PER_MINUTE", 3)
    body = {"question": "What is the maximum dose of Caloradine?"}
    mine = {"x-forwarded-for": "8.8.8.8"}
    assert [client.post("/api/demo/ask", json=body, headers=mine).status_code for _ in range(3)] == [200] * 3
    blocked = client.post("/api/demo/ask", json=body, headers=mine)
    assert blocked.status_code == 429
    assert int(blocked.headers["retry-after"]) >= 1
    assert client.post("/api/demo/check", json={"question": "What is the dose?", "answer": "A dose."},
                       headers=mine).status_code == 429
    assert client.post("/api/demo/ask", json=body, headers={"x-forwarded-for": "1.1.1.1"}).status_code == 200
    assert client.get("/", headers=mine).status_code == 200


def test_a_caller_cannot_pick_a_fresh_bucket_by_prepending_addresses(client, monkeypatch):
    monkeypatch.setattr(config, "DEMO_RATE_PER_MINUTE", 2)
    body = {"question": "What is the maximum dose of Caloradine?"}
    codes = [client.post("/api/demo/ask", json=body,
                         headers={"x-forwarded-for": f"20.0.113.{i}, 9.9.9.9"}).status_code for i in range(4)]
    assert codes == [200, 200, 429, 429]


def test_hourly_allowance():
    allowance = public_demo.Allowance()
    config_hour, config_minute = config.DEMO_RATE_PER_HOUR, config.DEMO_RATE_PER_MINUTE
    try:
        config.DEMO_RATE_PER_MINUTE, config.DEMO_RATE_PER_HOUR = 2, 3
        assert allowance.take("a", 0) == 0 and allowance.take("a", 1) == 0
        assert allowance.take("a", 2) > 0
        assert allowance.take("a", 100) == 0
        wait = allowance.take("a", 101)
        assert wait > 3000
        assert allowance.take("a", 3700) == 0
    finally:
        config.DEMO_RATE_PER_HOUR, config.DEMO_RATE_PER_MINUTE = config_hour, config_minute


def test_security_headers_still_apply(client):
    for response in (client.get("/"), client.get("/api/users")):
        assert response.headers["x-frame-options"] == "DENY"
        assert "script-src 'self'" in response.headers["content-security-policy"]


def test_https_origin_behind_an_http_proxy_is_same_site(client):
    r = client.post("http://demo.hf.space/api/demo/check",
                    json={"question": "What is the starting dose of Caloradine?",
                          "answer": "Caloradine is started at 150 mg once daily for 14 days."},
                    headers={"Origin": "https://demo.hf.space"})
    assert r.status_code == 200


def test_another_site_is_still_refused(client):
    r = client.post("http://demo.hf.space/api/demo/check",
                    json={"question": "q", "answer": "a"},
                    headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
