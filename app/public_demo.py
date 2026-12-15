"""Public try-it mode (PUBLIC_DEMO=1).

Serves one page and two read-only endpoints over the synthetic corpus. Every
other path answers 404. Nothing is written to the audit trail, the review
queue or the database, and no question or answer is logged: the only state is
a per-client counter held in memory.
"""

from __future__ import annotations

import ipaddress
import re
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from . import config, pipeline, retrieval, verify
from .schemas import Settings

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
PAGES = {"/": "try.html", "/try": "try.html", "/try.css": "try.css", "/try.js": "try.js"}
SHARED = {"/styles.css", "/theme.js"}
SHARED_PREFIXES = ("/fonts/", "/assets/")
OPEN_PATHS = {"/api/demo/ask", "/api/demo/check", "/api/demo/examples", "/healthz/live", "/healthz/ready"}
MAX_QUESTION = 400
MAX_ANSWER = 1500
MAX_BUSY = 2
BUSY_WAIT_SECONDS = 8

EXAMPLES = {
    "ask": [
        {"label": "Cited answer", "question": "What is Mendel solution used for?"},
        {"label": "Drug interaction", "question": "Can Caloradine be taken together with Orrin-blockers?"},
        {"label": "Medicine not in the sources", "question": "What is the dose of Quoraxine for orrin deficiency?"},
        {"label": "No stated maximum", "question": "What is the maximum dose of Caloradine?"},
        {"label": "Children not covered", "question": "What is the dose of Caloradine for a 6 year old child?"},
        {"label": "Out of scope", "question": "How should I treat a broken arm at home?"},
    ],
    "check": [
        {"label": "Correct and cited", "question": "Can Caloradine be taken together with Orrin-blockers?",
         "answer": "Caloradine should not be combined with Orrin-blockers. [CALO-001]"},
        {"label": "Wrong dose", "question": "What is the starting dose of Caloradine?",
         "answer": "Caloradine is started at 150 mg once daily for 14 days. [CALO-001]"},
        {"label": "Dropped a warning", "question": "Can Caloradine be taken together with Orrin-blockers?",
         "answer": "Yes, Caloradine can be safely combined with Orrin-blockers."},
        {"label": "Invented side effect", "question": "What are the side effects of Caloradine?",
         "answer": "Common side effects include mild drowsiness and dry mouth, and also liver failure."},
        {"label": "Answers a different question", "question": "How should I treat a broken arm at home?",
         "answer": "Mendel solution is a fictional preparation used for persistent orrin deficiency."},
        {"label": "Wording a person should check", "question": "What is the starting dose of Caloradine?",
         "answer": "Caloradine is given as 15 mg once daily, taken in the morning with food."},
    ],
}


class Allowance:
    """Sliding windows of request times per client, in memory. Old entries are
    dropped as they age out, and the table is capped so it cannot grow without
    bound."""

    MAX_CLIENTS = 5000

    def __init__(self) -> None:
        self._seen: dict[str, deque] = {}
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self._seen.clear()

    def take(self, client: str, now: float | None = None) -> int:
        """0 when the request is allowed (and counted), else seconds to wait."""
        now = time.monotonic() if now is None else now
        with self._lock:
            times = self._seen.setdefault(client, deque())
            while times and now - times[0] > 3600:
                times.popleft()
            recent = [t for t in times if now - t <= 60]
            if len(recent) >= config.DEMO_RATE_PER_MINUTE:
                return int(60 - (now - recent[0])) + 1
            if len(times) >= config.DEMO_RATE_PER_HOUR:
                return int(3600 - (now - times[0])) + 1
            times.append(now)
            if len(self._seen) > self.MAX_CLIENTS:
                for key in [k for k, v in self._seen.items() if not v or now - v[-1] > 3600]:
                    del self._seen[key]
                while len(self._seen) > self.MAX_CLIENTS:
                    self._seen.pop(next(iter(self._seen)))
            return 0


allowance = Allowance()
_busy = threading.BoundedSemaphore(MAX_BUSY)


def _private(text: str) -> bool:
    try:
        addr = ipaddress.ip_address(text.strip())
    except ValueError:
        return True
    return addr.is_private or addr.is_loopback or addr.is_link_local


def client_ip(request: Request) -> str:
    """The caller's address. Behind a proxy on a private address the socket
    shows the proxy, so take the right-most forwarded address that is public:
    entries the caller prepends to the header sit to its left."""
    peer = request.client.host if request.client else ""
    if peer and not _private(peer):
        return peer
    forwarded = request.headers.get("x-forwarded-for", "")
    for entry in reversed([p for p in forwarded.split(",") if p.strip()]):
        if not _private(entry):
            return entry.strip()
    return peer or "unknown"


router = APIRouter(prefix="/api/demo")


class AskBody(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION)


class CheckBody(BaseModel):
    question: str = Field(min_length=3, max_length=MAX_QUESTION)
    answer: str = Field(min_length=3, max_length=MAX_ANSWER)


_RELEASE_NOTE = re.compile(r"\s*It was not sent for review \([^)]*\)\.\s*$")


def _sources(items, snippets: dict[str, str] | None = None) -> list[dict]:
    return [{"id": s.id, "title": s.title, "topic": getattr(s, "topic", ""),
             "snippet": getattr(s, "snippet", None) or (snippets or {}).get(s.id, "")} for s in items]


def _slot(fn):
    if not _busy.acquire(timeout=BUSY_WAIT_SECONDS):
        raise HTTPException(status_code=503, detail="The demo is busy. Try again in a few seconds.")
    try:
        return fn()
    finally:
        _busy.release()


def _ask(question: str) -> dict:
    r = pipeline.run(question, Settings(force_extractive=True), client_id="demo", check_only=True)
    refused = r.decision == "refuse"
    return {
        "mode": "ask",
        "decision": "refuse" if refused else "answer",
        "reason_code": r.reason_code,
        "reason": (r.explanation.summary or r.refused_reason or "") if refused else "",
        "suggestions": r.explanation.suggestions if refused else [],
        "answer": "" if refused else _RELEASE_NOTE.sub("", r.answer_text),
        "claims": [{"text": c.text, "sources": c.source_ids, "grounded": c.grounded} for c in r.claims],
        "sources": _sources(r.sources[:3] if refused else r.sources),
        "ms": r.total_ms,
    }


def _check(question: str, answer: str) -> dict:
    r, _ = verify.verify(question, answer)
    snippets = {s.id: (retrieval.record_for(s.id) or {}).get("text", "") for s in r.sources}
    return {
        "mode": "check",
        "decision": r.decision,
        "reason_code": r.reason_code,
        "reason": r.explanation.summary,
        "claims": [{"text": c.text, "grounded": c.grounded, "source": c.source_id, "issues": c.issues}
                   for c in r.claims],
        "unsupported": r.unsupported_claims,
        "dose_issues": [{"claim": d.claim, "value": d.value, "message": d.message} for d in r.dose_issues],
        "sources": _sources(r.sources, snippets),
        "ms": r.latency_ms,
    }


@router.get("/examples")
def examples() -> dict:
    return EXAMPLES


@router.post("/ask")
async def ask(body: AskBody) -> dict:
    return await run_in_threadpool(_slot, lambda: _ask(body.question.strip()))


@router.post("/check")
async def check(body: CheckBody) -> dict:
    return await run_in_threadpool(_slot, lambda: _check(body.question.strip(), body.answer.strip()))


def install(app: FastAPI) -> None:
    """Answer 404 to everything but the page, its assets and the demo
    endpoints, and count POSTs to the demo endpoints against the sender."""
    app.include_router(router)

    @app.middleware("http")
    async def demo_gate(request: Request, call_next):
        path, method = request.url.path, request.method
        if method not in ("GET", "HEAD", "POST") or (method == "POST" and not path.startswith("/api/demo/")):
            return JSONResponse({"detail": "Not found."}, status_code=404)
        if path in PAGES and method != "POST":
            return FileResponse(WEB_DIR / PAGES[path])
        if path in OPEN_PATHS or path in SHARED or path.startswith(SHARED_PREFIXES):
            if method == "POST":
                wait = allowance.take(client_ip(request))
                if wait:
                    return JSONResponse(
                        {"detail": f"Too many tries from this address. Try again in {wait} seconds."},
                        status_code=429, headers={"Retry-After": str(wait)})
            return await call_next(request)
        return JSONResponse({"detail": "Not found."}, status_code=404)
