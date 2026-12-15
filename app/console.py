"""The `groundcheck` command.

    groundcheck demo
    groundcheck verify --question "..." --answer "..." [--sources DIR] [--json]
    groundcheck ask "question" [--sources DIR] [--json]
    groundcheck serve [--port 8000]
    groundcheck admin <command>      (the administration commands in app/cli.py)

verify and ask run locally against the bundled synthetic demo corpus, or against
the .txt, .md and corpus-style .json files in --sources. They make no model call
and need no server or database. Exit status of verify: 0 pass, 1 fail, 2 review."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path

EXIT = {"pass": 0, "fail": 1, "review": 2}
SOURCE_SUFFIXES = {".txt", ".md", ".json"}
PASSAGE_CHARS = 700

DEMO_CASES = [
    ("A correct answer",
     "What is the standard adult regimen of Caloradine?",
     "The standard adult regimen is 15 mg once daily, taken in the morning with food, for an initial course of 14 days."),
    ("A wrong dose",
     "What is the standard adult regimen of Caloradine?",
     "The standard adult regimen of Caloradine is 150 mg once daily for 14 days."),
    ("A claim the source contradicts",
     "Can Caloradine be combined with Orrin-blockers?",
     "Caloradine can safely be combined with Orrin-blockers."),
]
DEMO_QUESTIONS = [
    ("A medicine that is in no source", "What is the recommended dose of Zalortin for a patient with Veltris syndrome?"),
]


def _quiet() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("FORCE_EXTRACTIVE", "true")
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    import logging
    import warnings

    warnings.filterwarnings("ignore")
    logging.getLogger("sentence_transformers").setLevel(logging.ERROR)
    logging.getLogger("httpx").setLevel(logging.ERROR)


def _records_from_dir(folder: Path) -> list[dict]:
    if not folder.is_dir():
        raise SystemExit(f"error: {folder} is not a folder.")
    records: list[dict] = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in SOURCE_SUFFIXES or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix.lower() == ".json":
            try:
                loaded = json.loads(text)
            except ValueError as exc:
                raise SystemExit(f"error: {path} is not valid JSON ({exc}).")
            if not isinstance(loaded, list):
                raise SystemExit(f"error: {path} should hold a list of records with id, title, topic, section and text.")
            for r in loaded:
                if not isinstance(r, dict) or not {"id", "title", "text"} <= set(r):
                    raise SystemExit(f"error: every record in {path} needs id, title and text.")
                records.append({"topic": r["title"].lower(), "section": "Information", **r})
            continue
        stem = re.sub(r"[^A-Za-z0-9]+", "-", path.stem).strip("-") or "source"
        title = path.stem.replace("_", " ").replace("-", " ").strip() or "source"
        chunks, current = [], ""
        for para in re.split(r"\n\s*\n", text):
            para = " ".join(para.split())
            if not para:
                continue
            if current and len(current) + len(para) > PASSAGE_CHARS:
                chunks.append(current)
                current = ""
            current = f"{current} {para}".strip()
        if current:
            chunks.append(current)
        for n, chunk in enumerate(chunks, 1):
            records.append({"id": f"{stem}-{n:03d}", "title": title, "topic": title.lower(),
                            "section": "Information", "text": chunk})
    if not records:
        raise SystemExit(f"error: no .txt, .md or .json sources found in {folder}.")
    return records


def _fingerprint(records: list[dict]) -> str:
    from . import config

    blob = json.dumps(records, sort_keys=True, ensure_ascii=False) + "|" + config.EMBED_MODEL
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _vectors_for(records: list[dict]):
    """Embeddings for the records, from the copy shipped with the package or kept in the data folder when they
    match, otherwise computed (and kept for next time)."""
    import numpy as np

    from . import config, retrieval

    key = _fingerprint(records)
    shipped = config.DATA_DIR / "demo_vectors.npz"
    cache = config.INDEX_DIR / f"cli-vectors-{key[:16]}.npy"
    try:
        if shipped.exists():
            with np.load(shipped) as z:
                if str(z["fingerprint"]) == key:
                    return np.asarray(z["vectors"], dtype="float32")
        if cache.exists():
            return np.load(cache)
    except (OSError, ValueError, KeyError):
        pass
    print(f"Embedding {len(records)} passages (one time)...", file=sys.stderr)
    vectors = retrieval.embed_batch([r["text"] for r in records])
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.save(cache, vectors)
    except OSError:
        pass
    return vectors


def _state(sources: str | None):
    from . import config, retrieval

    if sources:
        records = _records_from_dir(Path(sources).expanduser())
    else:
        records = retrieval.load_demo_corpus()
    metadata = [{"id": r["id"], "title": r["title"], "topic": r["topic"], "section": r.get("section", ""),
                 "kind": retrieval.classify_kind(r), "text": r["text"],
                 **{k: r[k] for k in ("authority", "region") if r.get(k)}} for r in records]
    return retrieval.state_from(metadata, _vectors_for(records))


def _verify_result(state, question: str, answer: str):
    from . import retrieval, verify

    with retrieval.using(state):
        response, _ = verify.verify(question, answer)
    return response


def _ask_result(state, question: str):
    from . import pipeline, retrieval

    with retrieval.using(state):
        return pipeline.run(question, check_only=True)


def _label(decision: str) -> str:
    return {"pass": "PASS", "fail": "FAIL", "review": "REVIEW"}[decision]


def _format_verify(response) -> str:
    lines = [f"{_label(response.decision)}  {response.reason_code}"]
    if response.explanation.summary:
        lines.append(response.explanation.summary)
    bad = [response.claims[i] for i in response.unsupported_claims if i < len(response.claims)]
    for claim in bad:
        lines.append(f'Failing claim: "{claim.text}"')
        for issue in claim.issues:
            lines.append(f"  - {issue}")
    for d in response.dose_issues:
        if not any(d.value in c.text for c in bad):
            lines.append(f"Dose not in the source: {d.value}")
    if response.sources:
        lines.append("Sources: " + "; ".join(f"{s.id} ({s.title})" for s in response.sources[:4]))
    return "\n".join(lines)


def _format_ask(response) -> str:
    if response.decision == "answer":
        lines = [response.answer_text.strip()]
        cited = {i for c in response.claims for i in c.source_ids}
        shown = [s for s in response.sources if s.id in cited] or response.sources[:3]
        if shown:
            lines.append("Sources: " + "; ".join(f"{s.id} ({s.title})" for s in shown))
        return "\n".join(lines)
    reason = response.explanation.summary or response.refused_reason or "No answer."
    return f"REFUSED  {response.reason_code or ''}\n{reason}".replace("REFUSED  \n", "REFUSED\n")


def cmd_verify(args) -> int:
    _quiet()
    state = _state(args.sources)
    response = _verify_result(state, args.question, args.answer)
    if args.json:
        print(response.model_dump_json(indent=2))
    else:
        print(_format_verify(response))
    return EXIT[response.decision]


def cmd_ask(args) -> int:
    _quiet()
    state = _state(args.sources)
    response = _ask_result(state, " ".join(args.question))
    if args.json:
        print(response.model_dump_json(indent=2))
    else:
        print(_format_ask(response))
    return 0 if response.decision == "answer" else 1


def cmd_demo(args) -> int:
    _quiet()
    state = _state(None)
    print("GroundCheckHealth checks an answer against approved sources. These are synthetic, made-up medicines.\n")
    for n, (title, question, answer) in enumerate(DEMO_CASES, 1):
        print(f"{n}. {title}")
        print(f"   Q: {question}")
        print(f"   A: {answer}")
        response = _verify_result(state, question, answer)
        print("   -> " + _format_verify(response).replace("\n", "\n      "))
        print()
    for title, question in DEMO_QUESTIONS:
        print(f"{len(DEMO_CASES) + 1}. {title}, asked directly")
        print(f"   Q: {question}")
        print("   -> " + _format_ask(_ask_result(state, question)).replace("\n", "\n      "))
    print("\nNot a medical device. Try your own: groundcheck verify --question \"...\" --answer \"...\"")
    return 0


def cmd_serve(args) -> int:
    from . import config

    os.environ.setdefault("FORCE_EXTRACTIVE", "true")
    config.HOME_DIR.mkdir(parents=True, exist_ok=True)
    from . import db

    print(f"Data folder: {config.HOME_DIR}", file=sys.stderr)
    db.migrate()
    import uvicorn

    print(f"Starting on http://{args.host}:{args.port} (the first start builds the search index)", file=sys.stderr)
    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="warning")
    return 0


def cmd_admin(args) -> int:
    from . import cli

    return cli.main(args.rest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="groundcheck", description="Every medical AI answer, checked against your sources.")
    sub = parser.add_subparsers(dest="command", required=True)

    v = sub.add_parser("verify", help="Check an answer against the sources (exit 0 pass, 1 fail, 2 review)")
    v.add_argument("--question", "-q", required=True)
    v.add_argument("--answer", "-a", required=True)
    v.add_argument("--sources", metavar="DIR", help="Folder of .txt, .md or .json sources (default: the bundled demo corpus)")
    v.add_argument("--json", action="store_true", help="Print the full result as JSON")
    v.set_defaults(func=cmd_verify)

    a = sub.add_parser("ask", help="Answer from the sources with citations, or refuse")
    a.add_argument("question", nargs="+")
    a.add_argument("--sources", metavar="DIR")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_ask)

    d = sub.add_parser("demo", help="Run a few canned examples")
    d.set_defaults(func=cmd_demo)

    s = sub.add_parser("serve", help="Start the web app")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--host", default="127.0.0.1")
    s.set_defaults(func=cmd_serve)

    m = sub.add_parser("admin", help="Administration commands (migrate, create-user, pack, ...)")
    m.add_argument("rest", nargs=argparse.REMAINDER)
    m.set_defaults(func=cmd_admin)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
