"""Embeddings and hybrid retrieval.

The embedding model is loaded once and reused. Document vectors are built ahead
of time by scripts/build_index.py into the configured vector store (see
app/vectorstore.py) and loaded at app startup. Vectors are L2-normalised, so an
inner product is cosine similarity.

Retrieval is hybrid by default. Embeddings capture meaning but blur rare,
look-alike names (invented or real drug names), so a BM25 keyword index runs
alongside and each passage is ranked by a weighted blend of the two scores.
The score reported for each passage is always its cosine similarity, so the
retrieval gate keeps its meaning."""

from __future__ import annotations

import hashlib
import json
import math
import re
import contextvars
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache

import numpy as np

from . import config, regions, vectorstore
from .models import rerank


@dataclass
class IndexState:
    """A loaded index: the vector store, and a parallel list of passages (row i
    of the store is metadata[i]), with the keyword index and each passage's
    effective and expiry times. Derived lookups are cached on the state, so
    they change when the index does."""

    store: "vectorstore.VectorStore"
    metadata: list[dict]
    lexical: "LexicalIndex"
    not_before: np.ndarray
    not_after: np.ndarray
    cache: dict = field(default_factory=dict)


_active: IndexState | None = None
# Bumped whenever the index is replaced, so anything cached against the old
# one (embeddings, answers) is never reused.
_version = 0
# A release being evaluated before it goes live is searched only by the
# thread evaluating it (see app/releases.py), never by live questions.
_override = threading.local()
_view_lock = threading.Lock()


def resolve_device(name: str) -> str:
    """Turn "auto" into the fastest device this machine has."""
    if name and name != "auto":
        return name
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
    except Exception:  # noqa: BLE001 - no torch, or a broken driver: the CPU always works
        pass
    return "cpu"


@lru_cache(maxsize=4)
def _model_on(device: str):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL, device=device)


# One GPU job at a time: Metal and CUDA are not safe to drive from several
# threads at once, and batch jobs are serialised anyway.
_batch_lock = threading.Lock()


def embed_batch(texts: list[str], batch_size: int | None = None) -> np.ndarray:
    """Embed many texts at once, on the GPU when BATCH_DEVICE allows, in
    batches sized for this machine. Used for building the index, not for
    answering a question."""
    from . import resources

    if not texts:
        return np.zeros((0, embedding_dimension()), dtype="float32")
    device = resolve_device(config.BATCH_DEVICE)
    batch_size = batch_size or resources.embed_batch_size()
    with _batch_lock:
        model = _model_on(device)
        vectors = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                               show_progress_bar=False, batch_size=batch_size)
    return np.asarray(vectors, dtype="float32")


@lru_cache(maxsize=1)
def get_model():
    """Load the sentence-transformers model once. Imported lazily so that
    modules which only need the data (for example the config or schema tests)
    do not pay the import cost."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBED_MODEL, device=config.EMBED_DEVICE)


def embedding_dimension() -> int:
    model = get_model()
    method = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    return int(method())


def embed(texts: list[str]) -> np.ndarray:
    """Embed and L2-normalise a list of texts. Returns a float32 matrix."""
    model = get_model()
    vectors = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    return np.asarray(vectors, dtype="float32")


def load_demo_corpus() -> list[dict]:
    with open(config.CORPUS_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_corpus() -> list[dict]:
    """Everything the index is built from: the demo corpus (unless
    INCLUDE_DEMO_CORPUS is false) and every approved imported document."""
    from . import knowledge  # imported here to avoid a cycle

    demo = load_demo_corpus() if config.INCLUDE_DEMO_CORPUS else []
    return demo + knowledge.approved_records()


def build_index() -> None:
    """Embed the corpus into the configured vector store and write the
    metadata that maps store rows to passages. Embeddings are cached, so a
    rebuild only embeds new text."""
    from . import knowledge

    knowledge.rebuild_index()


def write_index(records: list[dict], vectors: np.ndarray) -> None:
    """Replace the stored index with these records and their vectors."""
    metadata = []
    for r in records:
        entry = {
            "id": r["id"],
            "title": r["title"],
            "topic": r["topic"],
            "section": r.get("section", ""),
            "kind": classify_kind(r),
            "text": r["text"],
        }
        for extra in ("source_id", "source_version", "document_key", "document_title", "effective_from", "expires_on",
                      "site_id"):
            if r.get(extra) is not None:
                entry[extra] = r[extra]
        for label in ("authority", "region"):
            if r.get(label):
                entry[label] = r[label]
        metadata.append(entry)

    store = vectorstore.create()
    store.build(vectors, [{"doc_id": m["id"], "title": m["title"]} for m in metadata])
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    tmp = config.INDEX_DIR / "metadata.tmp.json"
    tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    tmp.replace(config.INDEX_DIR / "metadata.json")


# Sections that identify a drug-label record versus a disease record. Used to
# tag each document with a coarse "kind" for the source cards and corpus map.
_DRUG_SECTIONS = {
    "Indications and Usage", "Dosage and Administration", "Contraindications",
    "Drug Interactions", "Adverse Reactions", "Use in Specific Populations",
}


def classify_kind(record: dict) -> str:
    """Coarse category for the source cards and corpus map. An explicit kind on
    the record wins (markers and procedures set their own); otherwise infer."""
    if record.get("kind"):
        return record["kind"]
    if record.get("topic") in ("safety", "interactions"):
        return "reference"
    if record.get("section") in _DRUG_SECTIONS:
        return "drug"
    return "condition"


def load_index() -> None:
    """Open the vector store and load the metadata and keyword index."""
    global _active
    meta_path = config.INDEX_DIR / "metadata.json"
    store = vectorstore.create()
    try:
        store.load()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Index not found ({exc}). Run scripts/build_index.py before starting the app."
        ) from exc
    if not meta_path.exists():
        raise FileNotFoundError("Index metadata not found. Run scripts/build_index.py before starting the app.")
    with open(meta_path, "r", encoding="utf-8") as fh:
        metadata = json.load(fh)
    if store.count() != len(metadata):
        raise FileNotFoundError(
            f"The {store.name} store has {store.count()} vectors but the metadata lists "
            f"{len(metadata)} passages. Run scripts/build_index.py again."
        )
    global _version
    _active = make_state(store, metadata)
    _version += 1
    clear_caches()   # sentences and questions were embedded against the old index


def make_state(store: "vectorstore.VectorStore", metadata: list[dict]) -> IndexState:
    return IndexState(
        store=store, metadata=metadata,
        lexical=LexicalIndex([f"{r['title']} {r['text']}" for r in metadata]),
        # Effective and expiry dates as timestamps (NaN when unset), so search
        # can skip documents that aren't in force without a rebuild.
        not_before=np.array([_timestamp(r.get("effective_from")) for r in metadata], dtype="float64"),
        not_after=np.array([_timestamp(r.get("expires_on")) for r in metadata], dtype="float64"),
    )


def state_from(metadata: list[dict], vectors: np.ndarray) -> IndexState:
    """An index held in memory, for evaluating a release before it goes live."""
    store = vectorstore.LocalStore()
    store._matrix = np.ascontiguousarray(vectors, dtype="float32")
    return make_state(store, metadata)


@contextmanager
def using(state: IndexState):
    """Search `state` instead of the live index, in this thread only."""
    previous = getattr(_override, "state", None)
    _override.state = state
    try:
        yield
    finally:
        _override.state = previous


def _state() -> IndexState:
    candidate = getattr(_override, "state", None)
    if candidate is not None:
        return candidate
    if _active is None:
        load_index()
    assert _active is not None
    return _active


_scope: contextvars.ContextVar = contextvars.ContextVar("retrieval_site_scope", default=None)


@contextmanager
def site_scope(site_id: int | None):
    """Search as someone at this site (None: the group, which sees only content shared by every site),
    in this thread of work only."""
    token = _scope.set(site_id)
    try:
        yield
    finally:
        _scope.reset(token)


def _has_site_content(state: IndexState) -> bool:
    found = state.cache.get("has_site_content")
    if found is None:
        found = state.cache["has_site_content"] = any(r.get("site_id") is not None for r in state.metadata)
    return found


def index_version() -> "int | str":
    """Changes when the index changes, or when the caller's site would see different passages.
    Part of every cache key."""
    state = getattr(_override, "state", None) or _active
    return f"{_version}:{_scope.get()}" if state is not None and _has_site_content(state) else _version


def _view() -> IndexState:
    """The index as the current caller may see it: passages shared by every site, and their own site's.
    Without any site-specific passage this is the index itself."""
    base = _state()
    if not _has_site_content(base):
        return base
    scope = _scope.get()
    with _view_lock:
        views = base.cache.setdefault("site_views", {})
        view = views.get(scope)
        if view is None:
            rows = [i for i, r in enumerate(base.metadata) if r.get("site_id") in (None, scope)]
            if len(rows) == len(base.metadata):
                view = base
            else:
                store = vectorstore.LocalStore()
                store._matrix = np.ascontiguousarray(
                    base.store.vectors(rows) if rows else np.zeros((0, base.store.vectors([0]).shape[1])), dtype="float32")
                view = make_state(store, [base.metadata[i] for i in rows])
            views[scope] = view
        return view


def is_loaded() -> bool:
    return _active is not None


def _ensure_loaded() -> None:
    _state()


def ensure_loaded() -> None:
    """Load the index if it isn't loaded yet, so callers see a stable version."""
    _state()


_TOKEN = re.compile(r"[a-z][a-z0-9'-]*")


def is_known_term(word: str) -> bool:
    """Whether a word appears in the indexed documents."""
    candidate = _view() if (getattr(_override, "state", None) or _active) is not None else None
    return candidate is not None and word.lower() in candidate.lexical.postings


def document_frequency(word: str) -> int:
    """How many passages in the index contain this word."""
    state = _view() if (getattr(_override, "state", None) or _active) is not None else None
    return len(state.lexical.postings.get(word.lower(), ())) if state is not None else 0


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class LexicalIndex:
    """A small BM25 index over the corpus, kept in memory.

    BM25 weights a term by how rare it is across the corpus, so a question that
    names "Remdodaprex" strongly prefers the passages that contain that exact
    name, even when an embedding model sees several similar names as close."""

    def __init__(self, documents: list[str], k1: float = 1.2, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.n = len(documents)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths = np.zeros(self.n, dtype="float32")
        for i, doc in enumerate(documents):
            counts = Counter(tokenize(doc))
            self.lengths[i] = sum(counts.values())
            for term, tf in counts.items():
                self.postings[term].append((i, tf))
        self.avg_length = float(self.lengths.mean()) if self.n else 1.0

    def idf(self, term: str) -> float:
        df = len(self.postings.get(term, ()))
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5)) if df else 0.0

    def scores(self, query: str) -> np.ndarray:
        if self.n == 0:
            return np.zeros(0, dtype="float32")
        """BM25 with squared IDF. Plain BM25 lets two common words ("side
        effects") outweigh one rare name ("Remdodaprex"), so every drug's
        side-effect page scores alike. Squaring IDF makes distinctive terms,
        which are usually the names a question is about, dominate."""
        scores = np.zeros(self.n, dtype="float32")
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf(term) ** 2
            for doc, tf in postings:
                norm = self.k1 * (1 - self.b + self.b * self.lengths[doc] / self.avg_length)
                scores[doc] += idf * tf * (self.k1 + 1) / (tf + norm)
        return scores


def _timestamp(iso: str | None) -> float:
    if not iso:
        return float("nan")
    return datetime.fromisoformat(iso).timestamp()


def _in_force(state: IndexState, rows: np.ndarray) -> np.ndarray:
    """Which rows' documents are within their effective and expiry dates now."""
    now = time.time()
    before, after = state.not_before[rows], state.not_after[rows]
    return (np.isnan(before) | (before <= now)) & (np.isnan(after) | (after > now))


def _cosine(value: float) -> float:
    # Cosine on normalised vectors is in [-1, 1]; clamp to [0, 1] for a clean
    # similarity score in the UI and the retrieval gate.
    return float(max(0.0, min(1.0, value)))


def search(query: str, k: int | None = None,
           hybrid: bool | None = None) -> list[tuple[dict, float]]:
    """Search, then let the optional reranker reorder the candidates (default off). Scores stay cosines and the
    result carries the original gate score, see app/models/rerank.py."""
    results = _search_expanded(query, k, hybrid)
    return rerank.apply(query, results, lambda n: _search_expanded(query, n, hybrid), k or config.TOP_K)


def _search_expanded(query: str, k: int | None = None,
                     hybrid: bool | None = None) -> list[tuple[dict, float]]:
    """Search, and when the active region profile lists other names for a
    medicine in the question, search again with those names added and keep the
    best score per record. A question without such a name searches once, as before."""
    results = _search(query, k, hybrid)
    expanded = regions.current().expand_query(query)
    if expanded == query:
        return results
    best: dict[str, tuple[dict, float]] = {}
    for record, score in results + _search(expanded, k, hybrid):
        if record["id"] not in best or score > best[record["id"]][1]:
            best[record["id"]] = (record, score)
    return sorted(best.values(), key=lambda pair: -pair[1])[:k or config.TOP_K]


def _search(query: str, k: int | None = None,
            hybrid: bool | None = None) -> list[tuple[dict, float]]:
    """Return up to k (record, cosine_score) pairs.

    Embedding-only search is ordered by cosine score. Hybrid search ranks by a
    blend of cosine score and keyword score, so the first result is not always
    the highest-scoring one; callers that need the best score should take the
    maximum."""
    state = _view()
    k = k or config.TOP_K
    hybrid = config.HYBRID_RETRIEVAL if hybrid is None else hybrid
    query_vec = embed_query(query)

    if not hybrid:
        hits = state.store.search(query_vec, k * 3)
        rows = np.array([row for row, _ in hits], dtype=int)
        keep = _in_force(state, rows) if len(rows) else np.zeros(0, dtype=bool)
        return [(state.metadata[row], _cosine(score)) for (row, score), ok in zip(hits, keep) if ok][:k]

    # Candidates: the nearest passages by meaning and the best by keywords.
    # Every store can answer this, and at corpus scale it matches a full scan.
    depth = max(_HYBRID_DEPTH, k * 25)
    nearest = dict(state.store.search(query_vec, depth))
    keyword = state.lexical.scores(query)
    # Same reason as the vector store: take the best `depth` without ordering
    # every score in the corpus.
    if depth >= len(keyword):
        order = np.argsort(-keyword)
    else:
        part = np.argpartition(-keyword, depth - 1)[:depth]
        order = part[np.argsort(-keyword[part])]
    by_keyword = [int(i) for i in order if keyword[i] > 0]
    missing = [row for row in by_keyword if row not in nearest]
    if missing:
        for row, vec in zip(missing, state.store.vectors(missing)):
            nearest[row] = float(np.dot(vec, query_vec))

    rows = np.fromiter(nearest.keys(), dtype=int)
    cosines = np.fromiter(nearest.values(), dtype="float32")
    keep = _in_force(state, rows)
    rows, cosines = rows[keep], cosines[keep]
    if len(rows) == 0:
        return []
    peak = float(keyword.max())
    keyword_norm = keyword[rows] / peak if peak > 0 else keyword[rows]
    alpha = config.HYBRID_ALPHA
    blended = alpha * np.clip(cosines, 0.0, 1.0) + (1.0 - alpha) * keyword_norm

    # Ties break on cosine score, then corpus order, so results are stable.
    order = np.lexsort((rows, -cosines, -blended))[:k]
    return [(state.metadata[int(rows[i])], _cosine(cosines[i])) for i in order]


# How many candidates hybrid search takes from each of embedding and keyword
# search before blending.
_HYBRID_DEPTH = 100


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    return parts or [text.strip()]


# A passage's sentences are the same for every question, so their embeddings
# are worth keeping; a question is often asked again, so its embedding is too.
# Both are pure functions of the text and the model, and both are dropped when
# the index changes.
_SENTENCE_VECTORS: "OrderedDict[str, tuple[list[str], np.ndarray]]" = OrderedDict()
_QUERY_VECTORS: "OrderedDict[str, np.ndarray]" = OrderedDict()
_CACHE_LOCK = threading.Lock()
def _sentence_cache_size() -> int:
    from . import resources

    return resources.sentence_cache_size()


QUERY_CACHE_SIZE = 4096


def _cached(cache: "OrderedDict", key: str, size: int, make):
    with _CACHE_LOCK:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    value = make()
    with _CACHE_LOCK:
        cache[key] = value
        while len(cache) > size:
            cache.popitem(last=False)
    return value


def embed_query(query: str) -> np.ndarray:
    """The question's vector, remembered so the same question isn't embedded
    twice."""
    return _cached(_QUERY_VECTORS, query.strip(), QUERY_CACHE_SIZE, lambda: embed([query])[0])


def clear_caches() -> None:
    with _CACHE_LOCK:
        _SENTENCE_VECTORS.clear()
        _QUERY_VECTORS.clear()


def cache_stats() -> dict:
    with _CACHE_LOCK:
        return {"questions": len(_QUERY_VECTORS), "passages": len(_SENTENCE_VECTORS)}


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence in text, matching split_sentences."""
    spans = []
    pos = 0
    for part in _SENTENCE_SPLIT.split(text):
        start = text.find(part, pos)
        if start < 0 or not part.strip():
            continue
        spans.append((start, start + len(part.rstrip())))
        pos = start + len(part)
    return spans or [(0, len(text.rstrip()))]


def passage_vectors(passages: list[str]) -> list[tuple[list[tuple[int, int]], np.ndarray]]:
    """Each passage's sentence spans and their vectors. A passage's sentences are
    the same for every question, so the vectors are embedded once and kept, and
    what is missing is embedded in a single call: a sentence-transformer
    batches far better than it repeats, and answering took two thirds of a
    second when every passage was embedded on its own."""
    split = [sentence_spans(text) for text in passages]
    keys = [hashlib.sha256(text.encode("utf-8")).hexdigest() for text in passages]
    known: dict[str, np.ndarray] = {}
    missing: list[int] = []
    with _CACHE_LOCK:
        for i, key in enumerate(keys):
            if key in _SENTENCE_VECTORS:
                _SENTENCE_VECTORS.move_to_end(key)
                known[key] = _SENTENCE_VECTORS[key]
            else:
                missing.append(i)
    if missing:
        flat = [passages[i][a:b] for i in missing for a, b in split[i]]
        vectors = embed(flat)
        start = 0
        with _CACHE_LOCK:
            for i in missing:
                block = vectors[start:start + len(split[i])]
                start += len(split[i])
                known[keys[i]] = block
                _SENTENCE_VECTORS[keys[i]] = block
            while len(_SENTENCE_VECTORS) > _sentence_cache_size():
                _SENTENCE_VECTORS.popitem(last=False)
    return [(spans, known[key]) for spans, key in zip(split, keys)]


def best_sentences(query: str, passages: list[str]) -> list[str]:
    """The sentence of each passage most similar to the query."""
    if not passages:
        return []
    query_vec = embed_query(query)
    out = []
    for text, (spans, vectors) in zip(passages, passage_vectors(passages)):
        a, b = spans[int(np.argmax(vectors @ query_vec))]
        out.append(text[a:b])
    return out


def topic_records(topics: set[str]) -> list[dict]:
    """Every passage of these topics, in corpus order."""
    wanted = {t.lower() for t in topics}
    return [r for r in _view().metadata if r.get("topic", "").lower() in wanted]


def passage_scores(query: str, ids: list[str]) -> dict[str, float]:
    """Cosine of the question against each passage, from the stored vectors."""
    state = _view()
    rows = state.cache.get("row_of")
    if rows is None:
        rows = {record["id"]: i for i, record in enumerate(state.metadata)}
        state.cache["row_of"] = rows
    found = [(sid, rows[sid]) for sid in ids if sid in rows]
    if not found:
        return {}
    vectors = state.store.vectors([row for _, row in found])
    query_vec = embed_query(query)
    return {sid: _cosine(float(np.dot(vec, query_vec))) for (sid, _), vec in zip(found, vectors)}


def locate_sentence(claim_text: str, source_id: str) -> tuple[int, int, str] | None:
    """Where in a cited passage a claim comes from: the sentence it repeats
    exactly, else the sentence most similar to it."""
    text = corpus_text_for(source_id)
    if not text:
        return None
    spans, vectors = passage_vectors([text])[0]
    flat = " ".join(claim_text.split())
    for a, b in spans:
        if " ".join(text[a:b].split()) == flat:
            return a, b, text[a:b]
    a, b = spans[int(np.argmax(vectors @ embed_query(claim_text)))]
    return a, b, text[a:b]


def best_sentence(query: str, passage_text: str) -> str:
    """Pick the sentence of a passage most similar to the query. Used by the
    extractive fallback so claims stay short and on-topic."""
    sentences = split_sentences(passage_text)
    if len(sentences) == 1:
        return sentences[0]
    vectors = embed([query] + sentences)
    query_vec = vectors[0]
    sentence_vecs = vectors[1:]
    sims = sentence_vecs @ query_vec
    return sentences[int(np.argmax(sims))]


def _topic_names() -> dict[str, str]:
    """Each corpus topic keyed by its distinctive first word, for example
    "caloradine" or "veltris". Reference topics are generic and skipped."""
    state = _view()
    if "topic_names" in state.cache:
        return state.cache["topic_names"]
    names: dict[str, str] = {}
    state.cache["topic_names"] = names
    for record in state.metadata:
        if record.get("kind") == "reference":
            continue
        topic = record.get("topic", "").lower()
        words = tokenize(topic)
        if words and len(words[0]) >= 4:
            names.setdefault(words[0], topic)
    return names


def subject_names() -> frozenset[str]:
    """Every word a document's title or topic gives the subject, plus the words of a label's own statement of
    what the product contains ("Zestril contains lisinopril"). A word found only in the running text of other
    passages, such as an interacting medicine, is not a subject the corpus has."""
    state = _view()
    cached = state.cache.get("subject_names")
    if cached is not None:
        return cached
    words: set[str] = set()
    for record in state.metadata:
        if record.get("kind") == "reference":
            continue
        # The topic is the document's title; a passage's own title adds its section ("...: Overdosage").
        words.update(tokenize(f"{record.get('title', '').split(':')[0]} {record.get('topic', '')}"))
        if record.get("section") == "Product Information":
            words.update(tokenize(record.get("text", "").split(".", 1)[0]))
    state.cache["subject_names"] = names = frozenset(words)
    return names


def topics_mentioned(query: str) -> dict[str, str]:
    """Corpus topics a question names, as {name word: topic}."""
    names = _topic_names()
    return {w: names[w] for w in set(tokenize(query)) if w in names}


def record_for(source_id: str) -> dict | None:
    state = _view()
    by_id = state.cache.get("by_id")
    if by_id is None:
        by_id = {record["id"]: record for record in state.metadata}
        state.cache["by_id"] = by_id
    return by_id.get(source_id)


def corpus_text_for(source_id: str) -> str | None:
    # Called once per claim per cited source while checking grounding, and
    # again in the judge loop. Walking the whole corpus each time made
    # answering slower the more documents a site had approved.
    state = _view()
    by_id = state.cache.get("by_id")
    if by_id is None:
        by_id = {record["id"]: record for record in state.metadata}
        state.cache["by_id"] = by_id
    record = by_id.get(source_id)
    return record["text"] if record else None


def passage_count(site_id: int | None = None) -> int:
    """How many passages a person at this site may be answered from; for the group (None), every passage."""
    if site_id is None:
        return len(_state().metadata)
    with site_scope(site_id):
        return len(_view().metadata)


def all_metadata() -> list[dict]:
    return list(_view().metadata)


def corpus_size() -> int:
    """How many passages are indexed. The health probe wants the number, not a
    copy of every passage in the corpus, and it is polled continuously."""
    return len(_view().metadata)


# --------------------------------------------------------------------------
# Corpus map: a 2D PCA projection of every document embedding, plus aggregate
# statistics. Computed once and cached so the endpoint is instant.
# --------------------------------------------------------------------------

def corpus_projection(dims: int = 3) -> list[dict]:
    """Project all document vectors to 2D or 3D with PCA for the corpus map. The
    flat index stores the original (normalised) vectors, so we reconstruct them
    rather than re-embedding. Each axis is scaled independently into [-1, 1].
    Returns x, y, and (for 3D) z, so the frontend can render either."""
    state = _view()
    if not state.metadata:
        return []
    if ("projection", dims) in state.cache:
        return state.cache[("projection", dims)]
    vectors = state.store.vectors()  # (n, dim), already L2-normalised

    centred = vectors - vectors.mean(axis=0, keepdims=True)
    # Top principal directions via SVD on the centred matrix.
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    k = max(2, min(3, dims))
    coords = centred @ vt[:k].T  # (n, k)

    mins = coords.min(axis=0)
    maxs = coords.max(axis=0)
    span = np.where((maxs - mins) == 0, 1.0, maxs - mins)
    scaled = 2.0 * (coords - mins) / span - 1.0

    points = []
    for record, row in zip(state.metadata, scaled):
        p = {
            "id": record["id"],
            "kind": record.get("kind", "condition"),
            "title": record.get("title", ""),
            "section": record.get("section", ""),
            "x": round(float(row[0]), 4),
            "y": round(float(row[1]), 4),
        }
        if k >= 3:
            p["z"] = round(float(row[2]), 4)
        points.append(p)
    state.cache[("projection", dims)] = points
    return points


def embedding_summary() -> dict:
    """The embedding model, vector store and search settings, for the
    Embeddings page."""
    state = _view()
    vectors = state.store.vectors([0]) if state.metadata else np.zeros((0, 0))
    documents = sum(1 for r in state.metadata if r.get("source_id"))
    return {
        "model": config.EMBED_MODEL,
        "dimensions": int(vectors.shape[1]) if vectors.size else embedding_dimension(),
        "passages": len(state.metadata),
        "from_your_documents": documents,
        "from_demo_corpus": len(state.metadata) - documents,
        "include_demo_corpus": config.INCLUDE_DEMO_CORPUS,
        "vector_store": getattr(state.store, "name", config.VECTOR_STORE),
        "similarity": "cosine",
        "hybrid": {"enabled": config.HYBRID_RETRIEVAL, "embedding_weight": config.HYBRID_ALPHA,
                   "keyword_weight": round(1 - config.HYBRID_ALPHA, 3) if config.HYBRID_RETRIEVAL else 0},
        "top_k": config.TOP_K,
        "min_score": config.RETRIEVAL_MIN_SCORE,
        "vocabulary": len(state.lexical.postings),
    }


def corpus_stats() -> dict:
    """Aggregate counts for the corpus map header tiles."""
    metadata = _view().metadata
    by_kind: dict[str, int] = {}
    by_section: dict[str, int] = {}
    topics: set[str] = set()
    for r in metadata:
        by_kind[r.get("kind", "condition")] = by_kind.get(r.get("kind", "condition"), 0) + 1
        section = r.get("section") or "Unlabelled"
        by_section[section] = by_section.get(section, 0) + 1
        topics.add(r.get("topic", ""))
    # A topic, with its kind and document count, for the clickable topics list.
    topic_kind: dict[str, str] = {}
    topic_count: dict[str, int] = {}
    for r in metadata:
        t = r.get("topic", "")
        topic_kind[t] = r.get("kind", "condition")
        topic_count[t] = topic_count.get(t, 0) + 1
    topic_list = [
        {"topic": t, "kind": topic_kind[t], "count": topic_count[t]}
        for t in sorted(topics)
    ]
    return {
        "total": len(metadata),
        "topics": len(topics),
        "by_kind": by_kind,
        "by_section": dict(sorted(by_section.items(), key=lambda kv: -kv[1])),
        "topic_list": topic_list,
    }
