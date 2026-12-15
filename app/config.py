"""Central configuration. Every value is read from the environment with a safe
default so the app runs end to end even with nothing set. The decision logic is
deterministic and never depends on any of the LLM settings below."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load a local .env if present. On the deployment host the values are injected
# as platform secrets, so this is a no-op there.
load_dotenv()

# Repository root (the directory that contains the app/ package).
_PACKAGE_DIR = Path(__file__).resolve().parent
_CHECKOUT = _PACKAGE_DIR.parent
# In a repository checkout, ROOT_DIR is the checkout and holds everything. When installed from a wheel, the
# read-only files (web UI, migrations) sit in the package's _bundle folder and writable state goes to HOME_DIR.
if (_CHECKOUT / "alembic.ini").exists() and (_CHECKOUT / "web").is_dir():
    ROOT_DIR = _CHECKOUT
    _default_home = _CHECKOUT
else:
    ROOT_DIR = _PACKAGE_DIR / "_bundle"
    _default_home = Path.home() / ".groundcheck"
HOME_DIR = Path(os.environ.get("GROUNDCHECK_HOME") or _default_home).expanduser()
DATA_DIR = Path(__file__).resolve().parent / "data"


def _get(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _get_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _get_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


# --- LLM provider (see app/providers.py) -------------------------------------
# LLM_PROVIDER: openai_compatible | anthropic | azure_openai | ollama | none.
# Unset keeps the earlier behaviour: a model selected in the dashboard (Ollama)
# first, then the OpenAI-compatible endpoint if a key is set, else extractive.
# A provider named here is used on its own. "none" always answers extractively.
LLM_PROVIDER = _get("LLM_PROVIDER", "").lower().replace("-", "_")
# The Groq names still work as aliases of the generic ones.
LLM_API_KEY = (os.environ.get("LLM_API_KEY") or os.environ.get("GROQ_API_KEY") or "").strip()
GROQ_API_KEY = LLM_API_KEY
LLM_BASE_URL = _get("LLM_BASE_URL", _get("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))
GROQ_BASE_URL = LLM_BASE_URL
GEN_MODEL_EXPLICIT = os.environ.get("GEN_MODEL", "").strip()
JUDGE_MODEL_EXPLICIT = os.environ.get("JUDGE_MODEL", "").strip()
GEN_MODEL = _get("GEN_MODEL", "llama-3.3-70b-versatile")
JUDGE_MODEL = _get("JUDGE_MODEL", "llama-3.1-8b-instant")
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_BASE_URL = _get("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
AZURE_OPENAI_API_KEY = os.environ.get("AZURE_OPENAI_API_KEY", "").strip()
AZURE_OPENAI_ENDPOINT = _get("AZURE_OPENAI_ENDPOINT", "").rstrip("/")
AZURE_OPENAI_DEPLOYMENT = _get("AZURE_OPENAI_DEPLOYMENT", "")
AZURE_OPENAI_API_VERSION = _get("AZURE_OPENAI_API_VERSION", "2024-10-21")
LLM_TIMEOUT_SECONDS = _get_float("LLM_TIMEOUT_SECONDS", 8.0)
USE_LLM_JUDGE = _get("USE_LLM_JUDGE", "true").lower() in ("1", "true", "yes")

# --- Local AI (Ollama) ------------------------------------------------------
# An open-source model on this machine can draft answers instead of a cloud
# model. It is chosen in the dashboard (or with LOCAL_MODEL) and takes
# precedence over the cloud model when Ollama is running and has it installed.
OLLAMA_HOST = _get("OLLAMA_HOST", "http://localhost:11434").rstrip("/")
LOCAL_MODEL = _get("LOCAL_MODEL", "")
LOCAL_AI_TIMEOUT_SECONDS = _get_float("LOCAL_AI_TIMEOUT_SECONDS", 60.0)
# In the open demo (AUTH_REQUIRED=false) there are no admins, so management
# actions (downloading and switching local models, importing and approving
# documents) are allowed from: "local" (this machine only, the default), "all",
# or "none". With AUTH_REQUIRED=true, the admin role decides instead.
# LOCAL_AI_ADMIN is the earlier name and still works.
ADMIN_ACCESS = _get("ADMIN_ACCESS", _get("LOCAL_AI_ADMIN", "local")).lower()
LOCAL_AI_STATE_PATH = HOME_DIR / _get("LOCAL_AI_STATE_PATH", "local_ai.json")

# Proxies whose X-Forwarded-For may be believed, as IPs or CIDRs. Empty by
# default: a header is only a claim, and "this request came from the machine
# running the app" is a security decision, so it is taken from the socket the
# request arrived on unless a proxy in front is named here.
TRUSTED_PROXIES = [v.strip() for v in _get("TRUSTED_PROXIES", "").split(",") if v.strip()]

# --- Tracing (OpenTelemetry, optional) ---------------------------------------
# Set the endpoint of an OTLP collector to export one span per pipeline stage.
# Needs opentelemetry-sdk and an OTLP exporter installed; off when unset. Span
# attributes never carry question text or identifiers.
OTEL_EXPORTER_OTLP_ENDPOINT = _get("OTEL_EXPORTER_OTLP_ENDPOINT", "")
OTEL_EXPORTER_OTLP_PROTOCOL = _get("OTEL_EXPORTER_OTLP_PROTOCOL", "http/protobuf").lower()
OTEL_SERVICE_NAME = _get("OTEL_SERVICE_NAME", "groundcheck")

# --- Embeddings + retrieval ------------------------------------------------
# EMBEDDING_MODEL is the documented name; EMBED_MODEL still works. A multilingual
# model (for example paraphrase-multilingual-MiniLM-L12-v2) is needed to search
# an index across languages; the index must be rebuilt after changing it.
EMBED_MODEL = _get("EMBEDDING_MODEL", _get("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
EMBEDDING_MODEL = EMBED_MODEL
# Languages a question may be asked in, from the packs under app/data/<lang>/.
# A question in any other language is refused (unsupported_language).
SUPPORTED_LANGUAGES = _get("SUPPORTED_LANGUAGES", "en").lower()
# Where query embeddings run. The CPU by default: a question is embedded in a
# few milliseconds there, and it's safe for concurrent requests. On Apple
# silicon, the GPU (mps) aborts the process when requests embed at once.
EMBED_DEVICE = _get("EMBED_DEVICE", "cpu")
# Where batch work runs: building the index and analysing a scan, which embed
# or classify thousands of items at once and are much faster on a GPU. "auto"
# uses an NVIDIA GPU, then Apple's, then the CPU. Unlike a question's
# embedding, batch work happens one job at a time, so a GPU is safe here.
BATCH_DEVICE = _get("BATCH_DEVICE", "auto")
TOP_K = _get_int("TOP_K", 4)
# Where embeddings are stored and searched: "local" (exact search in-process,
# the default) or "qdrant" (a vector database; see app/vectorstore.py).
VECTOR_STORE = _get("VECTOR_STORE", "local").lower()
QDRANT_URL = _get("QDRANT_URL", "")            # server, e.g. http://localhost:6333
QDRANT_PATH = _get("QDRANT_PATH", "")          # embedded on disk; default index/qdrant
QDRANT_COLLECTION = _get("QDRANT_COLLECTION", "groundcheck")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "").strip()
# Combine keyword (BM25) and embedding search. Keyword matching keeps rare,
# look-alike names such as drug names from being confused with each other.
HYBRID_RETRIEVAL = _get("HYBRID_RETRIEVAL", "true").lower() in ("1", "true", "yes")
# Weight of the embedding score in hybrid ranking (0 to 1); the keyword score
# gets the rest.
HYBRID_ALPHA = min(1.0, max(0.0, _get_float("HYBRID_ALPHA", 0.5)))
RETRIEVAL_MIN_SCORE = _get_float("RETRIEVAL_MIN_SCORE", 0.30)
GROUNDING_MIN = _get_float("GROUNDING_MIN", 0.45)
# The extractive generator keeps a sentence only if its blended score reaches
# this floor and 0.8 of the best sentence's score.
EXTRACT_MIN_SCORE = _get_float("EXTRACT_MIN_SCORE", 0.30)

# --- Paths -----------------------------------------------------------------
INDEX_DIR = HOME_DIR / _get("INDEX_DIR", "index")
# Include the synthetic demo corpus in the index alongside approved documents.
# Set false for a deployment that should answer only from its own documents.
INCLUDE_DEMO_CORPUS = _get("INCLUDE_DEMO_CORPUS", "true").lower() in ("1", "true", "yes")
CORPUS_PATH = DATA_DIR / "corpus.json"
EXAMPLES_PATH = DATA_DIR / "examples.json"
EVAL_SUMMARY_PATH = ROOT_DIR / "eval" / "eval_summary.json"

# --- Input guard limits ----------------------------------------------------
MAX_QUERY_CHARS = 400
# Requests per minute, enforced per client IP (see guards_input). Protects a
# public deployment from a single client draining the LLM quota.
RATE_LIMIT_PER_MINUTE = _get_int("RATE_LIMIT_PER_MINUTE", 30)

# --- Service API (/api/v1) ----------------------------------------------------
# Requests per minute for each API key unless the key sets its own, and the
# monthly cap on billable requests (0 means no cap).
API_KEY_RPM = _get_int("API_KEY_RPM", 60)
API_KEY_MONTHLY_QUOTA = _get_int("API_KEY_MONTHLY_QUOTA", 0)
API_MAX_BODY_BYTES = _get_int("API_MAX_BODY_BYTES", 262144)
API_MAX_ANSWER_CHARS = _get_int("API_MAX_ANSWER_CHARS", 8000)
API_MAX_SOURCES = 20
API_MAX_CLAIMS = 40

# Force extractive mode even when an API key is present. Use this to expose a
# public demo without spending the LLM quota; run the live model from localhost.
FORCE_EXTRACTIVE = _get("FORCE_EXTRACTIVE", "false").lower() in ("1", "true", "yes")

# Public try-it mode: a read-only page and two demo endpoints on the synthetic
# corpus. Everything else is answered 404. Nothing is stored, and each client
# address has a small allowance, held in memory only.
PUBLIC_DEMO = _get("PUBLIC_DEMO", "false").lower() in ("1", "true", "yes")
DEMO_RATE_PER_MINUTE = _get_int("DEMO_RATE_PER_MINUTE", 10)
DEMO_RATE_PER_HOUR = _get_int("DEMO_RATE_PER_HOUR", 120)

# --- Database ----------------------------------------------------------------
# Users, sign-in sessions and audit records. SQLite by default; PostgreSQL and
# MySQL are supported through their SQLAlchemy URLs (see app/db.py).
DATABASE_URL = _get("DATABASE_URL", "sqlite:///data/groundcheck.db")
# How long a SQLite connection waits for another writer before giving up.
# Long enough to cover a migration on a busy single-node install.
SQLITE_BUSY_TIMEOUT_MS = _get_int("SQLITE_BUSY_TIMEOUT_MS", 30000)
DB_AUTO_MIGRATE = _get("DB_AUTO_MIGRATE", "true").lower() in ("1", "true", "yes")

# --- Accounts ----------------------------------------------------------------
# Off by default, so the demo works without an account. Set AUTH_REQUIRED=true
# for any deployment with real users: every API call except health and sign-in
# then needs a signed-in session, and actions are limited by role.
AUTH_REQUIRED = _get("AUTH_REQUIRED", "false").lower() in ("1", "true", "yes")

# The tuning panel can switch individual guards off, which is how the demo
# shows what an ungoverned system would have said. That is a demonstration
# feature, and any HTTP client could use it, so it is only honoured when this
# is on — and it is off wherever accounts are required, which is every
# deployment that serves real people.
ALLOW_GUARD_OVERRIDES = _get(
    "ALLOW_GUARD_OVERRIDES", "false" if AUTH_REQUIRED else "true").lower() in ("1", "true", "yes")
SESSION_HOURS = _get_float("SESSION_HOURS", 12.0)
# Mark the session cookie Secure (HTTPS only). Leave on in production.
SESSION_COOKIE_SECURE = _get("SESSION_COOKIE_SECURE", "true").lower() in ("1", "true", "yes")
LOGIN_MAX_FAILURES = _get_int("LOGIN_MAX_FAILURES", 5)
LOGIN_LOCKOUT_MINUTES = _get_float("LOGIN_LOCKOUT_MINUTES", 15.0)
PASSWORD_MIN_LENGTH = _get_int("PASSWORD_MIN_LENGTH", 12)

# Optional named-entity recognition layered over the rule-based de-identifier:
# "auto" and "on" use Presidio or spaCy when installed and fall back silently,
# "off" never loads either.
DEID_NER = _get("DEID_NER", "auto").lower()

# --- Review and governance ------------------------------------------------------
# Open a review case for every refusal (repeats of an open question are grouped).
REVIEW_QUEUE = _get("REVIEW_QUEUE", "true").lower() in ("1", "true", "yes")
REVIEW_SLA_HOURS = _get_float("REVIEW_SLA_HOURS", 72.0)
FLAGGED_SLA_HOURS = _get_float("FLAGGED_SLA_HOURS", 24.0)

# --- Audit -----------------------------------------------------------------
AUDIT_RING_SIZE = 50
# Append-only audit log. Defaults to a writable path under the repo; override
# with AUDIT_LOG_PATH. Persistence is best-effort: if the path is not writable
# (for example a read-only container), the app falls back to memory-only and
# never errors. Set AUDIT_PERSIST=false to disable disk persistence entirely.
AUDIT_LOG_PATH = Path(_get("AUDIT_LOG_PATH", str(HOME_DIR / "audit" / "audit_log.jsonl")))
AUDIT_PERSIST = _get("AUDIT_PERSIST", "true").lower() in ("1", "true", "yes")

# --- Protecting stored data (see app/encryption.py and app/integrity.py) ---
# Secrets: read from the environment only, never from a file in the repository.
# Comma-separated base64 keys; the first encrypts, all decrypt.
DATA_ENCRYPTION_KEYS = os.environ.get("DATA_ENCRYPTION_KEYS", "").strip()
# Comma-separated base64 keys that only decrypt, for rotation or turning encryption off.
DATA_ENCRYPTION_RETIRED_KEYS = os.environ.get("DATA_ENCRYPTION_RETIRED_KEYS", "").strip()
# Comma-separated base64 keys; the first signs the audit chain, all verify.
AUDIT_SIGNING_KEYS = os.environ.get("AUDIT_SIGNING_KEYS", "").strip()

# Serve interactive API docs at /docs. Turn off in production if not needed.
API_DOCS = _get("API_DOCS", "true").lower() in ("1", "true", "yes")

# --- Single sign-on with OpenID Connect (see app/sso.py) ---
OIDC_ISSUER = _get("OIDC_ISSUER", "").rstrip("/")
OIDC_CLIENT_ID = _get("OIDC_CLIENT_ID", "")
OIDC_CLIENT_SECRET = os.environ.get("OIDC_CLIENT_SECRET", "").strip()
OIDC_PROVIDER_NAME = _get("OIDC_PROVIDER_NAME", "your organisation")
OIDC_REDIRECT_URL = _get("OIDC_REDIRECT_URL", "")   # default: <this site>/api/auth/sso/callback
OIDC_SCOPES = _get("OIDC_SCOPES", "openid email profile")
OIDC_ROLES_CLAIM = _get("OIDC_ROLES_CLAIM", "roles")  # "groups" for many providers
# A claim holding the key of the person's site (app/sites.py). When set, it
# decides the site at every sign-in, and a missing or unknown site is refused.
OIDC_SITE_CLAIM = _get("OIDC_SITE_CLAIM", "")
# The claim value that means every site, for group-wide staff.
OIDC_ALL_SITES_VALUE = _get("OIDC_ALL_SITES_VALUE", "")
OIDC_ADMIN_VALUES = {v.strip() for v in _get("OIDC_ADMIN_VALUES", "").split(",") if v.strip()}
OIDC_REVIEWER_VALUES = {v.strip() for v in _get("OIDC_REVIEWER_VALUES", "").split(",") if v.strip()}
OIDC_CLINICIAN_VALUES = {v.strip() for v in _get("OIDC_CLINICIAN_VALUES", "").split(",") if v.strip()}
OIDC_DEFAULT_ROLE = _get("OIDC_DEFAULT_ROLE", "clinician")  # or "none" to refuse people without a mapped role
OIDC_ALLOWED_DOMAINS = {v.strip().lower() for v in _get("OIDC_ALLOWED_DOMAINS", "").split(",") if v.strip()}
OIDC_AUTO_CREATE = _get("OIDC_AUTO_CREATE", "true").lower() in ("1", "true", "yes")
OIDC_REQUIRE_MFA = _get("OIDC_REQUIRE_MFA", "false").lower() in ("1", "true", "yes")
PASSWORD_SIGN_IN = _get("PASSWORD_SIGN_IN", "true").lower() in ("1", "true", "yes")

# --- Patient-aware checks (see app/formulary.py and app/patient_checks.py) ---
# Medicine rules in the app/data/formulary.json format. The default is the
# synthetic demo formulary; replace it with your organisation's licensed data.
FORMULARY_PATH = Path(_get("FORMULARY_PATH", str(DATA_DIR / "formulary.json")))

# --- EHR integration (see app/fhir.py, app/smart.py, app/cds_hooks.py) ---
def _list(name: str, default: str = "") -> list[str]:
    return [v.strip().rstrip("/") for v in _get(name, default).split(",") if v.strip()]


# FHIR servers GroundCheckHealth may read patients from without SMART authorisation:
# public sandboxes for development, or an internal server behind your network.
FHIR_OPEN_SERVERS = _list("FHIR_OPEN_SERVERS")
# SMART on FHIR app launch. Issuers are the EHRs' FHIR base URLs allowed to launch GroundCheckHealth.
SMART_CLIENT_ID = _get("SMART_CLIENT_ID", "")
SMART_CLIENT_SECRET = os.environ.get("SMART_CLIENT_SECRET", "").strip()
SMART_ALLOWED_ISSUERS = _list("SMART_ALLOWED_ISSUERS")
SMART_SCOPES = _get("SMART_SCOPES", "launch launch/patient openid fhirUser patient/Patient.read patient/Observation.read "
                    "patient/AllergyIntolerance.read patient/MedicationRequest.read patient/MedicationStatement.read "
                    "patient/Condition.read")
SMART_REDIRECT_URL = _get("SMART_REDIRECT_URL", "")   # default: <this site>/api/ehr/callback
# Let clinicians save a reviewed answer to the patient's record as a
# preliminary DocumentReference. Adds the write scope and keeps the EHR's
# access token, encrypted, for as long as the patient is kept.
SMART_WRITE_NOTES = _get("SMART_WRITE_NOTES", "false").lower() in ("1", "true", "yes")
# Lab results older than this are flagged as possibly out of date.
FHIR_LAB_MAX_AGE_DAYS = _get_int("FHIR_LAB_MAX_AGE_DAYS", 90)
EHR_CONTEXT_MINUTES = _get_int("EHR_CONTEXT_MINUTES", 60)
# CDS Hooks: EHRs allowed to call the services, as issuer=JWKS URL pairs.
CDS_HOOKS_TRUSTED = dict(pair.split("=", 1) for pair in _list("CDS_HOOKS_TRUSTED") if "=" in pair)
CDS_HOOKS_ALLOW_UNSIGNED = _get("CDS_HOOKS_ALLOW_UNSIGNED", "false").lower() in ("1", "true", "yes")

# --- Imaging model training (see app/training/) ---
# Folders the training studio may read images from, comma-separated. The
# default is the repository's data/datasets folder and your home folder, for
# use on your own machine. On a shared server, list only the dataset folders.
TRAINING_DATA_DIRS = [
    Path(os.path.expanduser(p.strip())).resolve()
    for p in _get("TRAINING_DATA_DIRS", f"{HOME_DIR / 'data' / 'datasets'},~").split(",") if p.strip()
]
MODEL_LIBRARY_DIR = Path(_get("MODEL_LIBRARY_DIR", str(HOME_DIR / "models" / "library"))).resolve()
TRAINING_RUNS_DIR = Path(_get("TRAINING_RUNS_DIR", str(HOME_DIR / "models" / "runs"))).resolve()
# Accuracy a trained model must reach on the images it answers, on held-out
# validation images. Below its confidence threshold it abstains instead.
MODEL_TARGET_ACCURACY = _get_float("MODEL_TARGET_ACCURACY", 0.95)
# A model never answers below this confidence, however well it validated:
# with many classes, a top class at 30% means the model is torn.
MODEL_MIN_CONFIDENCE = _get_float("MODEL_MIN_CONFIDENCE", 0.5)

# How long an identical question keeps its answer, in seconds. 0 turns the
# answer cache off. Questions about a specific patient are never cached, and a
# cached answer is dropped when the documents change.
ANSWER_CACHE_SECONDS = _get_int("ANSWER_CACHE_SECONDS", 300)
ANSWER_CACHE_SIZE = _get_int("ANSWER_CACHE_SIZE", 500)

# --- Knowledge releases (see app/releases.py) ---
# Where release snapshots are kept. Empty means INDEX_DIR/releases.
RELEASES_DIR = _get("RELEASES_DIR", "")
# Check every rebuilt index against the safety tests before it goes live.
RELEASE_CHECKS = _get("RELEASE_CHECKS", "true").lower() in ("1", "true", "yes")
# Put a release that passes live straight away. false waits for a reviewer.
RELEASE_AUTO_PROMOTE = _get("RELEASE_AUTO_PROMOTE", "true").lower() in ("1", "true", "yes")
# Also check that answerable golden questions are still answered (reported, not gating).
RELEASE_CHECK_ANSWERABLE = _get("RELEASE_CHECK_ANSWERABLE", "false").lower() in ("1", "true", "yes")
RELEASES_KEEP = _get_int("RELEASES_KEEP", 10)

# --- Monitoring and alerts (see app/monitoring.py) ---
# --- Logging ---------------------------------------------------------------
# Without configuration Python logs WARNING and above through its handler of
# last resort, with no timestamp and no level. LOG_FORMAT=json emits one JSON
# object per line for a log shipper.
LOG_LEVEL = _get("LOG_LEVEL", "INFO")
LOG_FORMAT = _get("LOG_FORMAT", "plain")

VERSION = "3.0.0"
# A name for this instance, included in alert notifications.
INSTANCE_NAME = _get("INSTANCE_NAME", "") or __import__("socket").gethostname()
# Bearer token Prometheus sends to /metrics. Without it, /metrics answers only
# requests from this machine.
METRICS_TOKEN = _get("METRICS_TOKEN", "")
ALERT_INTERVAL_SECONDS = _get_int("ALERT_INTERVAL_SECONDS", 60)   # 0 turns background checks off
ALERT_WEBHOOK_URL = _get("ALERT_WEBHOOK_URL", "")
ALERT_WINDOW_MINUTES = _get_int("ALERT_WINDOW_MINUTES", 60)
ALERT_MIN_QUESTIONS = _get_int("ALERT_MIN_QUESTIONS", 20)
ALERT_REFUSAL_RISE = _get_float("ALERT_REFUSAL_RISE", 0.15)
ALERT_LATENCY_P95_MS = _get_int("ALERT_LATENCY_P95_MS", 15000)
ALERT_DRIFT_PSI = _get_float("ALERT_DRIFT_PSI", 0.25)
ALERT_OVERDUE_CRITICAL = _get_int("ALERT_OVERDUE_CRITICAL", 10)
ALERT_DOCUMENT_EXPIRY_DAYS = _get_int("ALERT_DOCUMENT_EXPIRY_DAYS", 14)
ALERT_CHAIN_CHECK_MINUTES = _get_int("ALERT_CHAIN_CHECK_MINUTES", 360)
ALERT_DISABLED_RULES = {r.strip() for r in _get("ALERT_DISABLED_RULES", "").split(",") if r.strip()}

# --- CT and MRI imaging (see app/imaging/) ---
# Your organisation's name, recorded in signed imaging reports.
ORGANISATION_NAME = _get("ORGANISATION_NAME", "")
# Where imported series are stored, encrypted when DATA_ENCRYPTION_KEYS is set.
IMAGING_DIR = Path(_get("IMAGING_DIR", str(HOME_DIR / "data" / "imaging"))).resolve()
# A PACS or VNA to query, retrieve from and send reports to, over DICOMweb
# (QIDO-RS, WADO-RS, STOW-RS). Empty turns the PACS panel off.
DICOMWEB_URL = _get("DICOMWEB_URL", "").rstrip("/")
# "Basic <base64 user:password>" or "Bearer <token>", sent to the PACS only.
DICOMWEB_AUTHORIZATION = _get("DICOMWEB_AUTHORIZATION", "")
# Largest upload, in megabytes.
IMAGING_MAX_UPLOAD_MB = _get_int("IMAGING_MAX_UPLOAD_MB", 1024)

# --- Anonymous install telemetry (see app/telemetry.py) ---
# Off unless TELEMETRY=on, and then it sends nothing unless TELEMETRY_URL is
# also set. Once a week it posts the fields listed in README.md, none of which
# is clinical data.
TELEMETRY = "on" if _get("TELEMETRY", "off").lower() in ("on", "1", "true", "yes") else "off"
TELEMETRY_URL = _get("TELEMETRY_URL", "")
TELEMETRY_INTERVAL_DAYS = _get_int("TELEMETRY_INTERVAL_DAYS", 7)

# --- Retention (see app/retention.py). 0 keeps records for ever. ---
AUDIT_RETENTION_DAYS = _get_int("AUDIT_RETENTION_DAYS", 0)
REVIEW_RETENTION_DAYS = _get_int("REVIEW_RETENTION_DAYS", 0)


# The cloud provider that will draft answers, or "" for none: the one named,
# else the OpenAI-compatible endpoint when a key is set.
LLM_PROVIDER_EFFECTIVE = (LLM_PROVIDER if LLM_PROVIDER in ("openai_compatible", "anthropic", "azure_openai")
                          else "openai_compatible" if (not LLM_PROVIDER and LLM_API_KEY) else "")


def llm_configured() -> bool:
    """True if a live cloud LLM should be used: its credentials are present and
    extractive mode is not being forced. The app runs fully either way."""
    from . import providers

    return bool(LLM_PROVIDER_EFFECTIVE) and providers.configured(LLM_PROVIDER_EFFECTIVE) and not FORCE_EXTRACTIVE


# --- Trained models (optional, see app/models/) ----------------------------
# GC_MODEL_<NAME> is off (default), shadow (logs what the model would change,
# alters nothing) or enforce (the model may only make a result stricter).
# Read at call time so a change takes effect without a restart.
MODEL_NAMES = ("nli", "deid_ner", "rerank", "intent", "sig", "langid", "dicom_text")
MODEL_MODES = ("off", "shadow", "enforce")


def model_mode(name: str) -> str:
    value = os.environ.get(f"GC_MODEL_{name.upper()}", "").strip().lower()
    return value if value in MODEL_MODES else "off"
