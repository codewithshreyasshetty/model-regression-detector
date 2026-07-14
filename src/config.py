"""
Central configuration. Everything here is overridable via environment
variables so the same container image can run in dev, CI, or prod with
different thresholds and without a rebuild.
"""
import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

PROMPTS_DIR = ROOT_DIR / "prompts"
DATASET_DIR = ROOT_DIR / "golden_dataset"
REPORTS_DIR = ROOT_DIR / "reports"
RUNS_DIR = ROOT_DIR / "runs"
DB_PATH = ROOT_DIR / "eval_history.db"

# --- LLM provider -----------------------------------------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
DEFAULT_MODEL = os.environ.get("EVAL_MODEL", "gpt-4o-mini")
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gpt-4o-mini")

# --- Concurrency / cost control ---------------------------------------------
MAX_CONCURRENT_REQUESTS = int(os.environ.get("MAX_CONCURRENT_REQUESTS", "8"))
REQUEST_TIMEOUT_SECONDS = int(os.environ.get("REQUEST_TIMEOUT_SECONDS", "30"))

# --- Regression thresholds (percentage points) ------------------------------
# A per-category or overall pass-rate drop bigger than these, relative to the
# baseline (previous) run, trips the corresponding alert level.
WARNING_THRESHOLD_PCT = float(os.environ.get("WARNING_THRESHOLD_PCT", "3.0"))
CRITICAL_THRESHOLD_PCT = float(os.environ.get("CRITICAL_THRESHOLD_PCT", "8.0"))

# --- Drift detection ---------------------------------------------------------
DRIFT_WINDOW_RUNS = int(os.environ.get("DRIFT_WINDOW_RUNS", "7"))
DRIFT_THRESHOLD_PCT = float(os.environ.get("DRIFT_THRESHOLD_PCT", "5.0"))

# --- Slack -------------------------------------------------------------------
SLACK_WEBHOOK_URL = os.environ.get("SLACK_WEBHOOK_URL", "")
REPORT_PUBLIC_BASE_URL = os.environ.get("REPORT_PUBLIC_BASE_URL", "")  # e.g. GH Pages URL

# --- Active prompt / dataset versions (what CI evaluates by default) --------
ACTIVE_PROMPT_VERSION = os.environ.get("ACTIVE_PROMPT_VERSION", "v1")
ACTIVE_DATASET_VERSION = os.environ.get("ACTIVE_DATASET_VERSION", "v1")
