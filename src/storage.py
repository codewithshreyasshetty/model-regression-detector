"""
Persistence layer. SQLite + JSON blobs — zero infra, git-friendly if you
choose to commit the .db file, and trivial to inspect with any SQLite
browser. Two tables:

  runs        - one row per eval run, with summary metrics
  case_results - one row per (run, test case), the raw per-case detail
                 needed to reconstruct diffs between any two runs
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from src.config import DB_PATH
from src.models import CaseResult, RunSummary

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    prompt_version TEXT NOT NULL,
    dataset_version TEXT NOT NULL,
    model TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    total_cases INTEGER NOT NULL,
    passed_cases INTEGER NOT NULL,
    pass_rate REAL NOT NULL,
    avg_summary_score REAL NOT NULL,
    avg_latency_ms REAL NOT NULL,
    total_tokens INTEGER NOT NULL,
    per_category_accuracy TEXT NOT NULL,
    per_difficulty_accuracy TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_results (
    run_id TEXT NOT NULL,
    case_id TEXT NOT NULL,
    difficulty TEXT NOT NULL,
    expected_category TEXT NOT NULL,
    predicted_category TEXT,
    category_match INTEGER NOT NULL,
    expected_summary TEXT NOT NULL,
    predicted_summary TEXT,
    summary_score REAL,
    latency_ms REAL,
    input_tokens INTEGER,
    output_tokens INTEGER,
    error TEXT,
    passed INTEGER NOT NULL,
    PRIMARY KEY (run_id, case_id),
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);
"""


@contextmanager
def get_connection(db_path: Path = DB_PATH):
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    with get_connection(db_path) as conn:
        conn.executescript(SCHEMA)


def save_run(summary: RunSummary, case_results: list[CaseResult], db_path: Path = DB_PATH) -> None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO runs
               (run_id, prompt_version, dataset_version, model, timestamp,
                total_cases, passed_cases, pass_rate, avg_summary_score,
                avg_latency_ms, total_tokens, per_category_accuracy, per_difficulty_accuracy)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                summary.run_id, summary.prompt_version, summary.dataset_version, summary.model,
                summary.timestamp, summary.total_cases, summary.passed_cases, summary.pass_rate,
                summary.avg_summary_score, summary.avg_latency_ms, summary.total_tokens,
                json.dumps(summary.per_category_accuracy), json.dumps(summary.per_difficulty_accuracy),
            ),
        )
        for cr in case_results:
            conn.execute(
                """INSERT OR REPLACE INTO case_results
                   (run_id, case_id, difficulty, expected_category, predicted_category,
                    category_match, expected_summary, predicted_summary, summary_score,
                    latency_ms, input_tokens, output_tokens, error, passed)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    summary.run_id, cr.case_id, cr.difficulty.value, cr.expected_category.value,
                    cr.predicted_category.value if cr.predicted_category else None,
                    int(cr.category_match), cr.expected_summary, cr.predicted_summary,
                    cr.summary_score, cr.latency_ms, cr.input_tokens, cr.output_tokens,
                    cr.error, int(cr.passed),
                ),
            )


def get_latest_run(prompt_version: str | None = None, db_path: Path = DB_PATH) -> sqlite3.Row | None:
    init_db(db_path)
    with get_connection(db_path) as conn:
        if prompt_version:
            cur = conn.execute(
                "SELECT * FROM runs WHERE prompt_version = ? ORDER BY timestamp DESC LIMIT 1",
                (prompt_version,),
            )
        else:
            cur = conn.execute("SELECT * FROM runs ORDER BY timestamp DESC LIMIT 1")
        return cur.fetchone()


def get_previous_run_before(run_id: str, db_path: Path = DB_PATH) -> sqlite3.Row | None:
    """The most recent run strictly before `run_id`, used as the diff baseline."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        target = conn.execute("SELECT timestamp FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not target:
            return None
        cur = conn.execute(
            "SELECT * FROM runs WHERE timestamp < ? AND run_id != ? ORDER BY timestamp DESC LIMIT 1",
            (target["timestamp"], run_id),
        )
        return cur.fetchone()


def get_case_results(run_id: str, db_path: Path = DB_PATH) -> dict[str, sqlite3.Row]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("SELECT * FROM case_results WHERE run_id = ?", (run_id,))
        return {row["case_id"]: row for row in cur.fetchall()}


def get_recent_runs(n: int, db_path: Path = DB_PATH) -> list[sqlite3.Row]:
    init_db(db_path)
    with get_connection(db_path) as conn:
        cur = conn.execute("SELECT * FROM runs ORDER BY timestamp DESC LIMIT ?", (n,))
        return list(cur.fetchall())
