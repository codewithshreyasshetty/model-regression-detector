"""
Drift detection.

Per-run diffs catch sudden regressions. They miss slow bleed: a prompt that
loses half a point of quality every week never trips an 8%-single-run
threshold, but six weeks in you've lost a third of your accuracy. This module
tracks a rolling average over the last N runs and fires a separate warning
when that average drifts below a floor relative to the best recent window,
even though no individual run looked bad.
"""
from __future__ import annotations

import sqlite3

from src.config import DRIFT_THRESHOLD_PCT, DRIFT_WINDOW_RUNS


def check_drift(
    recent_runs: list[sqlite3.Row], window: int = DRIFT_WINDOW_RUNS, threshold_pct: float = DRIFT_THRESHOLD_PCT
) -> tuple[bool, str | None]:
    """recent_runs is expected newest-first (as returned by storage.get_recent_runs).

    Returns (drift_detected, message).
    """
    if len(recent_runs) < window:
        return False, None

    window_runs = recent_runs[:window]
    pass_rates = [r["pass_rate"] for r in window_runs]

    current_avg = sum(pass_rates) / len(pass_rates)
    best_rate = max(pass_rates)

    drop_pct = (best_rate - current_avg) * 100

    if drop_pct >= threshold_pct:
        msg = (
            f"Slow drift detected: {window}-run rolling average pass rate is "
            f"{current_avg * 100:.1f}%, down {drop_pct:.1f} points from the best "
            f"run in that window ({best_rate * 100:.1f}%). No single run triggered "
            f"an alert, but the trend is degrading."
        )
        return True, msg

    return False, None
