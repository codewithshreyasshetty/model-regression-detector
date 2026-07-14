"""
Comparator and drift logic are pure functions over dicts/rows, so they're
tested here with fixtures instead of hitting a real LLM or database — this
is the part of the system you actually want airtight unit coverage on.
"""
import json

import pytest

from src.comparator import compare_runs
from src.drift import check_drift


def _run_row(run_id, pass_rate, per_category_accuracy, total_cases=20):
    return {
        "run_id": run_id,
        "pass_rate": pass_rate,
        "per_category_accuracy": json.dumps(per_category_accuracy),
        "total_cases": total_cases,
    }


def _case_row(case_id, passed, predicted_category="billing", predicted_summary="x"):
    return {
        "case_id": case_id,
        "passed": passed,
        "predicted_category": predicted_category,
        "predicted_summary": predicted_summary,
    }


def test_first_run_has_no_baseline():
    current = _run_row("v1-abc", 0.9, {"billing": 0.9})
    result = compare_runs(current, None, {}, None)
    assert result.status == "pass"
    assert result.baseline_run_id is None


def test_small_pass_rate_drop_is_pass():
    baseline = _run_row("v1-a", 0.90, {"billing": 0.90})
    current = _run_row("v1-b", 0.89, {"billing": 0.89})
    current_cases = {f"c{i}": _case_row(f"c{i}", True) for i in range(20)}
    baseline_cases = {f"c{i}": _case_row(f"c{i}", True) for i in range(20)}
    result = compare_runs(current, baseline, current_cases, baseline_cases)
    assert result.status == "pass"


def test_drop_above_warning_threshold_flags_warning():
    baseline = _run_row("v1-a", 0.90, {"billing": 0.90})
    current = _run_row("v1-b", 0.86, {"billing": 0.86})  # 4 pt drop > 3% warning
    # need >=15 shared cases so the small-sample guard doesn't soften this
    current_cases = {f"c{i}": _case_row(f"c{i}", i >= 3) for i in range(20)}
    baseline_cases = {f"c{i}": _case_row(f"c{i}", True) for i in range(20)}
    result = compare_runs(current, baseline, current_cases, baseline_cases)
    assert result.status in ("warning", "critical")
    assert len(result.regressions) == 3


def test_drop_above_critical_threshold_flags_critical():
    baseline = _run_row("v1-a", 0.95, {"billing": 0.95})
    current = _run_row("v1-b", 0.80, {"billing": 0.80})  # 15 pt drop > 8% critical
    current_cases = {f"c{i}": _case_row(f"c{i}", i >= 6) for i in range(20)}
    baseline_cases = {f"c{i}": _case_row(f"c{i}", True) for i in range(20)}
    result = compare_runs(current, baseline, current_cases, baseline_cases)
    assert result.status == "critical"
    assert len(result.regressions) == 6


def test_small_sample_guard_softens_critical_to_warning():
    baseline = _run_row("v1-a", 1.0, {"billing": 1.0})
    current = _run_row("v1-b", 0.80, {"billing": 0.80})
    # only 5 shared cases, 1 regression - looks like a big % drop but is low signal
    current_cases = {f"c{i}": _case_row(f"c{i}", i != 0) for i in range(5)}
    baseline_cases = {f"c{i}": _case_row(f"c{i}", True) for i in range(5)}
    result = compare_runs(current, baseline, current_cases, baseline_cases)
    assert result.status == "warning"  # softened from critical


def test_improvements_do_not_trigger_alerts():
    baseline = _run_row("v1-a", 0.80, {"billing": 0.80})
    current = _run_row("v1-b", 0.95, {"billing": 0.95})
    current_cases = {f"c{i}": _case_row(f"c{i}", True) for i in range(20)}
    baseline_cases = {f"c{i}": _case_row(f"c{i}", i >= 3) for i in range(20)}
    result = compare_runs(current, baseline, current_cases, baseline_cases)
    assert result.status == "pass"
    assert len(result.improvements) == 3


def test_no_drift_with_stable_runs():
    runs = [_run_row(f"r{i}", 0.90, {}) for i in range(7)]
    drift, msg = check_drift(runs, window=7, threshold_pct=5.0)
    assert not drift
    assert msg is None


def test_drift_detected_on_slow_decline():
    # newest-first, oldest run in window was the best
    runs = [
        _run_row("r7", 0.83, {}),
        _run_row("r6", 0.84, {}),
        _run_row("r5", 0.85, {}),
        _run_row("r4", 0.87, {}),
        _run_row("r3", 0.89, {}),
        _run_row("r2", 0.91, {}),
        _run_row("r1", 0.94, {}),
    ]
    drift, msg = check_drift(runs, window=7, threshold_pct=5.0)
    assert drift
    assert "Slow drift detected" in msg


def test_not_enough_runs_for_drift_window():
    runs = [_run_row("r1", 0.5, {})]
    drift, msg = check_drift(runs, window=7)
    assert not drift
    assert msg is None
