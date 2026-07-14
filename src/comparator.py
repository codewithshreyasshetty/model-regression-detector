"""
Comparison logic: this is the core value of the whole system. A single eval
run tells you "how good is this prompt right now"; a comparison tells you
"did this change make things worse", which is the question CI actually needs
answered before a merge.
"""
from __future__ import annotations

import json
import sqlite3

from src.config import CRITICAL_THRESHOLD_PCT, WARNING_THRESHOLD_PCT
from src.models import ComparisonResult, RegressionFlip


def _status_for_delta(delta_pct: float) -> str:
    """Delta is expressed as percentage points (current - baseline), so a
    regression is a negative delta. We flag on magnitude of a *drop* only —
    improvements never trigger warning/critical."""
    drop = -delta_pct
    if drop >= CRITICAL_THRESHOLD_PCT:
        return "critical"
    if drop >= WARNING_THRESHOLD_PCT:
        return "warning"
    return "pass"


def compare_runs(
    current_run: sqlite3.Row,
    baseline_run: sqlite3.Row | None,
    current_cases: dict[str, sqlite3.Row],
    baseline_cases: dict[str, sqlite3.Row] | None,
) -> ComparisonResult:
    if baseline_run is None or baseline_cases is None:
        # First run ever for this prompt lineage — nothing to diff against.
        return ComparisonResult(
            baseline_run_id=None,
            current_run_id=current_run["run_id"],
            pass_rate_delta=0.0,
            per_category_delta={},
            regressions=[],
            improvements=[],
            status="pass",
        )

    pass_rate_delta = (current_run["pass_rate"] - baseline_run["pass_rate"]) * 100

    current_cat_acc = json.loads(current_run["per_category_accuracy"])
    baseline_cat_acc = json.loads(baseline_run["per_category_accuracy"])
    per_category_delta = {
        cat: (current_cat_acc.get(cat, 0.0) - baseline_cat_acc.get(cat, 0.0)) * 100
        for cat in set(current_cat_acc) | set(baseline_cat_acc)
    }

    regressions: list[RegressionFlip] = []
    improvements: list[RegressionFlip] = []

    shared_case_ids = set(current_cases) & set(baseline_cases)
    for case_id in shared_case_ids:
        cur = current_cases[case_id]
        base = baseline_cases[case_id]
        cur_passed = bool(cur["passed"])
        base_passed = bool(base["passed"])
        if cur_passed == base_passed:
            continue

        flip = RegressionFlip(
            case_id=case_id,
            input_email="",  # filled in by caller if needed (kept out of DB row)
            baseline_passed=base_passed,
            current_passed=cur_passed,
            baseline_predicted_category=base["predicted_category"],
            current_predicted_category=cur["predicted_category"],
            baseline_summary=base["predicted_summary"],
            current_summary=cur["predicted_summary"],
        )
        if base_passed and not cur_passed:
            regressions.append(flip)
        else:
            improvements.append(flip)

    # Overall status is the worse of: overall pass-rate drop, or any single
    # category's drop. A prompt change that tanks one category but keeps the
    # blended average flat should still fail CI.
    worst_delta = min([pass_rate_delta] + list(per_category_delta.values()), default=0.0)
    status = _status_for_delta(worst_delta)

    # Small-sample guard: with very few shared cases, a couple of flips can
    # look like a big percentage swing that isn't really signal.
    if len(shared_case_ids) < 15 and status != "pass" and len(regressions) <= 1:
        status = "warning" if status == "critical" else status

    return ComparisonResult(
        baseline_run_id=baseline_run["run_id"],
        current_run_id=current_run["run_id"],
        pass_rate_delta=pass_rate_delta,
        per_category_delta=per_category_delta,
        regressions=regressions,
        improvements=improvements,
        status=status,
    )
