"""
CLI entry point. Orchestrates the full pipeline:

  1. Load prompt config + golden dataset
  2. Run every case through the classifier (bounded concurrency)
  3. Score every case (category match + LLM-as-judge summary score)
  4. Persist the run
  5. Diff against the previous run for this prompt lineage
  6. Check for slow drift across recent runs
  7. Generate the HTML report
  8. Send a Slack alert
  9. Exit non-zero on "critical" so CI blocks the merge

Usage:
    python -m src.run_eval --prompt v1 --dataset v1
    python -m src.run_eval --prompt v2 --dataset v1   # demo a regression
"""
from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from datetime import datetime, timezone

from src import config
from src.comparator import compare_runs
from src.drift import check_drift
from src.email_classifier import load_prompt_config
from src.eval_runner import load_dataset, run_dataset
from src.models import Category, Difficulty, RunSummary
from src.report_generator import generate_html_report
from src.scorer import score_all
from src.slack_notifier import send_slack_alert
from src.storage import (
    get_case_results,
    get_previous_run_before,
    get_recent_runs,
    init_db,
    save_run,
)


def build_run_summary(prompt_version: str, dataset_version: str, model: str, case_results) -> RunSummary:
    run_id = f"{prompt_version}-{uuid.uuid4().hex[:8]}"
    total = len(case_results)
    passed = sum(1 for c in case_results if c.passed)

    scored = [c for c in case_results if c.summary_score is not None]
    avg_summary_score = sum(c.summary_score for c in scored) / len(scored) if scored else 0.0

    latencies = [c.latency_ms for c in case_results if c.latency_ms is not None]
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0

    total_tokens = sum((c.input_tokens or 0) + (c.output_tokens or 0) for c in case_results)

    per_category: dict[str, list[bool]] = {cat.value: [] for cat in Category}
    per_difficulty: dict[str, list[bool]] = {d.value: [] for d in Difficulty}
    for c in case_results:
        per_category[c.expected_category.value].append(c.passed)
        per_difficulty[c.difficulty.value].append(c.passed)

    per_category_accuracy = {
        k: (sum(v) / len(v) if v else 0.0) for k, v in per_category.items()
    }
    per_difficulty_accuracy = {
        k: (sum(v) / len(v) if v else 0.0) for k, v in per_difficulty.items()
    }

    return RunSummary(
        run_id=run_id,
        prompt_version=prompt_version,
        dataset_version=dataset_version,
        model=model,
        timestamp=datetime.now(timezone.utc).isoformat(),
        total_cases=total,
        passed_cases=passed,
        pass_rate=(passed / total if total else 0.0),
        avg_summary_score=avg_summary_score,
        avg_latency_ms=avg_latency,
        total_tokens=total_tokens,
        per_category_accuracy=per_category_accuracy,
        per_difficulty_accuracy=per_difficulty_accuracy,
    )


async def main_async(prompt_version: str, dataset_version: str) -> int:
    init_db()

    prompt_config = load_prompt_config(prompt_version, config.PROMPTS_DIR)
    dataset = load_dataset(dataset_version, config.DATASET_DIR)

    print(f"Running {len(dataset.cases)} cases against prompt '{prompt_version}' "
          f"(model={prompt_config.model})...")
    raw_pairs = await run_dataset(prompt_config, dataset)

    print("Scoring results (category match + LLM-as-judge summaries)...")
    case_results = await score_all(raw_pairs)

    summary = build_run_summary(prompt_version, dataset_version, prompt_config.model, case_results)
    current_case_rows = {
        c.case_id: {
            "predicted_category": c.predicted_category.value if c.predicted_category else None,
            "predicted_summary": c.predicted_summary,
            "passed": c.passed,
        }
        for c in case_results
    }

    save_run(summary, case_results)

    baseline_run = get_previous_run_before(summary.run_id)
    baseline_cases = get_case_results(baseline_run["run_id"]) if baseline_run else None
    current_cases_db = get_case_results(summary.run_id)

    comparison = compare_runs(
        current_run=_row_from_summary(summary),
        baseline_run=baseline_run,
        current_cases=current_cases_db,
        baseline_cases=baseline_cases,
    )

    recent_runs = get_recent_runs(config.DRIFT_WINDOW_RUNS)
    drift_flag, drift_msg = check_drift(recent_runs)
    comparison.drift_warning = drift_flag
    comparison.drift_message = drift_msg

    baseline_summary = None
    if baseline_run:
        import json as _json
        baseline_summary = RunSummary(
            run_id=baseline_run["run_id"],
            prompt_version=baseline_run["prompt_version"],
            dataset_version=baseline_run["dataset_version"],
            model=baseline_run["model"],
            timestamp=baseline_run["timestamp"],
            total_cases=baseline_run["total_cases"],
            passed_cases=baseline_run["passed_cases"],
            pass_rate=baseline_run["pass_rate"],
            avg_summary_score=baseline_run["avg_summary_score"],
            avg_latency_ms=baseline_run["avg_latency_ms"],
            total_tokens=baseline_run["total_tokens"],
            per_category_accuracy=_json.loads(baseline_run["per_category_accuracy"]),
            per_difficulty_accuracy=_json.loads(baseline_run["per_difficulty_accuracy"]),
        )

    report_path = generate_html_report(summary, baseline_summary, comparison, recent_runs)
    print(f"Report written to {report_path}")

    send_slack_alert(summary, comparison, str(report_path))

    print(f"\nStatus: {comparison.status.upper()}")
    print(f"Pass rate: {summary.pass_rate*100:.1f}% (delta {comparison.pass_rate_delta:+.1f} pts)")
    print(f"Regressions: {len(comparison.regressions)}  Improvements: {len(comparison.improvements)}")
    if drift_flag:
        print(f"DRIFT WARNING: {drift_msg}")

    return 1 if comparison.status == "critical" else 0


def _row_from_summary(summary: RunSummary) -> dict:
    """compare_runs reads sqlite3.Row-like objects for the *current* run too,
    so we build a lightweight dict wrapper that supports the same __getitem__
    access pattern without a second DB round trip."""
    import json as _json

    class _Row(dict):
        def __getitem__(self, key):
            return dict.__getitem__(self, key)

    return _Row(
        run_id=summary.run_id,
        prompt_version=summary.prompt_version,
        dataset_version=summary.dataset_version,
        model=summary.model,
        timestamp=summary.timestamp,
        total_cases=summary.total_cases,
        passed_cases=summary.passed_cases,
        pass_rate=summary.pass_rate,
        avg_summary_score=summary.avg_summary_score,
        avg_latency_ms=summary.avg_latency_ms,
        total_tokens=summary.total_tokens,
        per_category_accuracy=_json.dumps(summary.per_category_accuracy),
        per_difficulty_accuracy=_json.dumps(summary.per_difficulty_accuracy),
    )


def main():
    parser = argparse.ArgumentParser(description="Run the LLM regression eval pipeline.")
    parser.add_argument("--prompt", default=config.ACTIVE_PROMPT_VERSION, help="Prompt version, e.g. v1")
    parser.add_argument("--dataset", default=config.ACTIVE_DATASET_VERSION, help="Dataset version, e.g. v1")
    args = parser.parse_args()

    exit_code = asyncio.run(main_async(args.prompt, args.dataset))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
