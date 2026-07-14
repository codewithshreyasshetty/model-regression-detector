"""
Slack alerting via incoming webhooks — no bot token, no OAuth, just a POST.
This is deliberately the simplest possible integration because the whole
point of this layer is "the team finds out before users do", not building a
full Slack app.
"""
from __future__ import annotations

import httpx

from src.config import REPORT_PUBLIC_BASE_URL, SLACK_WEBHOOK_URL
from src.models import ComparisonResult, RunSummary

STATUS_EMOJI = {"pass": "✅", "warning": "⚠️", "critical": "🚨"}


def build_slack_payload(summary: RunSummary, comparison: ComparisonResult, report_path: str) -> dict:
    emoji = STATUS_EMOJI.get(comparison.status, "ℹ️")
    delta_sign = "+" if comparison.pass_rate_delta >= 0 else ""
    report_url = f"{REPORT_PUBLIC_BASE_URL}/{report_path}" if REPORT_PUBLIC_BASE_URL else report_path

    lines = [
        f"{emoji} *Eval {comparison.status.upper()}* — prompt `{summary.prompt_version}` on dataset `{summary.dataset_version}`",
        f"Pass rate: *{summary.pass_rate*100:.1f}%* ({delta_sign}{comparison.pass_rate_delta:.1f} pts vs baseline)",
    ]
    if comparison.regressions:
        lines.append(f"*{len(comparison.regressions)} regressions detected* — cases: "
                      + ", ".join(f"`{r.case_id}`" for r in comparison.regressions[:8])
                      + (", ..." if len(comparison.regressions) > 8 else ""))
    if comparison.improvements:
        lines.append(f"{len(comparison.improvements)} cases improved.")
    if comparison.drift_warning and comparison.drift_message:
        lines.append(f":chart_with_downwards_trend: {comparison.drift_message}")
    lines.append(f"Full report: {report_url}")

    text = "\n".join(lines)
    return {
        "text": text,
        "blocks": [
            {"type": "section", "text": {"type": "mrkdwn", "text": text}},
        ],
    }


def send_slack_alert(summary: RunSummary, comparison: ComparisonResult, report_path: str) -> bool:
    """Returns True if the webhook accepted the message. Never raises —
    a Slack outage shouldn't fail the whole CI job."""
    if not SLACK_WEBHOOK_URL:
        print("[slack_notifier] SLACK_WEBHOOK_URL not set, skipping alert.")
        return False
    payload = build_slack_payload(summary, comparison, report_path)
    try:
        resp = httpx.post(SLACK_WEBHOOK_URL, json=payload, timeout=10)
        return resp.status_code == 200
    except Exception as e:  # noqa: BLE001
        print(f"[slack_notifier] Failed to send Slack alert: {e}")
        return False
