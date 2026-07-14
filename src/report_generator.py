"""
Generates a self-contained HTML report for one eval run: scorecard vs.
baseline, side-by-side regressed cases, and a trend chart over recent runs.
No templating engine dependency — just an f-string builder, so the report
has zero runtime deps beyond Python's stdlib and can be opened from disk or
posted as a CI artifact with no server needed.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from src.config import REPORTS_DIR
from src.models import ComparisonResult, RunSummary

STATUS_COLORS = {"pass": "#1a7f37", "warning": "#9a6700", "critical": "#cf222e"}


def _status_badge(status: str) -> str:
    color = STATUS_COLORS.get(status, "#57606a")
    return f'<span style="background:{color};color:#fff;padding:3px 10px;border-radius:12px;font-size:12px;font-weight:600;text-transform:uppercase;">{status}</span>'


def _cat_value(cat) -> str:
    if cat is None:
        return "—"
    return cat.value if hasattr(cat, "value") else str(cat)


def _regression_rows(flips, direction: str) -> str:
    if not flips:
        return f'<tr><td colspan="4" style="color:#57606a;padding:12px;">No {direction} this run.</td></tr>'
    rows = []
    for f in flips:
        rows.append(f"""
        <tr>
          <td style="padding:8px;border-bottom:1px solid #d0d7de;font-family:monospace;">{f.case_id}</td>
          <td style="padding:8px;border-bottom:1px solid #d0d7de;">
            {_cat_value(f.baseline_predicted_category)} / {(f.baseline_summary or '—')}
          </td>
          <td style="padding:8px;border-bottom:1px solid #d0d7de;">
            {_cat_value(f.current_predicted_category)} / {(f.current_summary or '—')}
          </td>
          <td style="padding:8px;border-bottom:1px solid #d0d7de;">{'✅→❌' if direction == 'regressions' else '❌→✅'}</td>
        </tr>""")
    return "".join(rows)


def _trend_svg(recent_runs: list[sqlite3.Row]) -> str:
    """Tiny inline SVG line chart of pass rate over the last N runs — no JS
    charting lib required."""
    if len(recent_runs) < 2:
        return '<p style="color:#57606a;">Not enough runs yet for a trend chart.</p>'

    runs = list(reversed(recent_runs))  # oldest -> newest for left-to-right chart
    width, height, pad = 640, 160, 30
    n = len(runs)
    xs = [pad + i * (width - 2 * pad) / max(n - 1, 1) for i in range(n)]
    ys = [height - pad - (r["pass_rate"]) * (height - 2 * pad) for r in runs]

    points = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    dots = "".join(
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="#0969da"><title>{r["run_id"]}: {r["pass_rate"]*100:.1f}%</title></circle>'
        for x, y, r in zip(xs, ys, runs)
    )
    return f"""
    <svg width="{width}" height="{height}" style="background:#f6f8fa;border-radius:6px;">
      <line x1="{pad}" y1="{height-pad}" x2="{width-pad}" y2="{height-pad}" stroke="#d0d7de" />
      <line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height-pad}" stroke="#d0d7de" />
      <polyline points="{points}" fill="none" stroke="#0969da" stroke-width="2" />
      {dots}
      <text x="{pad}" y="{pad-8}" font-size="11" fill="#57606a">100%</text>
      <text x="{pad}" y="{height-pad+15}" font-size="11" fill="#57606a">0%</text>
    </svg>
    """


def generate_html_report(
    summary: RunSummary,
    baseline_summary: RunSummary | None,
    comparison: ComparisonResult,
    recent_runs: list[sqlite3.Row],
    output_dir: Path = REPORTS_DIR,
) -> Path:
    baseline_pass_rate = f"{baseline_summary.pass_rate*100:.1f}%" if baseline_summary else "n/a (first run)"

    def _per_cat_row(cat: str, acc: float) -> str:
        delta = comparison.per_category_delta.get(cat, 0)
        color = "#1a7f37" if delta >= 0 else "#cf222e"
        return (
            f"<tr><td style='padding:6px 12px;'>{cat}</td>"
            f"<td style='padding:6px 12px;'>{acc*100:.1f}%</td>"
            f"<td style='padding:6px 12px;color:{color};'>{delta:+.1f} pts</td></tr>"
        )

    per_cat_rows = "".join(
        _per_cat_row(cat, acc) for cat, acc in summary.per_category_accuracy.items()
    )

    html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Eval Report — {summary.run_id}</title>
<style>
  body {{ font-family: -apple-system, Segoe UI, Helvetica, Arial, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 20px; color: #1f2328; }}
  h1 {{ font-size: 22px; }}
  h2 {{ font-size: 16px; margin-top: 36px; border-bottom: 1px solid #d0d7de; padding-bottom: 6px; }}
  table {{ border-collapse: collapse; width: 100%; margin-top: 8px; }}
  .scorecard {{ display: flex; gap: 16px; flex-wrap: wrap; margin-top: 12px; }}
  .metric {{ background: #f6f8fa; border-radius: 8px; padding: 14px 18px; min-width: 140px; }}
  .metric .label {{ font-size: 11px; text-transform: uppercase; color: #57606a; }}
  .metric .value {{ font-size: 22px; font-weight: 600; margin-top: 4px; }}
  .meta {{ color: #57606a; font-size: 13px; }}
  code {{ background: #f6f8fa; padding: 2px 5px; border-radius: 4px; }}
</style>
</head>
<body>
  <h1>Eval Diff Report {_status_badge(comparison.status)}</h1>
  <p class="meta">
    Run <code>{summary.run_id}</code> · prompt <code>{summary.prompt_version}</code> ·
    dataset <code>{summary.dataset_version}</code> · model <code>{summary.model}</code> ·
    {summary.timestamp}
  </p>

  <h2>Scorecard vs. baseline</h2>
  <div class="scorecard">
    <div class="metric"><div class="label">Pass rate</div><div class="value">{summary.pass_rate*100:.1f}%</div>
      <div class="meta">baseline: {baseline_pass_rate}</div></div>
    <div class="metric"><div class="label">Δ pass rate</div><div class="value" style="color:{'#1a7f37' if comparison.pass_rate_delta>=0 else '#cf222e'};">{comparison.pass_rate_delta:+.1f} pts</div></div>
    <div class="metric"><div class="label">Avg summary score</div><div class="value">{summary.avg_summary_score:.2f}/5</div></div>
    <div class="metric"><div class="label">Avg latency</div><div class="value">{summary.avg_latency_ms:.0f} ms</div></div>
    <div class="metric"><div class="label">Total tokens</div><div class="value">{summary.total_tokens:,}</div></div>
    <div class="metric"><div class="label">Regressions</div><div class="value" style="color:#cf222e;">{len(comparison.regressions)}</div></div>
    <div class="metric"><div class="label">Improvements</div><div class="value" style="color:#1a7f37;">{len(comparison.improvements)}</div></div>
  </div>

  <h2>Per-category accuracy</h2>
  <table>
    <tr><th style="text-align:left;padding:6px 12px;">Category</th><th style="text-align:left;padding:6px 12px;">Accuracy</th><th style="text-align:left;padding:6px 12px;">Δ vs baseline</th></tr>
    {per_cat_rows}
  </table>

  <h2>Regressed cases (pass → fail)</h2>
  <table>
    <tr><th style="text-align:left;padding:8px;">Case ID</th><th style="text-align:left;padding:8px;">Baseline (category / summary)</th><th style="text-align:left;padding:8px;">Current (category / summary)</th><th style="padding:8px;">Flip</th></tr>
    {_regression_rows(comparison.regressions, "regressions")}
  </table>

  <h2>Improved cases (fail → pass)</h2>
  <table>
    <tr><th style="text-align:left;padding:8px;">Case ID</th><th style="text-align:left;padding:8px;">Baseline (category / summary)</th><th style="text-align:left;padding:8px;">Current (category / summary)</th><th style="padding:8px;">Flip</th></tr>
    {_regression_rows(comparison.improvements, "improvements")}
  </table>

  <h2>Trend — pass rate over last {len(recent_runs)} runs</h2>
  {_trend_svg(recent_runs)}

  {"<h2>Drift warning</h2><p style='color:#9a6700;'>" + comparison.drift_message + "</p>" if comparison.drift_warning and comparison.drift_message else ""}

</body>
</html>
"""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"report_{summary.run_id}.html"
    out_path.write_text(html, encoding="utf-8")
    return out_path
