"""
Quick dashboard for browsing eval run history without opening individual
HTML reports one at a time.

Run with:  streamlit run streamlit_app.py
"""
import json

import pandas as pd
import streamlit as st

from src.config import DB_PATH
from src.storage import get_recent_runs, init_db

st.set_page_config(page_title="Model Regression Dashboard", layout="wide")
st.title("🧪 Model Regression Detection — Run History")

init_db()
runs = get_recent_runs(n=100)

if not runs:
    st.info("No runs yet. Run `python -m src.run_eval --prompt v1 --dataset v1` first.")
    st.stop()

rows = []
for r in runs:
    rows.append({
        "run_id": r["run_id"],
        "prompt_version": r["prompt_version"],
        "dataset_version": r["dataset_version"],
        "timestamp": r["timestamp"],
        "pass_rate": r["pass_rate"],
        "avg_summary_score": r["avg_summary_score"],
        "avg_latency_ms": r["avg_latency_ms"],
        "total_tokens": r["total_tokens"],
    })
df = pd.DataFrame(rows).sort_values("timestamp")

col1, col2 = st.columns([2, 1])
with col1:
    st.subheader("Pass rate over time")
    st.line_chart(df.set_index("timestamp")["pass_rate"])
with col2:
    latest = df.iloc[-1]
    st.metric("Latest pass rate", f"{latest['pass_rate']*100:.1f}%")
    st.metric("Latest avg summary score", f"{latest['avg_summary_score']:.2f}/5")
    st.metric("Latest avg latency", f"{latest['avg_latency_ms']:.0f} ms")

st.subheader("All runs")
st.dataframe(df.sort_values("timestamp", ascending=False), use_container_width=True)

st.subheader("Per-category accuracy (latest run)")
latest_row = runs[0]
per_cat = json.loads(latest_row["per_category_accuracy"])
st.bar_chart(pd.Series(per_cat))
