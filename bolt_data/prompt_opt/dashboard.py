"""Streamlit dashboard for prompt_opt experiment tracking.

Reads results.jsonl from out_<suffix>/ directories and displays metrics,
a score-over-time chart, and a searchable run table.

Run from repo root:
    streamlit run bolt_data/prompt_opt/dashboard.py -- \\
        --base_path bolt_data/prompt_opt

Auto-refreshes every 30 seconds.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--base_path", default="bolt_data/prompt_opt")
_args, _ = _parser.parse_known_args(sys.argv[1:])

BASE_PATH = Path(_args.base_path)

st.set_page_config(
    page_title="Prompt Opt Dashboard",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(ttl=30)
def discover_out_dirs(base: Path) -> list[str]:
    return sorted(p.name for p in base.iterdir() if p.is_dir() and p.name.startswith("out_"))


@st.cache_data(ttl=30)
def load_results(out_dir_name: str) -> pd.DataFrame:
    results_path = BASE_PATH / out_dir_name / "results.jsonl"
    if not results_path.exists():
        return pd.DataFrame()

    records = []
    with results_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    # Drop the high-dimensional x vector from the table view
    if "x" in df.columns:
        df = df.drop(columns=["x"])

    return df


def load_eval_detail(out_dir_name: str, run_name: str, prompt_idx: int) -> dict | None:
    path = BASE_PATH / out_dir_name / "eval_results" / f"{run_name}_prompt{prompt_idx}.json"
    if not path.exists():
        return None
    with path.open() as f:
        return json.load(f)


# ── sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.title("Prompt Opt")
out_dirs = discover_out_dirs(BASE_PATH)

if not out_dirs:
    st.warning(f"No `out_*` directories found under `{BASE_PATH}`. "
               "Start a run with `function_learner.py` first.")
    st.stop()

selected_out = st.sidebar.selectbox("Output directory", out_dirs)

st.sidebar.markdown("---")
st.sidebar.caption(f"Base: `{BASE_PATH}`  \nAuto-refreshes every 30 s")

# ── load data ────────────────────────────────────────────────────────────────

st.title(f"Prompt Opt — {selected_out}")

df = load_results(selected_out)

if df.empty:
    st.warning(
        f"`{BASE_PATH / selected_out / 'results.jsonl'}` is empty or missing. "
        "Waiting for eval results…"
    )
    st.stop()

# ── top metrics ──────────────────────────────────────────────────────────────

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total evaluated", len(df))
col2.metric("Best score", f"{df['score'].max():.4f}")
col3.metric("Mean score", f"{df['score'].mean():.4f}")
col4.metric("Median score", f"{df['score'].median():.4f}")

st.divider()

# ── score histogram ───────────────────────────────────────────────────────────

st.subheader("Score distribution")
_counts, _edges = np.histogram(df["score"].dropna(), bins=20)
_fig = go.Figure(go.Bar(
    x=(_edges[:-1] + _edges[1:]) / 2,
    y=_counts,
    width=(_edges[1] - _edges[0]) * 0.9,
))
_fig.update_layout(
    xaxis_title="Score",
    yaxis_title="Count",
    xaxis=dict(tickformat=".3f"),
    margin=dict(l=0, r=0, t=0, b=0),
    height=300,
)
st.plotly_chart(_fig, use_container_width=True)

st.divider()

# ── filters ──────────────────────────────────────────────────────────────────

st.subheader("All runs")

filter_col1, filter_col2 = st.columns(2)

min_score = float(df["score"].min())
max_score = float(df["score"].max())

if min_score < max_score:
    score_range = filter_col1.slider(
        "Score range",
        min_value=min_score,
        max_value=max_score,
        value=(min_score, max_score),
        step=0.01,
    )
    df_filtered = df[df["score"].between(*score_range)]
else:
    df_filtered = df

search = filter_col2.text_input("Search instruction text")
if search:
    df_filtered = df_filtered[
        df_filtered["instruction"].str.contains(search, case=False, na=False)
    ]

st.dataframe(df_filtered.sort_values("score", ascending=False), use_container_width=True, height=400)

# ── run detail ────────────────────────────────────────────────────────────────

st.subheader("Run detail")

if "run_name" in df_filtered.columns and not df_filtered.empty:
    top = df_filtered.sort_values("score", ascending=False).reset_index(drop=True)
    options = [
        f"[{i+1}] score={row['score']:.4f}  {row['instruction'][:80]}…"
        for i, (_, row) in enumerate(top.iterrows())
    ]
    selected_idx = st.selectbox("Select instruction (sorted by score desc)", range(len(options)), format_func=lambda i: options[i])

    if selected_idx is not None:
        row = top.iloc[selected_idx]

        detail_col1, detail_col2 = st.columns([1, 2])

        with detail_col1:
            st.metric("Score", f"{row['score']:.4f}")

        with detail_col2:
            st.markdown("**Instruction**")
            st.text_area("", value=row["instruction"], height=120, label_visibility="collapsed")

        # Full lm_eval JSON if available
        eval_detail = load_eval_detail(selected_out, row["run_name"], int(row["prompt_idx"]))
        if eval_detail:
            with st.expander("Full lm_eval results JSON"):
                # Show high-level results dict without bulky samples
                summary = eval_detail.get("results", {})
                st.json(summary)
