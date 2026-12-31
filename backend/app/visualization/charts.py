"""Interactive Plotly visualizations for Dataset Explorer (real data only)."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from backend.app.models.schemas import DatasetStats


def _apply_theme(fig: go.Figure, dark: bool = True) -> go.Figure:
    bg = "#0f1117" if dark else "#ffffff"
    panel = "#161b22" if dark else "#f8fafc"
    fg = "#e6edf3" if dark else "#0f172a"
    grid = "#262f3d" if dark else "#e2e8f0"
    fig.update_layout(
        paper_bgcolor=bg,
        plot_bgcolor=panel,
        font=dict(color=fg, size=12),
        margin=dict(l=40, r=20, t=42, b=40),
        xaxis=dict(gridcolor=grid),
        yaxis=dict(gridcolor=grid),
    )
    return fig


def word_count_histogram(df: pd.DataFrame, text_col: str = "text", dark: bool = True) -> go.Figure:
    words = df[text_col].fillna("").astype(str).str.split().str.len()
    fig = px.histogram(
        x=words,
        nbins=min(35, max(5, len(words) // 2 + 1)),
        labels={"x": "Words per Document", "y": "Document Count"},
        title="Document Length Distribution (Words)",
        color_discrete_sequence=["#38bdf8"],
    )
    return _apply_theme(fig, dark)


def char_size_histogram(df: pd.DataFrame, text_col: str = "text", dark: bool = True) -> go.Figure:
    chars = df[text_col].fillna("").astype(str).str.len()
    fig = px.histogram(
        x=chars,
        nbins=min(35, max(5, len(chars) // 2 + 1)),
        labels={"x": "Characters per Document", "y": "Document Count"},
        title="Document Size Histogram (Characters)",
        color_discrete_sequence=["#818cf8"],
    )
    return _apply_theme(fig, dark)


def top_words_bar(stats: DatasetStats, limit: int = 20, dark: bool = True) -> go.Figure:
    rows = stats.top_words[:limit]
    if not rows:
        fig = go.Figure()
        fig.update_layout(title="Most Common Words (No tokens)")
        return _apply_theme(fig, dark)
    wdf = pd.DataFrame(rows).sort_values("count", ascending=True)
    fig = px.bar(
        wdf,
        x="count",
        y="word",
        orientation="h",
        title=f"Top {len(wdf)} Most Common Words",
        color_discrete_sequence=["#22d3ee"],
    )
    return _apply_theme(fig, dark)


def word_frequency_curve(stats: DatasetStats, dark: bool = True) -> go.Figure:
    rows = stats.top_words
    if not rows:
        fig = go.Figure()
        fig.update_layout(title="Word Frequency Distribution (No tokens)")
        return _apply_theme(fig, dark)
    wdf = pd.DataFrame(rows)
    wdf["rank"] = range(1, len(wdf) + 1)
    fig = px.line(
        wdf,
        x="rank",
        y="count",
        hover_name="word",
        markers=True,
        title="Word Frequency Distribution (Rank vs Count)",
        color_discrete_sequence=["#34d399"],
    )
    return _apply_theme(fig, dark)


def duplicate_breakdown_pie(stats: DatasetStats, dark: bool = True) -> go.Figure:
    unique_non_empty = max(
        0, stats.total_documents - stats.empty_documents - stats.duplicate_documents
    )
    fig = px.pie(
        names=["Unique Non-Empty", "Duplicate", "Empty"],
        values=[unique_non_empty, stats.duplicate_documents, stats.empty_documents],
        hole=0.45,
        title="Duplicate & Empty Document Breakdown",
        color_discrete_sequence=["#38bdf8", "#f59e0b", "#ef4444"],
    )
    return _apply_theme(fig, dark)
