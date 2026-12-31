"""Interactive Plotly visualizations for Dataset Intelligence (real data only)."""
from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from backend.app.visualization.theme import apply_chart_theme, palette


def word_count_histogram(df: pd.DataFrame, text_col: str = "text", dark: bool = True) -> go.Figure:
    words = df[text_col].fillna("").astype(str).str.split().str.len()
    fig = px.histogram(x=words, nbins=min(35, max(6, len(words) // 2 + 1)), color_discrete_sequence=[palette(dark)[0]])
    fig.update_traces(hovertemplate="Words: %{x}<br>Documents: %{y}<extra></extra>")
    return apply_chart_theme(fig, "Word count distribution", "Words per document", "Documents", dark)


def char_size_histogram(df: pd.DataFrame, text_col: str = "text", dark: bool = True) -> go.Figure:
    chars = df[text_col].fillna("").astype(str).str.len()
    fig = px.histogram(x=chars, nbins=min(35, max(6, len(chars) // 2 + 1)), color_discrete_sequence=[palette(dark)[1]])
    fig.update_traces(hovertemplate="Chars: %{x}<br>Documents: %{y}<extra></extra>")
    return apply_chart_theme(fig, "Character length distribution", "Characters per document", "Documents", dark)


def composition_bar(overview: dict[str, Any], dark: bool = True) -> go.Figure:
    unique_non_empty = max(
        0,
        overview["total_documents"] - overview["empty_documents"] - overview["duplicate_documents"],
    )
    cats = ["Unique non-empty", "Duplicates", "Empty"]
    vals = [unique_non_empty, overview["duplicate_documents"], overview["empty_documents"]]
    colors = [palette(dark)[0], palette(dark)[4], palette(dark)[5]]
    fig = go.Figure(go.Bar(x=cats, y=vals, marker_color=colors, text=vals, textposition="outside"))
    return apply_chart_theme(fig, "Dataset composition", "", "Documents", dark, height=280)


def temporal_series_chart(temp: dict[str, Any], dark: bool = True) -> go.Figure:
    sdf = pd.DataFrame(temp["series"])
    colors = palette(dark)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=sdf["period_str"],
            y=sdf["count"],
            name="Messages",
            marker_color=colors[0],
            opacity=0.65,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=sdf["period_str"],
            y=sdf["rolling_avg"],
            name=f"Rolling avg ({temp['rolling_window']})",
            mode="lines",
            line=dict(color=colors[2], width=2),
        )
    )
    return apply_chart_theme(fig, f"Activity over time ({temp['grouping']})", "Period", "Messages", dark)


def temporal_participant_chart(temp: dict[str, Any], dark: bool = True) -> go.Figure:
    pdf = pd.DataFrame(temp["participant_series"])
    fig = px.line(
        pdf,
        x="period_str",
        y="count",
        color="sender",
        color_discrete_sequence=palette(dark),
    )
    return apply_chart_theme(fig, "Participant activity over time", "Period", "Messages", dark)


def hourly_activity_bar(temp: dict[str, Any], dark: bool = True) -> go.Figure:
    hdf = pd.DataFrame(temp["by_hour"])
    fig = px.bar(hdf, x="hour", y="count", color_discrete_sequence=[palette(dark)[0]])
    fig.update_xaxes(dtick=2)
    return apply_chart_theme(fig, "Activity by hour of day", "Hour (0–23)", "Messages", dark, height=280)


def monthly_calendar_bar(temp: dict[str, Any], dark: bool = True) -> go.Figure:
    mdf = pd.DataFrame(temp["by_month_calendar"])
    fig = px.bar(mdf, x="month", y="count", color_discrete_sequence=[palette(dark)[1]])
    return apply_chart_theme(fig, "Distribution by month", "Month", "Messages", dark, height=280)


def horizontal_bar_chart(
    rows: list[dict[str, Any]],
    x_col: str,
    y_col: str,
    title: str,
    dark: bool = True,
    color_idx: int = 0,
    height: int = 360,
) -> go.Figure:
    if not rows:
        return apply_chart_theme(go.Figure(), f"{title} (no data)", dark=dark, height=220)
    rdf = pd.DataFrame(rows).sort_values(x_col, ascending=True)
    fig = px.bar(rdf, x=x_col, y=y_col, orientation="h", color_discrete_sequence=[palette(dark)[color_idx]])
    return apply_chart_theme(fig, title, "Count", "", dark, height=max(260, min(680, height)))


def line_series_chart(
    rows: list[dict[str, Any]],
    x_col: str,
    y_col: str,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "Count",
    color_col: str | None = None,
    dark: bool = True,
) -> go.Figure:
    if not rows:
        return apply_chart_theme(go.Figure(), f"{title} (no data)", dark=dark, height=240)
    rdf = pd.DataFrame(rows)
    if color_col and color_col in rdf.columns:
        fig = px.line(rdf, x=x_col, y=y_col, color=color_col, markers=True, color_discrete_sequence=palette(dark))
    else:
        fig = px.line(rdf, x=x_col, y=y_col, markers=True, color_discrete_sequence=[palette(dark)[0]])
    return apply_chart_theme(fig, title, xaxis_title, yaxis_title, dark)


def simple_bar_chart(
    rows: list[dict[str, Any]],
    x_col: str,
    y_col: str,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "Count",
    color_col: str | None = None,
    dark: bool = True,
    height: int = 300,
) -> go.Figure:
    if not rows:
        return apply_chart_theme(go.Figure(), f"{title} (no data)", dark=dark, height=220)
    rdf = pd.DataFrame(rows)
    if color_col and color_col in rdf.columns:
        fig = px.bar(rdf, x=x_col, y=y_col, color=color_col, barmode="group", color_discrete_sequence=palette(dark))
    else:
        fig = px.bar(rdf, x=x_col, y=y_col, color_discrete_sequence=[palette(dark)[0]])
    return apply_chart_theme(fig, title, xaxis_title, yaxis_title, dark, height=height)
