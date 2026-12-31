"""Restrained Linear/Notion-inspired Plotly theme (dark & light)."""
from __future__ import annotations

import plotly.graph_objects as go

# Calm, muted palette — avoids neon/rainbow clutter
PALETTE_DARK = ["#60a5fa", "#94a3b8", "#34d399", "#a78bfa", "#fbbf24", "#f87171"]
PALETTE_LIGHT = ["#2563eb", "#64748b", "#059669", "#7c3aed", "#d97706", "#dc2626"]


def palette(dark: bool = True) -> list[str]:
    return PALETTE_DARK if dark else PALETTE_LIGHT


def apply_chart_theme(
    fig: go.Figure,
    title: str = "",
    xaxis_title: str = "",
    yaxis_title: str = "",
    dark: bool = True,
    height: int = 320,
) -> go.Figure:
    bg = "rgba(0,0,0,0)"
    fg = "#d4d8e0" if dark else "#1e293b"
    muted = "#8b92a2" if dark else "#64748b"
    grid = "#22262e" if dark else "#e5e7eb"
    border = "#2a2f3a" if dark else "#cbd5e1"

    layout_kwargs: dict = dict(
        height=height,
        paper_bgcolor=bg,
        plot_bgcolor=bg,
        font=dict(family="Inter, -apple-system, BlinkMacSystemFont, sans-serif", color=fg, size=12),
        margin=dict(l=44, r=18, t=44 if title else 22, b=42),
        hoverlabel=dict(
            bgcolor="#1b1f27" if dark else "#ffffff",
            bordercolor=border,
            font=dict(color=fg, size=12),
        ),
        xaxis=dict(
            gridcolor=grid,
            zerolinecolor=grid,
            linecolor=border,
            tickfont=dict(color=muted, size=11),
            title_font=dict(color=muted, size=11),
        ),
        yaxis=dict(
            gridcolor=grid,
            zerolinecolor=grid,
            linecolor=border,
            tickfont=dict(color=muted, size=11),
            title_font=dict(color=muted, size=11),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            font=dict(color=muted, size=11),
        ),
    )
    if title:
        layout_kwargs["title"] = dict(text=title, font=dict(color=fg, size=13), x=0.0, xanchor="left")
    if xaxis_title:
        layout_kwargs["xaxis"]["title"] = xaxis_title
    if yaxis_title:
        layout_kwargs["yaxis"]["title"] = yaxis_title

    fig.update_layout(**layout_kwargs)
    return fig
