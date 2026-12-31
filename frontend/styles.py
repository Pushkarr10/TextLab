"""IDE-inspired dark/light CSS styling for the TextLab Streamlit workbench."""
from __future__ import annotations

import streamlit as st


def apply_styles(dark: bool = True) -> None:
    if dark:
        bg = "#0f1117"
        panel = "#161b22"
        panel_alt = "#1c212b"
        border = "#283140"
        text = "#e6edf3"
        muted = "#8b949e"
        accent = "#38bdf8"
        code_bg = "#0d1117"
    else:
        bg = "#f8fafc"
        panel = "#ffffff"
        panel_alt = "#f1f5f9"
        border = "#cbd5e1"
        text = "#0f172a"
        muted = "#475569"
        accent = "#0284c7"
        code_bg = "#ffffff"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {panel};
            border-right: 1px solid {border};
        }}
        .tl-card {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 8px;
            padding: 0.75rem 0.9rem;
            margin-bottom: 0.6rem;
        }}
        .tl-kpi-label {{
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: {muted};
            margin-bottom: 0.15rem;
        }}
        .tl-kpi-value {{
            font-size: 1.25rem;
            font-weight: 700;
            color: {text};
        }}
        .tl-badge {{
            display: inline-block;
            padding: 2px 8px;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            border: 1px solid {border};
            background: {panel_alt};
            color: {text};
        }}
        .tl-badge-ok {{ color: #34d399; border-color: #065f46; background: rgba(16,185,129,0.12); }}
        .tl-badge-warn {{ color: #f59e0b; border-color: #78350f; background: rgba(245,158,11,0.12); }}
        .tl-badge-err {{ color: #f87171; border-color: #7f1d1d; background: rgba(239,68,68,0.12); }}
        .tl-badge-accent {{ color: {accent}; border-color: {accent}; background: rgba(56,189,248,0.10); }}
        div[data-testid="stTextArea"] textarea {{
            font-family: "JetBrains Mono", "Cascadia Code", "Fira Code", Consolas, monospace !important;
            font-size: 0.86rem !important;
            line-height: 1.48 !important;
            background-color: {code_bg} !important;
            color: {text} !important;
            border: 1px solid {border} !important;
        }}
        .block-container {{
            padding-top: 1.1rem;
            padding-bottom: 1.5rem;
            max-width: 100%;
        }}
        .tl-header {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 1px solid {border};
            padding-bottom: 0.55rem;
            margin-bottom: 0.85rem;
        }}
        .tl-muted {{
            color: {muted};
            font-size: 0.82rem;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
